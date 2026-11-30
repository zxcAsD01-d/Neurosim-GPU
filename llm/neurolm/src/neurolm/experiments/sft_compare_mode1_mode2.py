"""Portable historical recipe. See docs/TRAINING.md for data and numerical limitations."""
from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload

import json, math, pathlib, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tokenizers import Tokenizer

from .train_spatial_neurogenesis_lm import SpatialNeurogenesisLM, evaluate_val, query_gpu, OUT_DIR, TOK_PATH, ARR_PATH, VOCAB_SIZE, D_BUS, BAND_WIDTH, POWER_LIMIT_W

SFT_JSONL = OUT_DIR / "sft_mini_200m.jsonl"
SFT_TOK_CACHE = OUT_DIR / "sft_tokens_16k.npy"
SFT_MSK_CACHE = OUT_DIR / "sft_mask_16k.npy"
BASE_CKPT = OUT_DIR / "spatial_neurogenesis_ep3_best_fp16.pt"

SEQ_LEN = 512
BATCH_SIZE = 16      # 16 * 512 = 8,192 tokens/step
SFT_STEPS = 2400     # 19.7M tokens (~2 min per mode on RTX 5090)
EVAL_EVERY = 400
EOS_ID = 2


def prepare_sft_arrays(tok: Tokenizer):
    if SFT_TOK_CACHE.exists() and SFT_MSK_CACHE.exists():
        return np.load(SFT_TOK_CACHE), np.load(SFT_MSK_CACHE)

    t0 = time.time()
    u_pfx = tok.encode("用户：").ids
    a_pfx = tok.encode("\n助手：").ids
    nl_id = tok.encode("\n").ids

    all_ids, all_msk = [], []
    n_conv = 0
    with open(SFT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Invalid JSON input record") from exc
            convs = obj.get("conversations", [])
            if len(convs) < 2:
                continue
            seq_ids, seq_msk = [], []
            for turn in convs:
                role = turn.get("role", "")
                content = (turn.get("content") or "").strip()
                if not content:
                    continue
                if role == "user":
                    ids = u_pfx + tok.encode(content).ids
                    seq_ids.extend(ids)
                    seq_msk.extend([0] * len(ids))
                elif role == "assistant":
                    a_ids = tok.encode(content).ids + [EOS_ID]
                    seq_ids.extend(a_pfx)
                    seq_msk.extend([0] * len(a_pfx))
                    seq_ids.extend(a_ids)
                    seq_msk.extend([1] * len(a_ids))
                    seq_ids.extend(nl_id)
                    seq_msk.extend([0] * len(nl_id))
            if sum(seq_msk) > 0:
                all_ids.extend(seq_ids)
                all_msk.extend(seq_msk)
                n_conv += 1

    arr_ids = np.asarray(all_ids, dtype=np.uint16)
    arr_msk = np.asarray(all_msk, dtype=np.uint8)
    np.save(SFT_TOK_CACHE, arr_ids)
    np.save(SFT_MSK_CACHE, arr_msk)
    print(f"Prepared SFT cache: {n_conv} convs -> {len(arr_ids):,} tokens (response ratio={arr_msk.mean()*100:.1f}%) in {time.time()-t0:.1f}s", flush=True)
    return arr_ids, arr_msk


def forward_sft_loss(model: SpatialNeurogenesisLM, inp: torch.Tensor, msk: torch.Tensor):
    x = model.in_embed(inp[:, :-1])
    for b in model.bands:
        x = b(x)
    x = model.norm_out(x)
    tgt = inp[:, 1:].clone()
    tgt_msk = msk[:, 1:]
    tgt[tgt_msk == 0] = -100

    B, T, D = x.shape
    x_flat = x.reshape(B * T, D)
    t_flat = tgt.reshape(B * T)
    valid = (t_flat != -100)
    if int(valid.sum().item()) == 0:
        return x.sum() * 0.0
    logits = F.linear(x_flat[valid], model.in_embed.weight)
    return F.cross_entropy(logits.float(), t_flat[valid])


@torch.no_grad()
def evaluate_sft_val(model: SpatialNeurogenesisLM, val_ids: np.ndarray, val_msk: np.ndarray, device: str, n_batches: int = 32):
    model.eval()
    total_loss, n_ok = 0.0, 0
    step = max((len(val_ids) - SEQ_LEN - 2) // n_batches, 1)
    for i in range(n_batches):
        p = i * step
        if p + SEQ_LEN + 1 >= len(val_ids):
            break
        inp = torch.from_numpy(val_ids[p : p + SEQ_LEN + 1].astype(np.int64)).unsqueeze(0).to(device)
        msk = torch.from_numpy(val_msk[p : p + SEQ_LEN + 1].astype(np.int64)).unsqueeze(0).to(device)
        if int(msk[:, 1:].sum().item()) == 0:
            continue
        loss = forward_sft_loss(model, inp, msk)
        total_loss += float(loss.item())
        n_ok += 1
    avg = total_loss / max(n_ok, 1)
    return {"sft_val_loss": round(avg, 4), "sft_val_ppl": round(math.exp(min(avg, 20.0)), 2)}


@torch.no_grad()
def chat_generate(model: SpatialNeurogenesisLM, tok: Tokenizer, prompt_text: str, device: str, max_new: int = 96, temp: float = 0.72, top_k: int = 40):
    model.eval()
    ids = tok.encode(prompt_text).ids
    states = [
        (
            torch.zeros(1, b.n_neurons, device=device, dtype=torch.float32),
            torch.zeros(1, b.n_neurons, device=device, dtype=torch.float32),
            torch.zeros(1, b.n_neurons, device=device, dtype=torch.float32),
        )
        for b in model.bands
    ]
    t0 = time.time()
    logits = None
    for tid in ids:
        x = model.in_embed(torch.tensor([tid], device=device))
        for bi, b in enumerate(model.bands):
            x, states[bi] = b.step_o1(x, states[bi])
        logits = F.linear(model.norm_out(x), model.in_embed.weight)[0]

    gen = []
    for _ in range(max_new):
        l = logits.float() / max(temp, 1e-4)
        if top_k > 0:
            v, _ = torch.topk(l, min(top_k, l.numel()))
            l[l < v[-1]] = -float("inf")
        probs = F.softmax(l, dim=-1)
        nxt = int(torch.multinomial(probs, 1).item())
        if nxt == EOS_ID:
            break
        gen.append(nxt)
        x = model.in_embed(torch.tensor([nxt], device=device))
        for bi, b in enumerate(model.bands):
            x, states[bi] = b.step_o1(x, states[bi])
        logits = F.linear(model.norm_out(x), model.in_embed.weight)[0]
    dt = max(time.time() - t0, 1e-4)
    return {"reply": tok.decode(gen).strip(), "n_tokens": len(gen), "tok_s": round(len(gen) / dt, 1)}


def load_base_model(device: str):
    ckpt = load_payload(BASE_CKPT, map_location="cpu", weights_only=True)
    model = SpatialNeurogenesisLM(VOCAB_SIZE, D_BUS, ckpt["n_bands"], BAND_WIDTH).to(device=device, dtype=torch.bfloat16)
    for b in model.bands:
        for pn in ("lam_d_logit", "lam_s_logit", "lam_a_logit", "w_gd", "w_ds", "coup_logit", "beta_raw"):
            getattr(b, pn).data = getattr(b, pn).data.float()
    sd = {k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in ckpt["state_dict_fp16"].items()}
    model.load_state_dict(sd, strict=True)
    return model


def make_diff_optimizer(model: SpatialNeurogenesisLM, new_band_idx: int | None, lr_main: float, lr_old: float):
    """If new_band_idx is None: Mode 1 uniform lr_main.
       If new_band_idx is int: Mode 2 differential LR (lr_main on new band + lm_head, lr_old on old bands + tok_emb)."""
    if new_band_idx is None:
        decay, nodecay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.ndim >= 2 else nodecay).append(p)
        return torch.optim.AdamW([
            {"params": decay, "lr": lr_main, "weight_decay": 0.05, "lr_scale": 1.0},
            {"params": nodecay, "lr": lr_main, "weight_decay": 0.0, "lr_scale": 1.0},
        ], betas=(0.9, 0.95), fused=True)

    new_pfx = f"bands.{new_band_idx}."
    groups = {
        ("new", True): [], ("new", False): [],
        ("old", True): [], ("old", False): [],
    }
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_new = n.startswith(new_pfx) or n.startswith("norm_out.")
        is_dec = p.ndim >= 2
        groups[("new" if is_new else "old", is_dec)].append(p)

    scale_old = lr_old / max(lr_main, 1e-12)
    return torch.optim.AdamW([
        {"params": groups[("new", True)],  "lr": lr_main, "weight_decay": 0.05, "lr_scale": 1.0},
        {"params": groups[("new", False)], "lr": lr_main, "weight_decay": 0.0,  "lr_scale": 1.0},
        {"params": groups[("old", True)],  "lr": lr_old,  "weight_decay": 0.02, "lr_scale": scale_old},
        {"params": groups[("old", False)], "lr": lr_old,  "weight_decay": 0.0,  "lr_scale": scale_old},
    ], betas=(0.9, 0.95), fused=True)


DIALOGUE_PROMPTS = [
    ("单轮百科", "用户：中国的首都是哪里？请简单介绍一下。\n助手："),
    ("单轮科普", "用户：地球为什么会围绕太阳公转？\n助手："),
    ("单轮建议", "用户：熬夜后第二天很困，有什么快速恢复精力的方法？\n助手："),
    ("单轮推理", "用户：请用三句话解释什么是人工智能。\n助手："),
    ("多轮承接", "用户：我最近想养一只宠物，推荐猫还是狗？\n助手：如果你平时上班比较忙、居住空间不大，建议养猫，猫比较独立；如果你喜欢每天出门散步、希望宠物更粘人，可以选狗。\n用户：那我平时很忙，选猫的话需要注意什么？\n助手："),
    ("情绪共情", "用户：今天加班到很晚，感觉特别累，有点撑不住了。\n助手："),
]


def run_sft_mode(mode_name: str, mode_id: int, tr_ids, tr_msk, va_ids, va_msk, pt_val_arr, tok: Tokenizer, device: str):
    t0 = time.time()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    model = load_base_model(device)
    pt_before = evaluate_val(model, pt_val_arr, device)
    sft_before = evaluate_sft_val(model, va_ids, va_msk, device)

    zero_shock_info = None
    if mode_id == 1:
        lr_main, lr_old = 3.0e-4, 3.0e-4
        new_band_idx = None
        print(f"\n=== MODE 1: 全量 SFT 微调 (N={model.total_neurons}, lr={lr_main}) | Base PT_PPL={pt_before['val_ppl']} | SFT_PPL={sft_before['sft_val_ppl']} ===", flush=True)
    else:
        # Mode 2: Zero-shock mount +512 dialogue band right before motor output electrode
        ins_pos, z_new = model.spawn_band_at_hotspot(len(model.bands) - 1, device, seed=9001)
        pt_after_spawn = evaluate_val(model, pt_val_arr, device)
        delta = round(pt_after_spawn["val_ppl"] - pt_before["val_ppl"], 4)
        zero_shock_info = {
            "inserted_band": ins_pos, "z_new": z_new, "new_neurons": model.total_neurons,
            "pt_ppl_before": pt_before["val_ppl"], "pt_ppl_after": pt_after_spawn["val_ppl"], "delta": delta,
        }
        lr_main, lr_old = 6.0e-4, 6.0e-5  # 10:1 differential protection
        new_band_idx = ins_pos
        print(
            f"\n=== MODE 2: 旧脑区保护(0.1x lr) + 零冲击新挂对话脑区 #{ins_pos} (+512 -> N={model.total_neurons}, z={z_new}) ==="
            f"\n  ZERO-SHOCK CHECK: PT_PPL {pt_before['val_ppl']} -> {pt_after_spawn['val_ppl']} (Δ={delta:+.4f}) | Base SFT_PPL={sft_before['sft_val_ppl']}",
            flush=True,
        )

    opt = make_diff_optimizer(model, new_band_idx, lr_main, lr_old)
    rng = np.random.default_rng(1234)
    hist = [{"step": 0, **sft_before, "pt_val_ppl": pt_before["val_ppl"]}]
    t_win, run_l, tok_cnt = time.time(), 0.0, 0
    best_sft = sft_before["sft_val_ppl"]

    for step in range(1, SFT_STEPS + 1):
        model.train()
        mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * step / SFT_STEPS))
        for pg in opt.param_groups:
            pg["lr"] = lr_main * pg["lr_scale"] * mult

        starts = rng.integers(0, len(tr_ids) - SEQ_LEN - 2, size=BATCH_SIZE)
        b_ids = np.stack([tr_ids[p : p + SEQ_LEN + 1] for p in starts], axis=0)
        b_msk = np.stack([tr_msk[p : p + SEQ_LEN + 1] for p in starts], axis=0)
        inp = torch.from_numpy(b_ids.astype(np.int64)).to(device)
        msk = torch.from_numpy(b_msk.astype(np.int64)).to(device)

        loss = forward_sft_loss(model, inp, msk)
        assert torch.isfinite(loss), f"NaN in Mode {mode_id} at step {step}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        run_l += float(loss.detach())
        tok_cnt += BATCH_SIZE * SEQ_LEN

        if step % EVAL_EVERY == 0:
            util, gpu_mb, pwr = query_gpu()
            if pwr > POWER_LIMIT_W:
                time.sleep(0.1)
            dt_w = max(time.time() - t_win, 1e-3)
            sft_ev = evaluate_sft_val(model, va_ids, va_msk, device)
            pt_ev = evaluate_val(model, pt_val_arr, device)
            _ = [b.migrate_3d(lr_pos=0.10) for b in model.bands]
            print(
                f"  [Mode {mode_id} | {step:>4d}/{SFT_STEPS} | N={model.total_neurons} | {time.time()-t0:>5.1f}s | "
                f"{tok_cnt/dt_w:>6.0f} tok/s | {gpu_mb/1024:.1f}GB | {pwr:.0f}W] "
                f"train_ppl={math.exp(min(run_l/EVAL_EVERY,15)):.1f} | SFT_VAL={sft_ev['sft_val_ppl']} | PT_RETENTION={pt_ev['val_ppl']} (ΔPT={pt_ev['val_ppl']-pt_before['val_ppl']:+.2f})",
                flush=True,
            )
            hist.append({"step": step, **sft_ev, "pt_val_ppl": pt_ev["val_ppl"], "pt_delta": round(pt_ev["val_ppl"] - pt_before["val_ppl"], 2)})
            if sft_ev["sft_val_ppl"] < best_sft:
                best_sft = sft_ev["sft_val_ppl"]
            run_l, tok_cnt, t_win = 0.0, 0, time.time()

    ckpt_path = OUT_DIR / f"spatial_neurogenesis_sft_mode{mode_id}_fp16.pt"
    torch.save({
        "mode": mode_name, "n_bands": len(model.bands), "total_neurons": model.total_neurons,
        "best_sft_ppl": best_sft, "final_pt_ppl": hist[-1]["pt_val_ppl"],
        "state_dict_fp16": {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()},
    }, ckpt_path)

    print(f"\n--- Mode {mode_id} 对话实测 ---", flush=True)
    chats = []
    for tag, pr in DIALOGUE_PROMPTS:
        g = chat_generate(model, tok, pr, device)
        chats.append({"tag": tag, "prompt": pr, **g})
        print(f"  [{tag} | {g['tok_s']} tok/s] {g['reply']}", flush=True)

    res = {
        "mode": mode_name, "neurons": model.total_neurons,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "zero_shock": zero_shock_info,
        "base_pt_ppl": pt_before["val_ppl"], "final_pt_ppl": hist[-1]["pt_val_ppl"],
        "pt_forgetting_delta": round(hist[-1]["pt_val_ppl"] - pt_before["val_ppl"], 2),
        "base_sft_ppl": sft_before["sft_val_ppl"], "final_sft_ppl": hist[-1]["sft_val_ppl"],
        "best_sft_ppl": best_sft, "elapsed_sec": round(time.time() - t0, 1),
        "ckpt_path": str(ckpt_path), "history": hist, "chats": chats,
    }
    del model, opt
    torch.cuda.empty_cache()
    return res


def main():
    device = "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = Tokenizer.from_file(str(TOK_PATH))
    pt_arr = np.load(ARR_PATH)
    pt_val_arr = pt_arr[int(len(pt_arr) * 0.98):]

    sft_ids, sft_msk = prepare_sft_arrays(tok)
    sp = int(len(sft_ids) * 0.98)
    tr_ids, tr_msk = sft_ids[:sp], sft_msk[:sp]
    va_ids, va_msk = sft_ids[sp:], sft_msk[sp:]

    m1 = run_sft_mode("Mode1_Full_SFT", 1, tr_ids, tr_msk, va_ids, va_msk, pt_val_arr, tok, device)
    m2 = run_sft_mode("Mode2_Protected_ZeroShock_DialogueBand", 2, tr_ids, tr_msk, va_ids, va_msk, pt_val_arr, tok, device)

    rep_path = OUT_DIR / "sft_compare_mode1_mode2_report.json"
    rep_path.write_text(json.dumps({"mode1": m1, "mode2": m2}, indent=2, ensure_ascii=False) + "\n")
    print(f"\n=== SFT HEAD-TO-HEAD COMPLETE ===", flush=True)
    print(f"  Mode 1 (全量微调, N={m1['neurons']}): SFT_VAL={m1['final_sft_ppl']} | PT遗忘={m1['base_pt_ppl']}->{m1['final_pt_ppl']} ({m1['pt_forgetting_delta']:+.2f})", flush=True)
    print(f"  Mode 2 (保护+新脑区, N={m2['neurons']}): SFT_VAL={m2['final_sft_ppl']} | PT遗忘={m2['base_pt_ppl']}->{m2['final_pt_ppl']} ({m2['pt_forgetting_delta']:+.2f})", flush=True)
    print(f"  Report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
