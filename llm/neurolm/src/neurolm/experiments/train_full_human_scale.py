"""Portable historical recipe. See docs/TRAINING.md for data and numerical limitations."""
from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload

import gzip, json, math, os, pathlib, random, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer

from .train_spatial_neurogenesis_lm import SpatialNeurogenesisLM, query_gpu, OUT_DIR, TOK_PATH, VOCAB_SIZE, D_BUS, BAND_WIDTH, POWER_LIMIT_W
from .train_hippocampal_neurogenesis import CorticoHippocampalLM, EOS_ID, IMG_HASH_RE

FULL_PRETRAIN_JSONL = OUT_DIR / "pretrain_t2t_mini_full.jsonl"
FULL_PRETRAIN_BIN = OUT_DIR / "pretrain_full_16k.bin"
QQ_CLEAN_GZ = PRIVATE_DATA_DIR / "texts_clean.jsonl.gz"
QQ_HUMAN_TR = OUT_DIR / "qq_human_nick_train_16k.npy"
QQ_HUMAN_VA = OUT_DIR / "qq_human_nick_val_16k.npy"
CLEAN_BASE_CKPT = OUT_DIR / "spatial_neurogenesis_ep3_best_fp16.pt"

SEQ_LEN = 2048
BATCH_SIZE = 10        # 10 * 2048 = 20,480 real human tokens/step
TOTAL_STEPS = 6000     # 122.9M tokens at 2K context length
EVAL_EVERY = 750
SAVE_EVERY = 1500

# Natural human Chinese chat nicknames (NO robotic "用户/助手/群友1")
HUMAN_NICKS = [
    "阿杰", "小陈", "老周", "小林", "阿哲", "小雨", "老王", "小李",
    "阿凯", "小苏", "老陆", "阿远", "小唐", "阿白", "小何", "老宋",
    "阿程", "小秦", "老赵", "小韩",
]

AI_CLICHES = [
    "作为AI", "作为人工智能", "我是一个AI", "有什么可以帮", "有什么我可以帮",
    "很高兴为您", "希望对你有帮助", "随时告诉我", "请问有什么", "你可以随时",
]


def prepare_full_pretrain_memmap(tok: Tokenizer) -> np.memmap:
    meta_path = OUT_DIR / "pretrain_full_16k.meta.json"
    if FULL_PRETRAIN_BIN.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        n_tok = int(meta["n_tokens"])
        print(f"Loaded memmap full human pretrain: {n_tok:,} tokens ({FULL_PRETRAIN_BIN.stat().st_size/1e6:.1f} MB)", flush=True)
        return np.memmap(FULL_PRETRAIN_BIN, dtype=np.uint16, mode="r", shape=(n_tok,))

    t0 = time.time()
    buf_texts = []
    n_docs, n_tok = 0, 0
    with open(FULL_PRETRAIN_BIN, "wb") as fout, open(FULL_PRETRAIN_JSONL, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                txt = (obj.get("text") or "").strip()
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Invalid JSON input record") from exc
            if len(txt) < 16:
                continue
            buf_texts.append(txt)
            n_docs += 1
            if len(buf_texts) >= 4096:
                encs = tok.encode_batch(buf_texts)
                ids = []
                for e in encs:
                    ids.extend(e.ids)
                    ids.append(EOS_ID)
                arr = np.asarray(ids, dtype=np.uint16)
                fout.write(arr.tobytes())
                n_tok += len(arr)
                buf_texts.clear()
                if n_docs % 200000 == 0:
                    print(f"  Tokenizing full human pretrain: {n_docs:,} docs -> {n_tok:,} tokens ({time.time()-t0:.1f}s)...", flush=True)
        if buf_texts:
            encs = tok.encode_batch(buf_texts)
            ids = []
            for e in encs:
                ids.extend(e.ids)
                ids.append(EOS_ID)
            arr = np.asarray(ids, dtype=np.uint16)
            fout.write(arr.tobytes())
            n_tok += len(arr)

    meta_path.write_text(json.dumps({"n_docs": n_docs, "n_tokens": n_tok}) + "\n")
    print(f"Prepared FULL human pretrain memmap in {time.time()-t0:.1f}s: {n_docs:,} docs -> {n_tok:,} tokens", flush=True)
    return np.memmap(FULL_PRETRAIN_BIN, dtype=np.uint16, mode="r", shape=(n_tok,))


def prepare_full_human_qq(tok: Tokenizer):
    if QQ_HUMAN_TR.exists() and QQ_HUMAN_VA.exists():
        tr, va = np.load(QQ_HUMAN_TR), np.load(QQ_HUMAN_VA)
        print(f"Loaded full human QQ chat (natural nicks): train={len(tr):,} tok, val={len(va):,} tok", flush=True)
        return tr, va

    t0 = time.time()
    # Group all cleaned messages per group so we hold out the last 3% of EVERY group as unseen val
    per_group: dict[int, list[tuple[str, str]]] = {}
    dropped = 0
    with gzip.open(QQ_CLEAN_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Invalid JSON input record") from exc
            g = int(obj.get("g", 0))
            txt = IMG_HASH_RE.sub("", (obj.get("t") or "")).strip()
            if not txt or len(txt) > 300:
                dropped += 1
                continue
            sp = str(obj.get("sp", "u"))
            per_group.setdefault(g, []).append((sp, txt))

    tr_ids, va_ids = [], []
    tr_msgs, va_msgs = 0, 0
    rng = random.Random(2026)

    def encode_msgs(msgs: list[tuple[str, str]], dst: list[int]):
        sp_map: dict[str, str] = {}
        buf: list[str] = []
        nick_perm = list(HUMAN_NICKS)
        rng.shuffle(nick_perm)
        for i, (sp, txt) in enumerate(msgs):
            if i % 80 == 0:
                sp_map.clear()
                rng.shuffle(nick_perm)
            if sp not in sp_map:
                sp_map[sp] = nick_perm[len(sp_map) % len(nick_perm)]
            buf.append(f"{sp_map[sp]}：{txt}")
            if len(buf) >= 500:
                dst.extend(tok.encode("\n".join(buf) + "\n").ids)
                buf.clear()
        if buf:
            dst.extend(tok.encode("\n".join(buf) + "\n").ids)

    for g in sorted(per_group.keys()):
        msgs = per_group[g]
        cut = max(int(len(msgs) * 0.97), len(msgs) - 1000)
        encode_msgs(msgs[:cut], tr_ids)
        encode_msgs(msgs[cut:], va_ids)
        tr_msgs += cut
        va_msgs += len(msgs) - cut

    arr_tr, arr_va = np.asarray(tr_ids, dtype=np.uint16), np.asarray(va_ids, dtype=np.uint16)
    np.save(QQ_HUMAN_TR, arr_tr); np.save(QQ_HUMAN_VA, arr_va)
    print(f"Prepared FULL 24-group human QQ chat in {time.time()-t0:.1f}s: train={tr_msgs:,} msgs ({len(arr_tr):,} tok), val={va_msgs:,} msgs ({len(arr_va):,} tok), dropped={dropped:,}", flush=True)
    return arr_tr, arr_va


def compute_real_callback_weights(batch_ids: np.ndarray, min_dist: int = 64, rare_tid: int = 300, boost: float = 2.0) -> np.ndarray:
    """Heuristic long-range callback weighting:
    Any content token (tid >= rare_tid) that re-appears >= min_dist tokens after an earlier occurrence
    inside the same 2,048-token real human document/chat gets `boost` weight!"""
    B, L1 = batch_ids.shape
    T = L1 - 1
    w = np.ones((B, T), dtype=np.float32)
    for b in range(B):
        seen: dict[int, int] = {}
        seq = batch_ids[b]
        for t in range(T):
            tid = int(seq[t + 1])  # target token at position t
            if tid >= rare_tid:
                first_pos = seen.get(tid)
                if first_pos is None:
                    seen[tid] = t
                elif t - first_pos >= min_dist:
                    w[b, t] = boost
    return w


def forward_ckpt_weighted_loss(model: CorticoHippocampalLM, inp: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    x = model.neocortex.in_embed(inp[:, :-1])
    for b in model.neocortex.bands:
        x = checkpoint(b, x, use_reentrant=False)
    for h_unit in model.hippocampus:
        x = checkpoint(h_unit, x, use_reentrant=False)
    h = model.neocortex.norm_out(x)

    # Chunked CE over sequence dimension to keep logits VRAM tiny at SEQ_LEN=2048!
    B, T, D = h.shape
    tgt = inp[:, 1:]
    emb_w = model.neocortex.in_embed.weight
    chunk = 512
    loss_num = h.new_zeros((), dtype=torch.float32)
    loss_den = weights.sum().clamp_min(1.0)
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        logits_c = F.linear(h[:, s:e, :], emb_w)
        pt_c = F.cross_entropy(
            logits_c.float().reshape(-1, model.neocortex.vocab_size),
            tgt[:, s:e].reshape(-1),
            reduction="none",
        ).view(B, e - s)
        loss_num = loss_num + (pt_c * weights[:, s:e]).sum()
    return loss_num / loss_den


@torch.no_grad()
def eval_ppl_2k(model: CorticoHippocampalLM, arr, device: str, seq_len: int = 2048, n_batches: int = 16) -> float:
    model.eval()
    tot, n = 0.0, 0
    stride = max((len(arr) - seq_len - 2) // n_batches, 1)
    for i in range(n_batches):
        p = i * stride
        if p + seq_len + 1 >= len(arr): break
        inp = torch.from_numpy(np.asarray(arr[p : p + seq_len + 1], dtype=np.int64)).unsqueeze(0).to(device)
        h = model.forward_hidden(inp[:, :-1])
        logits = F.linear(h, model.neocortex.in_embed.weight)
        loss = F.cross_entropy(logits.float().reshape(-1, model.neocortex.vocab_size), inp[:, 1:].reshape(-1))
        tot += float(loss.item()); n += 1
    return round(math.exp(min(tot / max(n, 1), 20.0)), 2)


@torch.no_grad()
def human_stream_generate(model: CorticoHippocampalLM, tok: Tokenizer, prompt_text: str, device: str, max_new: int = 100, temp: float = 0.72, top_k: int = 40):
    model.eval()
    ids = tok.encode(prompt_text).ids
    neo_st = [
        (
            torch.zeros(1, b.n_neurons, device=device, dtype=torch.float32),
            torch.zeros(1, b.n_neurons, device=device, dtype=torch.float32),
            torch.zeros(1, b.n_neurons, device=device, dtype=torch.float32),
        )
        for b in model.neocortex.bands
    ]
    hipp_st = [u.init_o1_state(device) for u in model.hippocampus]

    emb_w = model.neocortex.in_embed.weight
    norm_out = model.neocortex.norm_out
    n_neo = len(model.neocortex.bands)
    n_tot = n_neo + len(model.hippocampus)

    def run_step(tid: int, probe: bool = False):
        xt = model.neocortex.in_embed(torch.tensor([tid], device=device))
        t_top1 = []
        for bi, b in enumerate(model.neocortex.bands):
            xt, neo_st[bi] = b.step_o1(xt, neo_st[bi])
            if probe:
                t_top1.append(int(F.linear(norm_out(xt), emb_w)[0].argmax().item()))
        for hi, u in enumerate(model.hippocampus):
            xt, hipp_st[hi] = u.step_o1(xt, hipp_st[hi])
            if probe:
                t_top1.append(int(F.linear(norm_out(xt), emb_w)[0].argmax().item()))
        lg = F.linear(norm_out(xt), emb_w)[0].float()
        return lg, t_top1

    t0 = time.time()
    logits, t_top1 = None, []
    for i, tid in enumerate(ids):
        logits, t_top1 = run_step(tid, probe=(i == len(ids) - 1))

    gen, settle_ticks, hipp_flips = [], [], 0
    for _ in range(max_new):
        top1_fin = int(logits.argmax().item())
        st_k = n_tot
        for k in range(n_tot):
            if all(a == top1_fin for a in t_top1[k:]):
                st_k = k + 1
                break
        settle_ticks.append(st_k)
        if t_top1[n_neo - 1] != top1_fin:
            hipp_flips += 1

        if temp <= 0.05:
            nxt = top1_fin
        else:
            l = logits / temp
            v, _ = torch.topk(l, min(top_k, l.numel()))
            l[l < v[-1]] = -float("inf")
            nxt = int(torch.multinomial(F.softmax(l, dim=-1), 1).item())
        if nxt == EOS_ID:
            break
        gen.append(nxt)
        logits, t_top1 = run_step(nxt, probe=True)

    dt = max(time.time() - t0, 1e-4)
    text = tok.decode(gen).strip()
    cliche_hits = [c for c in AI_CLICHES if c in text]
    return {
        "generated": text,
        "n_tokens": len(gen),
        "tok_s": round(len(gen) / dt, 1),
        "avg_settle_tick": round(float(np.mean(settle_ticks)), 2) if settle_ticks else 0.0,
        "hipp_flip_pct": round(hipp_flips / max(len(settle_ticks), 1) * 100.0, 1),
        "ai_cliche_hits": cliche_hits,
    }


def main():
    t0 = time.time()
    device = "cuda:0"
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = Tokenizer.from_file(str(TOK_PATH))
    pt_all = prepare_full_pretrain_memmap(tok)
    pt_split = int(len(pt_all) * 0.99)
    pt_tr, pt_val = pt_all[:pt_split], pt_all[pt_split:]
    qq_tr, qq_val = prepare_full_human_qq(tok)

    # 1. Load CLEAN Pretrain-Only Epoch 3 Base (N=5,120 — ZERO AI-SFT contamination!)
    ckpt = load_payload(CLEAN_BASE_CKPT, map_location="cpu", weights_only=True)
    neo = SpatialNeurogenesisLM(VOCAB_SIZE, D_BUS, ckpt["n_bands"], BAND_WIDTH).to(device=device, dtype=torch.bfloat16)
    for b in neo.bands:
        for pn in ("lam_d_logit", "lam_s_logit", "lam_a_logit", "w_gd", "w_ds", "coup_logit", "beta_raw"):
            getattr(b, pn).data = getattr(b, pn).data.float()
    sd = {k: v.to(device=device, dtype=neo.state_dict()[k].dtype) for k, v in ckpt["state_dict_fp16"].items()}
    neo.load_state_dict(sd, strict=True)

    # Zero-shock mount +2 Slow-Dendrite Neocortex bands (+1,024 -> 6,144 Neocortex)
    for k in range(2):
        ins_pos, z_new = neo.spawn_band_at_hotspot(len(neo.bands) - 1, device, seed=70000 + k)
        hl = torch.exp(torch.linspace(math.log(64.0), math.log(4096.0), BAND_WIDTH, device=device, dtype=torch.float32))
        lam_t = torch.pow(0.5, 1.0 / hl).clamp(0.95, 0.99985)
        neo.bands[ins_pos].lam_d_logit.data = torch.log(lam_t / (1.0 - lam_t))

    # Zero-shock mount +4 Biological Hippocampal Units (+2,048 EC-DG-CA3-CA1 -> Total N=8,192!)
    model = CorticoHippocampalLM(neo)
    for u in range(4):
        model.spawn_hippocampal_unit(device, seed=80000 + u)

    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    pt_base_2k = eval_ppl_2k(model, pt_val, device, seq_len=2048)
    qq_base_2k = eval_ppl_2k(model, qq_val, device, seq_len=2048)
    print(
        f"=== FULL REAL-HUMAN CORTICO-HIPPOCAMPAL START | N={model.total_neurons} (Neo={neo.total_neurons}, Hipp={model.hipp_neurons}) | "
        f"{n_params_m}M params | SEQ_LEN={SEQ_LEN} | Start PT_2K_PPL={pt_base_2k} | Start QQ_2K_PPL={qq_base_2k} ===",
        flush=True,
    )

    # Differential LR: Hippocampus + new slow-dendrite bands (7e-4), existing Neocortex (2.5e-4)
    lr_fast, lr_base = 7.0e-4, 2.5e-4
    fast_pfxs = ("hippocampus.", "neocortex.bands.10.", "neocortex.bands.11.", "neocortex.norm_out.")
    groups = {("f", True): [], ("f", False): [], ("b", True): [], ("b", False): []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_f = n.startswith(fast_pfxs)
        groups[("f" if is_f else "b", p.ndim >= 2)].append(p)
    scale_b = lr_base / lr_fast
    opt = torch.optim.AdamW([
        {"params": groups[("f", True)],  "lr": lr_fast, "weight_decay": 0.05, "lr_scale": 1.0},
        {"params": groups[("f", False)], "lr": lr_fast, "weight_decay": 0.0,  "lr_scale": 1.0},
        {"params": groups[("b", True)],  "lr": lr_base, "weight_decay": 0.04, "lr_scale": scale_b},
        {"params": groups[("b", False)], "lr": lr_base, "weight_decay": 0.0,  "lr_scale": scale_b},
    ], betas=(0.9, 0.95), fused=True)

    rng = np.random.default_rng(20261129)
    hist = [{"step": 0, "pt_2k_ppl": pt_base_2k, "qq_2k_ppl": qq_base_2k}]
    t_tr, t_win, run_l, tok_cnt = time.time(), time.time(), 0.0, 0
    best_score = pt_base_2k + qq_base_2k

    for step in range(1, TOTAL_STEPS + 1):
        model.train()
        if step <= 250:
            mult = step / 250.0
        else:
            mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - 250) / (TOTAL_STEPS - 250)))
        for pg in opt.param_groups:
            pg["lr"] = lr_fast * pg["lr_scale"] * mult

        # Original mixed text data batch (BATCH=10, SEQ_LEN=2048 -> 20,480 tokens/step):
        # 6 Full Real Human Prose (60%) + 4 Full 24-Group Real Human QQ Chat (40%)
        b_seqs = []
        for _ in range(6):
            p = int(rng.integers(0, len(pt_tr) - SEQ_LEN - 2))
            b_seqs.append(np.asarray(pt_tr[p : p + SEQ_LEN + 1], dtype=np.int64))
        for _ in range(4):
            p = int(rng.integers(0, len(qq_tr) - SEQ_LEN - 2))
            b_seqs.append(np.asarray(qq_tr[p : p + SEQ_LEN + 1], dtype=np.int64))
        batch_np = np.stack(b_seqs, axis=0)
        wts_np = compute_real_callback_weights(batch_np, min_dist=64, rare_tid=300, boost=2.0)

        inp = torch.from_numpy(batch_np).to(device)
        wts = torch.from_numpy(wts_np).to(device)

        loss = forward_ckpt_weighted_loss(model, inp, wts)
        assert torch.isfinite(loss), f"NaN at step {step}"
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
            pt_ev = eval_ppl_2k(model, pt_val, device, seq_len=2048)
            qq_ev = eval_ppl_2k(model, qq_val, device, seq_len=2048)
            _ = [b.migrate_3d(lr_pos=0.10) for b in model.neocortex.bands]
            print(
                f"  [FullHuman | {step:>4d}/{TOTAL_STEPS} | {step*BATCH_SIZE*SEQ_LEN/1e6:>5.1f}M tok | {time.time()-t_tr:>6.1f}s | "
                f"{tok_cnt/dt_w:>6.0f} tok/s | {gpu_mb/1024:.1f}GB | {pwr:.0f}W] "
                f"train_ppl={math.exp(min(run_l/EVAL_EVERY,15)):.1f} | PT_2K_PPL={pt_ev} | QQ_2K_PPL={qq_ev}",
                flush=True,
            )
            hist.append({"step": step, "tokens_m": round(step * BATCH_SIZE * SEQ_LEN / 1e6, 1), "pt_2k_ppl": pt_ev, "qq_2k_ppl": qq_ev})
            if pt_ev + qq_ev < best_score:
                best_score = pt_ev + qq_ev
                torch.save({
                    "n_neo_bands": len(model.neocortex.bands),
                    "n_hipp_units": len(model.hippocampus),
                    "total_neurons": model.total_neurons,
                    "pt_2k_ppl": pt_ev, "qq_2k_ppl": qq_ev, "step": step,
                    "state_dict_fp16": {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()},
                }, OUT_DIR / "cortico_hipp_fullhuman_best_fp16.pt")
            run_l, tok_cnt, t_win = 0.0, 0, time.time()

    # Final De-Assistantized Natural Human Chat + 2K Prose Evaluation
    print("\n=== DE-ASSISTANTIZED NATURAL HUMAN GENERATION & TICK TEST ===", flush=True)
    prompts = [
        ("日常朋友闲聊", "阿明：刚下班累死了，喝了杯冰美式才缓过来，你今天干嘛了\n小林："),
        ("深夜情绪吐槽", "阿明：今天被甲方改了八版方案，真的心态崩了\n老周："),
        ("电影闲聊", "阿明：周末想找部硬核科幻片看看，有啥推荐的没\n小雨："),
        ("多人群聊插话", "阿杰：我刚换了张5090显卡，跑本地模型直接起飞\n小陈：啥？32G显存那张？功耗高不高啊\n老周：先别聊显卡了，今晚吃火锅还是烧烤\n阿杰："),
        ("自然中文长文续写", "深秋的傍晚，风从湖面吹过来带着一点凉意。他站在桥头看着远处亮起的路灯，忽然想起三年前"),
        ("知识科普自然表达", "地球之所以能够保持稳定的液态水环境，一方面取决于它与太阳之间的轨道距离，另一方面"),
    ]
    gens = []
    total_cliches = 0
    for tag, pr in prompts:
        g = human_stream_generate(model, tok, pr, device, max_new=96, temp=0.72, top_k=40)
        total_cliches += len(g["ai_cliche_hits"])
        gens.append({"tag": tag, "prompt": pr, **g})
        print(f"  [{tag} | {g['tok_s']} tok/s | settle={g['avg_settle_tick']}/16 | hipp_flip={g['hipp_flip_pct']}% | ai_cliche={len(g['ai_cliche_hits'])}]\n    {g['generated']}", flush=True)

    rep = {
        "total_neurons": model.total_neurons,
        "neocortex_neurons": neo.total_neurons,
        "hippocampus_neurons": model.hipp_neurons,
        "params_m": n_params_m,
        "total_tokens_m": round(TOTAL_STEPS * BATCH_SIZE * SEQ_LEN / 1e6, 1),
        "seq_len": SEQ_LEN,
        "start_pt_2k_ppl": pt_base_2k, "final_pt_2k_ppl": hist[-1]["pt_2k_ppl"],
        "start_qq_2k_ppl": qq_base_2k, "final_qq_2k_ppl": hist[-1]["qq_2k_ppl"],
        "total_ai_cliche_hits": total_cliches,
        "history": hist, "generations": gens,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    rep_path = OUT_DIR / "cortico_hipp_fullhuman_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n")
    print(f"\nFULL-HUMAN SCALE TRAINING DONE in {time.time()-t0:.1f}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
