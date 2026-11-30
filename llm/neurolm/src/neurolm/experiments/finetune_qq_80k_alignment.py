"""Portable historical recipe. See docs/TRAINING.md for data and numerical limitations."""
from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload

import gzip, json, math, pathlib, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer

from .train_spatial_neurogenesis_lm import SpatialNeurogenesisLM, query_gpu, OUT_DIR, TOK_PATH, VOCAB_SIZE, D_BUS, BAND_WIDTH, POWER_LIMIT_W
from .train_hippocampal_neurogenesis import CorticoHippocampalLM, EOS_ID, IMG_HASH_RE
from .train_full_human_scale import HUMAN_NICKS, AI_CLICHES, FULL_PRETRAIN_BIN, eval_ppl_2k, human_stream_generate

QQ_CLEAN_GZ = PRIVATE_DATA_DIR / "texts_clean.jsonl.gz"
QQ_REPLIES_GZ = PRIVATE_DATA_DIR / "replies_at_v4.jsonl.gz"
FULLHUMAN_CKPT = OUT_DIR / "cortico_hipp_fullhuman_best_fp16.pt"
ALIGN_CACHE = OUT_DIR / "qq_80k_align_samples.pt"

MAX_SEQ = 512
BATCH_SIZE = 16       # 16 real reply-alignment dialogues/step
ALIGN_STEPS = 3000    # ~48,000 aligned dialogue updates (~1 full pass over clean train set)
EVAL_EVERY = 500


def build_80k_qq_reply_dataset(tok: Tokenizer):
    if ALIGN_CACHE.exists():
        data = load_payload(ALIGN_CACHE, map_location="cpu", weights_only=True)
        print(f"Loaded cached 80K QQ alignment dataset: train={len(data['train']):,}, val={len(data['val']):,}", flush=True)
        return data["train"], data["val"]

    t0 = time.time()
    # Stream texts_clean and replies_at_v4 in lockstep (1-to-1 row aligned, 828,704 rows)
    ring_by_g: dict[int, list[tuple[str, str]]] = {}
    samples = []
    rng = random.Random(2026)

    with gzip.open(QQ_CLEAN_GZ, "rt", encoding="utf-8") as ft, \
         gzip.open(QQ_REPLIES_GZ, "rt", encoding="utf-8") as fr:
        for lt, lr in zip(ft, fr):
            try:
                ot = json.loads(lt)
                or_ = json.loads(lr)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Invalid JSON input record") from exc
            g = int(ot.get("g", 0))
            sp = str(ot.get("sp", "u"))
            txt = IMG_HASH_RE.sub("", (ot.get("t") or "")).strip()
            hist = ring_by_g.setdefault(g, [])

            parent_off = int(or_[0])
            if parent_off >= 0 and len(or_) >= 3:
                parent_txt = IMG_HASH_RE.sub("", (or_[1] or "")).strip()
                reply_txt = IMG_HASH_RE.sub("", (or_[2] or "")).strip()
                if len(parent_txt) >= 2 and len(reply_txt) >= 2 and len(reply_txt) <= 200:
                    # Build local natural-nickname context from last 8 messages in same group
                    ctx_msgs = hist[-8:]
                    sp_map: dict[str, str] = {}
                    nicks = list(HUMAN_NICKS)
                    rng.shuffle(nicks)
                    lines = []
                    for csp, ctxt in ctx_msgs:
                        if not ctxt:
                            continue
                        if csp not in sp_map:
                            sp_map[csp] = nicks[len(sp_map) % len(nicks)]
                        lines.append(f"{sp_map[csp]}：{ctxt}")
                    if sp not in sp_map:
                        sp_map[sp] = nicks[len(sp_map) % len(nicks)]
                    me = sp_map[sp]
                    # If parent_txt isn't already the last line, include it cleanly
                    if not lines or parent_txt not in lines[-1]:
                        other = nicks[(len(sp_map)) % len(nicks)]
                        lines.append(f"{other}：{parent_txt}")
                    prompt = "\n".join(lines) + f"\n{me}："
                    p_ids = tok.encode(prompt).ids
                    r_ids = tok.encode(reply_txt).ids + [EOS_ID]
                    if len(p_ids) + len(r_ids) > MAX_SEQ:
                        p_ids = p_ids[-(MAX_SEQ - len(r_ids)):]
                    if len(p_ids) >= 4 and len(r_ids) >= 2:
                        samples.append((p_ids, r_ids))

            if txt and len(txt) <= 260:
                hist.append((sp, txt))
                if len(hist) > 12:
                    del hist[0]

    rng.shuffle(samples)
    cut = int(len(samples) * 0.98)
    tr_s, va_s = samples[:cut], samples[cut:]
    torch.save({"train": tr_s, "val": va_s}, ALIGN_CACHE)
    print(f"Built real QQ reply-alignment dataset in {time.time()-t0:.1f}s: total={len(samples):,} pairs (train={len(tr_s):,}, val={len(va_s):,})", flush=True)
    return tr_s, va_s


def collate_reply_batch(batch_pairs: list[tuple[list[int], list[int]]], device: str):
    max_l = max(len(p) + len(r) for p, r in batch_pairs)
    # Pad to multiple of 64 for fast CA3 chunkwise matmul!
    max_l = ((max_l + 63) // 64) * 64 + 1
    B = len(batch_pairs)
    inp = torch.zeros((B, max_l), dtype=torch.long)
    tgt = torch.full((B, max_l - 1), -100, dtype=torch.long)
    for i, (p_ids, r_ids) in enumerate(batch_pairs):
        seq = p_ids + r_ids
        L = len(seq)
        inp[i, :L] = torch.tensor(seq, dtype=torch.long)
        # Response-only loss strictly on r_ids!
        start_r = len(p_ids) - 1
        tgt[i, start_r : start_r + len(r_ids)] = torch.tensor(r_ids, dtype=torch.long)
    return inp.to(device), tgt.to(device)


def forward_align_loss(model: CorticoHippocampalLM, inp: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    x = model.neocortex.in_embed(inp[:, :-1])
    for b in model.neocortex.bands:
        x = checkpoint(b, x, use_reentrant=False)
    for h_unit in model.hippocampus:
        x = checkpoint(h_unit, x, use_reentrant=False)
    h = model.neocortex.norm_out(x)
    valid = (tgt != -100)
    if int(valid.sum().item()) == 0:
        return h.sum() * 0.0
    logits = F.linear(h[valid], model.neocortex.in_embed.weight)
    return F.cross_entropy(logits.float(), tgt[valid])


@torch.no_grad()
def eval_align_val(model: CorticoHippocampalLM, va_pairs, device: str, n_batches: int = 32) -> float:
    model.eval()
    tot, n = 0.0, 0
    bs = 16
    for i in range(min(n_batches, len(va_pairs) // bs)):
        inp, tgt = collate_reply_batch(va_pairs[i * bs : (i + 1) * bs], device)
        h = model.forward_hidden(inp[:, :-1])
        valid = (tgt != -100)
        if int(valid.sum().item()) == 0:
            continue
        logits = F.linear(h[valid], model.neocortex.in_embed.weight)
        tot += float(F.cross_entropy(logits.float(), tgt[valid]).item())
        n += 1
    return round(math.exp(min(tot / max(n, 1), 20.0)), 2)


def main():
    t0 = time.time()
    device = "cuda:0"
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = Tokenizer.from_file(str(TOK_PATH))
    tr_pairs, va_pairs = build_80k_qq_reply_dataset(tok)

    meta = json.loads((OUT_DIR / "pretrain_full_16k.meta.json").read_text())
    pt_all = np.memmap(FULL_PRETRAIN_BIN, dtype=np.uint16, mode="r", shape=(int(meta["n_tokens"]),))
    pt_sp = int(len(pt_all) * 0.99)
    pt_tr, pt_val = pt_all[:pt_sp], pt_all[pt_sp:]

    ckpt = load_payload(FULLHUMAN_CKPT, map_location="cpu", weights_only=True)
    neo = SpatialNeurogenesisLM(VOCAB_SIZE, D_BUS, ckpt["n_neo_bands"], BAND_WIDTH).to(device=device, dtype=torch.bfloat16)
    for b in neo.bands:
        for pn in ("lam_d_logit", "lam_s_logit", "lam_a_logit", "w_gd", "w_ds", "coup_logit", "beta_raw"):
            getattr(b, pn).data = getattr(b, pn).data.float()
    model = CorticoHippocampalLM(neo)
    for u in range(ckpt["n_hipp_units"]):
        model.spawn_hippocampal_unit(device, seed=u)
    sd = {k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in ckpt["state_dict_fp16"].items()}
    model.load_state_dict(sd, strict=True)

    align_base = eval_align_val(model, va_pairs, device)
    pt_base = eval_ppl_2k(model, pt_val, device, seq_len=2048)
    print(f"=== STAGE 2: 80K REAL QQ REPLY ALIGNMENT START | N={model.total_neurons} | Base Align_PPL={align_base} | Base PT_2K_PPL={pt_base} ===", flush=True)

    # Gentle alignment LR (protects full-human prose knowledge while sharpening real QQ reply precision!)
    lr_hipp, lr_neo = 2.0e-4, 8.0e-5
    groups = {("h", True): [], ("h", False): [], ("n", True): [], ("n", False): []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_h = n.startswith("hippocampus.") or n.startswith("neocortex.norm_out.")
        groups[("h" if is_h else "n", p.ndim >= 2)].append(p)
    scale_n = lr_neo / lr_hipp
    opt = torch.optim.AdamW([
        {"params": groups[("h", True)],  "lr": lr_hipp, "weight_decay": 0.03, "lr_scale": 1.0},
        {"params": groups[("h", False)], "lr": lr_hipp, "weight_decay": 0.0,  "lr_scale": 1.0},
        {"params": groups[("n", True)],  "lr": lr_neo,  "weight_decay": 0.02, "lr_scale": scale_n},
        {"params": groups[("n", False)], "lr": lr_neo,  "weight_decay": 0.0,  "lr_scale": scale_n},
    ], betas=(0.9, 0.95), fused=True)

    rng = np.random.default_rng(20261129)
    hist = [{"step": 0, "align_val_ppl": align_base, "pt_2k_ppl": pt_base}]
    best_align = align_base
    t_tr, t_win, run_l = time.time(), time.time(), 0.0

    for step in range(1, ALIGN_STEPS + 1):
        model.train()
        mult = (step / 100.0) if step <= 100 else (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - 100) / (ALIGN_STEPS - 100))))
        for pg in opt.param_groups:
            pg["lr"] = lr_hipp * pg["lr_scale"] * mult

        idxs = rng.integers(0, len(tr_pairs), size=BATCH_SIZE)
        inp, tgt = collate_reply_batch([tr_pairs[int(i)] for i in idxs], device)
        loss = forward_align_loss(model, inp, tgt)

        # Every 6th step mix a gentle 512-tok real human prose replay to keep PT_2K_PPL rock-solid!
        if step % 6 == 0:
            p0 = int(rng.integers(0, len(pt_tr) - 514))
            inp_pt = torch.from_numpy(np.asarray(pt_tr[p0 : p0 + 513], dtype=np.int64)).unsqueeze(0).to(device)
            loss = loss + 0.25 * model.forward_loss(inp_pt)

        assert torch.isfinite(loss), f"NaN at align step {step}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_l += float(loss.detach())

        if step % EVAL_EVERY == 0:
            util, gpu_mb, pwr = query_gpu()
            if pwr > POWER_LIMIT_W:
                time.sleep(0.1)
            al_ev = eval_align_val(model, va_pairs, device)
            pt_ev = eval_ppl_2k(model, pt_val, device, seq_len=2048)
            print(
                f"  [QQ80K-Align | {step:>4d}/{ALIGN_STEPS} | {time.time()-t_tr:>5.1f}s | {gpu_mb/1024:.1f}GB | {pwr:.0f}W] "
                f"train_loss={run_l/EVAL_EVERY:.3f} | Align_VAL_PPL={al_ev} | PT_2K_PPL={pt_ev} (ΔPT={pt_ev-pt_base:+.2f})",
                flush=True,
            )
            hist.append({"step": step, "align_val_ppl": al_ev, "pt_2k_ppl": pt_ev})
            if al_ev < best_align:
                best_align = al_ev
                torch.save({
                    "n_neo_bands": len(model.neocortex.bands),
                    "n_hipp_units": len(model.hippocampus),
                    "total_neurons": model.total_neurons,
                    "align_val_ppl": al_ev, "pt_2k_ppl": pt_ev,
                    "state_dict_fp16": {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()},
                }, OUT_DIR / "cortico_hipp_qq80k_aligned_best_fp16.pt")
            run_l = 0.0

    print("\n=== STAGE 2: DE-ASSISTANTIZED 80K QQ ALIGNED LIVE CHAT & TICK TEST ===", flush=True)
    prompts = [
        ("日常朋友闲聊", "阿明：刚下班累死了，喝了杯冰美式才缓过来，你今天干嘛了\n小林："),
        ("深夜情绪吐槽", "阿明：今天被甲方改了八版方案，真的心态崩了\n老周："),
        ("技术求助回复", "小陈：有没有大佬知道本地跑模型显存不够怎么解决啊，我才16G显存\n老周："),
        ("多人群聊插话", "阿杰：我刚换了张5090显卡，跑本地模型直接起飞\n小陈：啥？32G显存那张？功耗高不高啊\n老周：先别聊显卡了，今晚吃火锅还是烧烤\n阿杰："),
        ("跨轮话题回调", "阿杰：对了明天下午3点去B栋开会别忘了\n小陈：收到\n老周：昨晚那把游戏简直离谱，对面一直蹲我\n小雨：哈哈谁让你不插眼\n小陈：刚没看清，明天开会几点在哪来着\n阿杰："),
        ("自然中文长文保留测试", "深秋的傍晚，风从湖面吹过来带着一点凉意。他站在桥头看着远处亮起的路灯，忽然想起三年前"),
    ]
    gens = []
    tot_cliches = 0
    for tag, pr in prompts:
        g = human_stream_generate(model, tok, pr, device, max_new=88, temp=0.70, top_k=36)
        tot_cliches += len(g["ai_cliche_hits"])
        gens.append({"tag": tag, "prompt": pr, **g})
        print(f"  [{tag} | {g['tok_s']} tok/s | settle={g['avg_settle_tick']}/16 | hipp_flip={g['hipp_flip_pct']}% | ai_cliche={len(g['ai_cliche_hits'])}]\n    {g['generated']}", flush=True)

    rep = {
        "total_neurons": model.total_neurons,
        "train_pairs": len(tr_pairs), "val_pairs": len(va_pairs),
        "base_align_ppl": align_base, "best_align_ppl": best_align, "final_align_ppl": hist[-1]["align_val_ppl"],
        "base_pt_2k_ppl": pt_base, "final_pt_2k_ppl": hist[-1]["pt_2k_ppl"],
        "total_ai_cliche_hits": tot_cliches,
        "history": hist, "generations": gens, "elapsed_sec": round(time.time() - t0, 1),
    }
    rep_path = OUT_DIR / "cortico_hipp_qq80k_aligned_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSTAGE 2 (80K QQ ALIGNMENT) DONE in {time.time()-t0:.1f}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
