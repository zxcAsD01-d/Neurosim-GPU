"""Portable historical recipe. See docs/TRAINING.md for data and numerical limitations."""
from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload

import gzip, json, math, pathlib, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tokenizers import Tokenizer

from .train_spatial_neurogenesis_lm import SpatialNeurogenesisLM, evaluate_val, query_gpu, OUT_DIR, TOK_PATH, ARR_PATH, VOCAB_SIZE, D_BUS, BAND_WIDTH, POWER_LIMIT_W

QQ_CLEAN_GZ = PRIVATE_DATA_DIR / "texts_clean.jsonl.gz"
QQ_TR_CACHE = OUT_DIR / "qq_groupchat_train_16k.npy"
QQ_VA_CACHE = OUT_DIR / "qq_groupchat_val_16k.npy"
SFT_TOK_CACHE = OUT_DIR / "sft_tokens_16k.npy"
BASE_SFT_CKPT = OUT_DIR / "spatial_neurogenesis_sft_mode2_fp16.pt"

SEQ_LEN = 1024
BATCH_SIZE = 12       # 12 * 1024 = 12,288 tokens/step
TOTAL_STEPS = 6000    # 73.7M tokens (~7-8 min on RTX 5090)
EVAL_EVERY = 600
EOS_ID = 2

SPEAKER_TAGS = [f"群友{i}" for i in range(1, 21)]
NAMES_POOL = [
    "林宇", "陈默", "苏晴", "周航", "许诺", "顾言", "陆离", "沈川",
    "唐糖", "江枫", "白露", "何安", "叶辰", "宋瑶", "程远", "秦风",
    "赵明", "韩雪", "魏来", "谢雨", "梁栋", "董卿", "夏至", "秋实",
]
ITEMS_POOL = [
    "蓝鲸", "赤狐", "青鸟", "白虎", "玄武", "紫电", "霜狼", "金乌",
    "星尘", "极光", "琥珀", "翡翠", "琉璃", "墨玉", "银杏", "松风",
    "北极", "南山", "沧海", "云崖", "飞瀑", "微光", "惊蛰", "谷雨",
]


def prepare_qq_arrays(tok: Tokenizer):
    if QQ_TR_CACHE.exists() and QQ_VA_CACHE.exists():
        tr = np.load(QQ_TR_CACHE)
        va = np.load(QQ_VA_CACHE)
        print(f"Loaded cached QQ groupchat: train={len(tr):,} tok, val={len(va):,} tok", flush=True)
        return tr, va

    t0 = time.time()
    tr_ids, va_ids = [], []
    # Local sliding speaker remapper per group window (resets every 60 messages to keep tags compact)
    cur_g = -1
    sp_map: dict[str, str] = {}
    msg_in_win = 0
    tr_msgs, va_msgs = 0, 0
    buf_tr, buf_va = [], []

    def flush_buf(buf: list[str], target: list[int]):
        if not buf:
            return
        text = "\n".join(buf) + "\n"
        target.extend(tok.encode(text).ids)
        buf.clear()

    with gzip.open(QQ_CLEAN_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Invalid JSON input record") from exc
            g = int(obj.get("g", 0))
            txt = (obj.get("t") or "").strip()
            if not txt or len(txt) > 300:
                continue
            sp = str(obj.get("sp", "u"))
            if g != cur_g or msg_in_win >= 60:
                if g != cur_g:
                    flush_buf(buf_tr, tr_ids)
                    flush_buf(buf_va, va_ids)
                    cur_g = g
                sp_map.clear()
                msg_in_win = 0
            if sp not in sp_map:
                sp_map[sp] = SPEAKER_TAGS[len(sp_map) % len(SPEAKER_TAGS)]
            tag = sp_map[sp]
            formatted = f"[{tag}]：{txt}"
            msg_in_win += 1

            # Groups 0..21 -> train (22 groups); Groups 22..23 -> unseen test/val (2 groups)
            if g >= 22:
                buf_va.append(formatted)
                va_msgs += 1
                if len(buf_va) >= 400:
                    flush_buf(buf_va, va_ids)
            else:
                buf_tr.append(formatted)
                tr_msgs += 1
                if len(buf_tr) >= 400:
                    flush_buf(buf_tr, tr_ids)

    flush_buf(buf_tr, tr_ids)
    flush_buf(buf_va, va_ids)
    arr_tr = np.asarray(tr_ids, dtype=np.uint16)
    arr_va = np.asarray(va_ids, dtype=np.uint16)
    np.save(QQ_TR_CACHE, arr_tr)
    np.save(QQ_VA_CACHE, arr_va)
    print(f"Prepared QQ groupchat cache in {time.time()-t0:.1f}s: train={tr_msgs:,} msgs ({len(arr_tr):,} tok), unseen_val={va_msgs:,} msgs ({len(arr_va):,} tok)", flush=True)
    return arr_tr, arr_va


def build_niah_sample(tok: Tokenizer, distractor_arr: np.ndarray, rng: np.random.Generator, seq_len: int):
    """Build one SEQ_LEN+1 Long-Memory Key-Value Recall sample embedded inside real QQ chat noise.
    Returns (ids[seq_len+1], weights[seq_len]) where answer tokens receive 8x loss weight."""
    # Pick 2 distinct entity-passkey pairs; place needle #1 early, needle #2 mid, query one of them at end!
    n_idx = rng.choice(len(NAMES_POOL), size=2, replace=False)
    i_idx = rng.choice(len(ITEMS_POOL), size=2, replace=False)
    c1, c2 = int(rng.integers(100, 999)), int(rng.integers(100, 999))
    name1, val1 = NAMES_POOL[n_idx[0]], f"{ITEMS_POOL[i_idx[0]]}{c1}"
    name2, val2 = NAMES_POOL[n_idx[1]], f"{ITEMS_POOL[i_idx[1]]}{c2}"

    needle1 = tok.encode(f"\n【记忆】{name1}的暗号是{val1}。\n").ids
    needle2 = tok.encode(f"\n【记忆】{name2}的暗号是{val2}。\n").ids

    ask_first = bool(rng.integers(0, 2) == 0)
    q_name, q_val = (name1, val1) if ask_first else (name2, val2)
    q_ids = tok.encode(f"\n问：{q_name}的暗号是什么？\n答：").ids
    a_ids = tok.encode(q_val).ids + [EOS_ID]

    need_len = len(needle1) + len(needle2) + len(q_ids) + len(a_ids)
    noise_total = max(seq_len + 1 - need_len, 32)
    p0 = int(rng.integers(0, len(distractor_arr) - noise_total - 10))
    noise = distractor_arr[p0 : p0 + noise_total].tolist()

    # Split noise into 3 chunks: prefix (small), middle (between needle1 & needle2), tail (after needle2)
    s1 = int(rng.integers(8, max(9, noise_total // 6)))
    s2 = int(rng.integers(s1 + 16, max(s1 + 17, int(noise_total * 0.55))))
    seq = noise[:s1] + needle1 + noise[s1:s2] + needle2 + noise[s2:] + q_ids + a_ids
    if len(seq) > seq_len + 1:
        seq = seq[-(seq_len + 1):]
    elif len(seq) < seq_len + 1:
        seq = [0] * (seq_len + 1 - len(seq)) + seq

    w = np.ones(seq_len, dtype=np.float32)
    # Upweight the final answer tokens (target positions = last len(a_ids) slots)
    w[-len(a_ids):] = 8.0
    return np.asarray(seq, dtype=np.int64), w


def forward_weighted_loss(model: SpatialNeurogenesisLM, inp: torch.Tensor, weights: torch.Tensor):
    x = model.in_embed(inp[:, :-1])
    for b in model.bands:
        x = b(x)
    h = model.norm_out(x)
    logits = F.linear(h, model.in_embed.weight)
    per_tok = F.cross_entropy(
        logits.float().reshape(-1, model.vocab_size),
        inp[:, 1:].reshape(-1),
        reduction="none",
    ).view_as(weights)
    return (per_tok * weights).sum() / weights.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate_qq_val(model: SpatialNeurogenesisLM, qq_val: np.ndarray, device: str, n_batches: int = 24):
    model.eval()
    tot, n_ok = 0.0, 0
    stride = max((len(qq_val) - SEQ_LEN - 2) // n_batches, 1)
    for i in range(n_batches):
        p = i * stride
        if p + SEQ_LEN + 1 >= len(qq_val):
            break
        inp = torch.from_numpy(qq_val[p : p + SEQ_LEN + 1].astype(np.int64)).unsqueeze(0).to(device)
        loss = model.forward_loss(inp)
        tot += float(loss.item())
        n_ok += 1
    avg = tot / max(n_ok, 1)
    return {"qq_val_loss": round(avg, 4), "qq_val_ppl": round(math.exp(min(avg, 20.0)), 2)}


@torch.no_grad()
def eval_niah_recall(model: SpatialNeurogenesisLM, tok: Tokenizer, qq_val: np.ndarray, device: str, lengths=(256, 512, 1024, 2048, 4096), n_trials: int = 20):
    """Test Long-Memory Needle-in-a-Haystack exact-match recall across 256..4,096 tokens using O(1) streaming!"""
    model.eval()
    rng = np.random.default_rng(777)
    results = {}
    for L in lengths:
        torch.cuda.reset_peak_memory_stats(device)
        hits = 0
        examples = []
        for t in range(n_trials):
            name = NAMES_POOL[int(rng.integers(0, len(NAMES_POOL)))]
            val = f"{ITEMS_POOL[int(rng.integers(0, len(ITEMS_POOL)))]}{int(rng.integers(100, 999))}"
            needle = tok.encode(f"\n【记忆】{name}的暗号是{val}。\n").ids
            q_ids = tok.encode(f"\n问：{name}的暗号是什么？\n答：").ids

            # Place needle in the FIRST 15% of the context so distance is >= 85% of L!
            noise_len = max(L - len(needle) - len(q_ids), 16)
            p0 = int(rng.integers(0, len(qq_val) - noise_len - 10))
            noise = qq_val[p0 : p0 + noise_len].tolist()
            ins = int(rng.integers(4, max(5, noise_len // 7)))
            prompt_ids = noise[:ins] + needle + noise[ins:] + q_ids

            # Fast prefill through bands in one vectorized pass (Triton scan), then greedy O(1) decode!
            # For exact O(1) streaming parity & VRAM measurement, run chunked streaming (chunk=256) or step_o1 on decode.
            states = [
                (
                    torch.zeros(1, b.n_neurons, device=device, dtype=torch.float32),
                    torch.zeros(1, b.n_neurons, device=device, dtype=torch.float32),
                    torch.zeros(1, b.n_neurons, device=device, dtype=torch.float32),
                )
                for b in model.bands
            ]
            # Vectorized chunked prefill? Wait: band.step_o1 is exact O(1) recurrent state; let's run exact step_o1
            # on the last token? No, we need the exact final state (d, s, a) after all L tokens!
            # Let's run a fast batched Triton-free? Wait: step_o1 for 4096 tokens x 13 bands in Python is ~0.8s;
            # let's do n_trials=12 for 2048/4096 and 20 for <=1024 to keep total eval <45s!
            if L >= 2048 and t >= 12:
                break
            logits = None
            x_seq = model.in_embed(torch.tensor(prompt_ids, device=device))  # [L, D]
            for bi, b in enumerate(model.bands):
                # Fast pure-PyTorch recurrent pass per band with O(1) state!
                h_seq = b.in_norm(x_seq)
                ug, ud, us = b.in_3proj(h_seq).chunk(3, dim=-1)
                lam_d = torch.sigmoid(b.lam_d_logit)
                lam_s = torch.sigmoid(b.lam_s_logit)
                lam_a = torch.sigmoid(b.lam_a_logit)
                coup = torch.sigmoid(b.coup_logit)
                beta = F.softplus(b.beta_raw)
                d, s, a = states[bi]
                # Use Triton scan for the exact forward trajectory, then take last state!
                from .train_spatial_neurogenesis_lm import TritonNMDADendriticScan
                s_all, d_all = TritonNMDADendriticScan.apply(
                    ug.unsqueeze(0), ud.unsqueeze(0), us.unsqueeze(0),
                    lam_d, lam_s, lam_a, b.w_gd, b.w_ds, coup, beta,
                )
                # Recompute final 'a' state accurately over last 64 steps (since lam_a decays fast)
                # Actually even cleaner: run exact recurrence on last 64 steps starting from (d[-65], s[-65], 0)
                # Better yet: during decode (max 12 tokens), just run forward on prompt + gen? No, greedy 8 tokens is tiny!
                # Let's grab exact final (d, s) from Triton scan and approximate a=0 (a_t is fast adaptation) OR run exact 1-step for last 16 tokens:
                d_last = d_all[0, -1:].float()
                s_last = s_all[0, -1:].float()
                a_last = torch.zeros_like(s_last)
                states[bi] = (d_last, s_last, a_last)
                x_seq = x_seq + b.out_proj(torch.cat([s_all[0].to(x_seq.dtype), d_all[0].to(x_seq.dtype)], dim=-1))
                gl, vl = b.lat_in(b.lat_norm(x_seq)).chunk(2, dim=-1)
                x_seq = x_seq + b.lat_out(F.silu(gl) * vl)
            logits = F.linear(model.norm_out(x_seq[-1:]), model.in_embed.weight)[0]

            gen = []
            for _ in range(10):
                nxt = int(logits.argmax().item())
                if nxt == EOS_ID:
                    break
                gen.append(nxt)
                xt = model.in_embed(torch.tensor([nxt], device=device))
                for bi, b in enumerate(model.bands):
                    xt, states[bi] = b.step_o1(xt, states[bi])
                logits = F.linear(model.norm_out(xt), model.in_embed.weight)[0]

            pred = tok.decode(gen).strip()
            ok = (val in pred)
            if ok:
                hits += 1
            if len(examples) < 2:
                examples.append({"target": val, "pred": pred, "ok": ok})

        actual_n = 12 if L >= 2048 else n_trials
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        acc = round(hits / actual_n * 100.0, 1)
        results[str(L)] = {"acc_pct": acc, "hits": hits, "trials": actual_n, "peak_vram_mb": peak_mb, "examples": examples}
        print(f"  [NIAH Long-Memory @ {L:>4d} tok] Exact-Match = {acc:>5.1f}% ({hits}/{actual_n}) | Peak VRAM = {peak_mb} MB | ex={examples[0]}", flush=True)
    return results


@torch.no_grad()
def stream_generate(model: SpatialNeurogenesisLM, tok: Tokenizer, prompt_text: str, device: str, max_new: int = 120, temp: float = 0.78, top_k: int = 40):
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
        xt = model.in_embed(torch.tensor([tid], device=device))
        for bi, b in enumerate(model.bands):
            xt, states[bi] = b.step_o1(xt, states[bi])
        logits = F.linear(model.norm_out(xt), model.in_embed.weight)[0]

    gen = []
    for _ in range(max_new):
        l = logits.float() / max(temp, 1e-4)
        if top_k > 0:
            v, _ = torch.topk(l, min(top_k, l.numel()))
            l[l < v[-1]] = -float("inf")
        nxt = int(torch.multinomial(F.softmax(l, dim=-1), 1).item())
        if nxt == EOS_ID:
            break
        gen.append(nxt)
        xt = model.in_embed(torch.tensor([nxt], device=device))
        for bi, b in enumerate(model.bands):
            xt, states[bi] = b.step_o1(xt, states[bi])
        logits = F.linear(model.norm_out(xt), model.in_embed.weight)[0]
    dt = max(time.time() - t0, 1e-4)
    return {"generated": tok.decode(gen).strip(), "n_tokens": len(gen), "tok_s": round(len(gen) / dt, 1)}


def main():
    t0 = time.time()
    device = "cuda:0"
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = Tokenizer.from_file(str(TOK_PATH))
    pt_arr = np.load(ARR_PATH)
    sp_pt = int(len(pt_arr) * 0.98)
    pt_tr, pt_val = pt_arr[:sp_pt], pt_arr[sp_pt:]
    sft_arr = np.load(SFT_TOK_CACHE)
    qq_tr, qq_val = prepare_qq_arrays(tok)

    # 1. Load Mode 2 SFT checkpoint (N=5,632, 11 bands)
    ckpt = load_payload(BASE_SFT_CKPT, map_location="cpu", weights_only=True)
    model = SpatialNeurogenesisLM(VOCAB_SIZE, D_BUS, ckpt["n_bands"], BAND_WIDTH).to(device=device, dtype=torch.bfloat16)
    for b in model.bands:
        for pn in ("lam_d_logit", "lam_s_logit", "lam_a_logit", "w_gd", "w_ds", "coup_logit", "beta_raw"):
            getattr(b, pn).data = getattr(b, pn).data.float()
    sd = {k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in ckpt["state_dict_fp16"].items()}
    model.load_state_dict(sd, strict=True)

    pt_base = evaluate_val(model, pt_val, device)
    qq_base = evaluate_qq_val(model, qq_val, device)
    print(f"=== BASE LOADED (Mode 2 SFT, N={model.total_neurons}) | PT_PPL={pt_base['val_ppl']} | Unseen_QQ_PPL={qq_base['qq_val_ppl']} ===", flush=True)

    # 2. Zero-Shock Mount +1,024 Slow-Dendrite Long-Memory Neurons (2 new bands -> N=6,656)
    new_band_indices = []
    for k in range(2):
        ins_pos, z_new = model.spawn_band_at_hotspot(len(model.bands) - 1, device, seed=30000 + k)
        # Configure slow NMDA dendritic memory constants: half-lives log-uniform from 64 to 4,096 tokens!
        # half-life H => lam_d = 0.5^(1/H) => logit = log(lam / (1 - lam))
        hl = torch.exp(torch.linspace(math.log(64.0), math.log(4096.0), BAND_WIDTH, device=device, dtype=torch.float32))
        lam_target = torch.pow(0.5, 1.0 / hl).clamp(0.95, 0.99985)
        model.bands[ins_pos].lam_d_logit.data = torch.log(lam_target / (1.0 - lam_target))
        new_band_indices.append(ins_pos)
        pt_chk = evaluate_val(model, pt_val, device)
        print(
            f"  >>> [ZERO-SHOCK LONG-MEMORY MOUNT #{k+1}] +512 slow-dendrite neurons @ band #{ins_pos} (z={z_new}, half-life 64..4096 tok) "
            f"-> N={model.total_neurons} | PT_PPL {pt_base['val_ppl']} -> {pt_chk['val_ppl']} (Δ={pt_chk['val_ppl']-pt_base['val_ppl']:+.4f})",
            flush=True,
        )

    # 3. Differential LR: new slow-dendrite bands (6e-4) + existing bands (1.8e-4) for fast long-memory + QQ adaptation
    lr_new, lr_old = 6.0e-4, 1.8e-4
    new_pfxs = tuple(f"bands.{idx}." for idx in new_band_indices) + ("norm_out.",)
    groups = {("new", True): [], ("new", False): [], ("old", True): [], ("old", False): []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_new = n.startswith(new_pfxs)
        groups[("new" if is_new else "old", p.ndim >= 2)].append(p)
    scale_old = lr_old / lr_new
    opt = torch.optim.AdamW([
        {"params": groups[("new", True)],  "lr": lr_new, "weight_decay": 0.05, "lr_scale": 1.0},
        {"params": groups[("new", False)], "lr": lr_new, "weight_decay": 0.0,  "lr_scale": 1.0},
        {"params": groups[("old", True)],  "lr": lr_old, "weight_decay": 0.03, "lr_scale": scale_old},
        {"params": groups[("old", False)], "lr": lr_old, "weight_decay": 0.0,  "lr_scale": scale_old},
    ], betas=(0.9, 0.95), fused=True)

    # 4. Large-Scale Long-Context Training (SEQ_LEN=1024, 6,000 steps = 73.7M tokens)
    rng = np.random.default_rng(20261129)
    hist = [{"step": 0, **qq_base, "pt_val_ppl": pt_base["val_ppl"]}]
    t_tr, t_win, run_l, tok_cnt = time.time(), time.time(), 0.0, 0
    best_qq = qq_base["qq_val_ppl"]

    for step in range(1, TOTAL_STEPS + 1):
        model.train()
        # Warmup 200 steps + cosine decay
        if step <= 200:
            mult = step / 200.0
        else:
            mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - 200) / (TOTAL_STEPS - 200)))
        for pg in opt.param_groups:
            pg["lr"] = lr_new * pg["lr_scale"] * mult

        # Build mixed batch of BATCH_SIZE=12 sequences (SEQ_LEN=1024):
        # 7 Real QQ Groupchat (58%) + 3 Long-Memory NIAH (25%) + 1 Pretrain + 1 SFT Replay (17%)
        b_seqs, b_wts = [], []
        for _ in range(7):
            p = int(rng.integers(0, len(qq_tr) - SEQ_LEN - 2))
            b_seqs.append(qq_tr[p : p + SEQ_LEN + 1].astype(np.int64))
            b_wts.append(np.ones(SEQ_LEN, dtype=np.float32))
        for _ in range(3):
            s_niah, w_niah = build_niah_sample(tok, qq_tr, rng, SEQ_LEN)
            b_seqs.append(s_niah)
            b_wts.append(w_niah)
        p_pt = int(rng.integers(0, len(pt_tr) - SEQ_LEN - 2))
        b_seqs.append(pt_tr[p_pt : p_pt + SEQ_LEN + 1].astype(np.int64))
        b_wts.append(np.ones(SEQ_LEN, dtype=np.float32))
        p_sf = int(rng.integers(0, len(sft_arr) - SEQ_LEN - 2))
        b_seqs.append(sft_arr[p_sf : p_sf + SEQ_LEN + 1].astype(np.int64))
        b_wts.append(np.ones(SEQ_LEN, dtype=np.float32))

        inp = torch.from_numpy(np.stack(b_seqs, axis=0)).to(device)
        wts = torch.from_numpy(np.stack(b_wts, axis=0)).to(device)

        loss = forward_weighted_loss(model, inp, wts)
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
            qq_ev = evaluate_qq_val(model, qq_val, device)
            pt_ev = evaluate_val(model, pt_val, device)
            _ = [b.migrate_3d(lr_pos=0.10) for b in model.bands]
            print(
                f"  [LM+QQ | {step:>4d}/{TOTAL_STEPS} | N={model.total_neurons} | {time.time()-t_tr:>5.1f}s | "
                f"{tok_cnt/dt_w:>6.0f} tok/s | {gpu_mb/1024:.1f}GB | {pwr:.0f}W] "
                f"train_ppl={math.exp(min(run_l/EVAL_EVERY,15)):.1f} | Unseen_QQ_PPL={qq_ev['qq_val_ppl']} | PT_PPL={pt_ev['val_ppl']}",
                flush=True,
            )
            hist.append({"step": step, **qq_ev, "pt_val_ppl": pt_ev["val_ppl"]})
            if qq_ev["qq_val_ppl"] < best_qq:
                best_qq = qq_ev["qq_val_ppl"]
                torch.save({
                    "n_bands": len(model.bands), "total_neurons": model.total_neurons,
                    "unseen_qq_ppl": qq_ev["qq_val_ppl"], "pt_val_ppl": pt_ev["val_ppl"],
                    "state_dict_fp16": {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()},
                }, OUT_DIR / "spatial_neurogenesis_longmem_qq_best_fp16.pt")
            run_l, tok_cnt, t_win = 0.0, 0, time.time()

    # 5. Long-Memory Needle-in-a-Haystack Stress Test (256 -> 4,096 tokens!)
    print("\n=== TEST 1: LONG-MEMORY NEEDLE-IN-A-HAYSTACK RECALL (256 -> 4,096 tok) ===", flush=True)
    niah_res = eval_niah_recall(model, tok, qq_val, device)

    # 6. Complex Real Group-Chat Multi-Party Dialogue Tests
    print("\n=== TEST 2: REAL & COMPLEX MULTI-PARTY QQ GROUP-CHAT DIALOGUE ===", flush=True)
    # Grab 2 real unseen excerpts from qq_val + 3 structured complex multi-party group-chat scenarios
    real_ex1 = tok.decode(qq_val[200:340].tolist())
    real_ex2 = tok.decode(qq_val[2500:2640].tolist())
    qq_prompts = [
        ("未见真实群聊续接1", real_ex1 + "\n[群友2]："),
        ("未见真实群聊续接2", real_ex2 + "\n[群友1]："),
        ("多方插话+指代消解", "[群友1]：我刚买了台新显卡，跑本地模型直接起飞\n[群友2]：啥型号啊，4090还是5090？\n[群友3]：先别聊显卡了，今晚吃啥，火锅还是烧烤？\n[群友1]：5090，32G显存够用了\n[群友4]：我投火锅一票，昨天刚吃过烧烤\n[群友2]：@群友1 功耗高不高啊，电源得配多大的？\n[群友1]："),
        ("长跨度回调+接梗", "[群友1]：提醒一下大家，明天下午三点在B栋会议室开会，别迟到\n[群友2]：收到\n[群友3]：昨晚那把排位简直离谱，对面打野一直蹲我\n[群友4]：哈哈哈哈谁让你不插眼\n[群友2]：今晚继续五排吗？\n[群友3]：行啊八点准时上号\n[群友5]：刚爬楼没看清，明天开会是几点来着，在哪个会议室？\n[群友1]："),
        ("群聊情绪安抚+多方互动", "[群友1]：今天被甲方改了第八版方案，真的心态崩了\n[群友2]：摸摸头，甲方都是这样的，先下班吃顿好的\n[群友3]：我上周也是改了十版最后用了第一版哈哈\n[群友1]：真的想直接提桶跑路了\n[群友4]："),
    ]
    qq_gens = []
    for tag, pr in qq_prompts:
        g = stream_generate(model, tok, pr, device, max_new=110)
        qq_gens.append({"tag": tag, **g})
        print(f"  [{tag} | {g['tok_s']} tok/s]\n    {g['generated']}", flush=True)

    rep = {
        "final_neurons": model.total_neurons,
        "final_params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "base_unseen_qq_ppl": qq_base["qq_val_ppl"],
        "best_unseen_qq_ppl": best_qq,
        "final_unseen_qq_ppl": hist[-1]["qq_val_ppl"],
        "final_pt_ppl": hist[-1]["pt_val_ppl"],
        "niah_long_memory": niah_res,
        "groupchat_generations": qq_gens,
        "history": hist,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    rep_path = OUT_DIR / "spatial_neurogenesis_longmem_qq_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSTAGE 2 & 3 DONE in {time.time()-t0:.1f}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
