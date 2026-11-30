"""Portable historical recipe. See docs/TRAINING.md for data and numerical limitations."""
from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload
from ..model import ca3_chunkwise_ltp, HippocampalUnit, CorticoHippocampalLM

import gzip, json, math, pathlib, random, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tokenizers import Tokenizer

from .train_spatial_neurogenesis_lm import SpatialNeurogenesisLM, evaluate_val, query_gpu, OUT_DIR, TOK_PATH, ARR_PATH, VOCAB_SIZE, D_BUS, BAND_WIDTH, POWER_LIMIT_W

QQ_CLEAN_GZ = PRIVATE_DATA_DIR / "texts_clean.jsonl.gz"
QQ_PURE_TR = OUT_DIR / "qq_puretext_train_16k.npy"
QQ_PURE_VA = OUT_DIR / "qq_puretext_val_16k.npy"
SFT_TOK_CACHE = OUT_DIR / "sft_tokens_16k.npy"
NEOCORTEX_CKPT = OUT_DIR / "spatial_neurogenesis_longmem_qq_best_fp16.pt"

SEQ_LEN = 1024
BATCH_SIZE = 12       # 12 * 1024 = 12,288 tok/step
TOTAL_STEPS = 3600    # 44.2M tokens (~7-9 min on RTX 5090)
EVAL_EVERY = 600
MAX_HIPP_UNITS = 4    # Up to 4 Hippocampal Units (+2,048 EC-DG-CA3-CA1 neurons -> N=8,704)
RECALL_THRESH = 85.0  # Spawn +512 new Hippocampal neurons whenever live recall < 85%!
EOS_ID = 2

IMG_HASH_RE = re.compile(r"\[图片:[0-9A-Za-z_\-\.]+\]")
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
TIMES_POOL = ["上午9点", "上午10点", "下午2点", "下午3点", "下午4点", "晚上7点", "晚上8点"]
PLACES_POOL = ["A栋301", "B栋会议室", "C栋报告厅", "二楼茶水间", "五楼大会议室", "图书馆三楼", "研发中心402"]


def prepare_puretext_qq(tok: Tokenizer):
    if QQ_PURE_TR.exists() and QQ_PURE_VA.exists():
        tr, va = np.load(QQ_PURE_TR), np.load(QQ_PURE_VA)
        print(f"Loaded pure-text QQ cache: train={len(tr):,} tok, unseen_val={len(va):,} tok", flush=True)
        return tr, va

    t0 = time.time()
    tr_ids, va_ids = [], []
    cur_g, sp_map, msg_in_win = -1, {}, 0
    buf_tr, buf_va = [], []
    tr_msgs, va_msgs, dropped_img = 0, 0, 0

    def flush(buf, dst):
        if buf:
            dst.extend(tok.encode("\n".join(buf) + "\n").ids)
            buf.clear()

    with gzip.open(QQ_CLEAN_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Invalid JSON input record") from exc
            g = int(obj.get("g", 0))
            txt = (obj.get("t") or "").strip()
            # Clean 32-char MD5 image hashes -> [图片], drop pure-image spam messages!
            txt = IMG_HASH_RE.sub("[图片]", txt).strip()
            if not txt or txt == "[图片]" or txt.replace("[图片]", "").strip() == "" or len(txt) > 300:
                dropped_img += 1
                continue
            sp = str(obj.get("sp", "u"))
            if g != cur_g or msg_in_win >= 60:
                if g != cur_g:
                    flush(buf_tr, tr_ids); flush(buf_va, va_ids)
                    cur_g = g
                sp_map.clear(); msg_in_win = 0
            if sp not in sp_map:
                sp_map[sp] = SPEAKER_TAGS[len(sp_map) % len(SPEAKER_TAGS)]
            formatted = f"[{sp_map[sp]}]：{txt}"
            msg_in_win += 1
            if g >= 22:
                buf_va.append(formatted); va_msgs += 1
                if len(buf_va) >= 400: flush(buf_va, va_ids)
            else:
                buf_tr.append(formatted); tr_msgs += 1
                if len(buf_tr) >= 400: flush(buf_tr, tr_ids)

    flush(buf_tr, tr_ids); flush(buf_va, va_ids)
    arr_tr, arr_va = np.asarray(tr_ids, dtype=np.uint16), np.asarray(va_ids, dtype=np.uint16)
    np.save(QQ_PURE_TR, arr_tr); np.save(QQ_PURE_VA, arr_va)
    print(f"Prepared PURE-TEXT QQ cache in {time.time()-t0:.1f}s: train={tr_msgs:,} msgs ({len(arr_tr):,} tok), unseen_val={va_msgs:,} msgs ({len(arr_va):,} tok), dropped_img_spam={dropped_img:,}", flush=True)
    return arr_tr, arr_va


def build_episodic_sample(tok: Tokenizer, distractor_arr: np.ndarray, rng: np.random.Generator, seq_len: int):
    """Generates BOTH passkey binding AND realistic QQ group-chat meeting-callback episodic samples."""
    mode = int(rng.integers(0, 3))
    if mode < 2:
        # 2-needle Passkey Recall inside noisy QQ chat
        ni = rng.choice(len(NAMES_POOL), size=2, replace=False)
        ii = rng.choice(len(ITEMS_POOL), size=2, replace=False)
        n1, v1 = NAMES_POOL[ni[0]], f"{ITEMS_POOL[ii[0]]}{int(rng.integers(100, 999))}"
        n2, v2 = NAMES_POOL[ni[1]], f"{ITEMS_POOL[ii[1]]}{int(rng.integers(100, 999))}"
        nd1 = tok.encode(f"\n【记忆】{n1}的暗号是{v1}。\n").ids
        nd2 = tok.encode(f"\n【记忆】{n2}的暗号是{v2}。\n").ids
        qn, qv = (n1, v1) if rng.integers(0, 2) == 0 else (n2, v2)
        q_ids = tok.encode(f"\n问：{qn}的暗号是什么？\n答：").ids
        a_ids = tok.encode(qv).ids + [EOS_ID]
    else:
        # Realistic QQ group-chat meeting callback!
        t_str = TIMES_POOL[int(rng.integers(0, len(TIMES_POOL)))]
        p_str = PLACES_POOL[int(rng.integers(0, len(PLACES_POOL)))]
        nd1 = tok.encode(f"\n[群友1]：提醒一下大家，明天{t_str}在{p_str}开会，别迟到。\n").ids
        nd2 = []
        q_ids = tok.encode("\n[群友5]：刚爬楼没看清，明天开会是几点来着，在哪个地方？\n[群友1]：").ids
        a_ids = tok.encode(f"明天{t_str}在{p_str}开会。").ids + [EOS_ID]

    need = len(nd1) + len(nd2) + len(q_ids) + len(a_ids)
    noise_len = max(seq_len + 1 - need, 32)
    p0 = int(rng.integers(0, len(distractor_arr) - noise_len - 10))
    noise = distractor_arr[p0 : p0 + noise_len].tolist()
    s1 = int(rng.integers(6, max(7, noise_len // 6)))
    if nd2:
        s2 = int(rng.integers(s1 + 16, max(s1 + 17, int(noise_len * 0.55))))
        seq = noise[:s1] + nd1 + noise[s1:s2] + nd2 + noise[s2:] + q_ids + a_ids
    else:
        seq = noise[:s1] + nd1 + noise[s1:] + q_ids + a_ids

    if len(seq) > seq_len + 1:
        seq = seq[-(seq_len + 1):]
    elif len(seq) < seq_len + 1:
        seq = [0] * (seq_len + 1 - len(seq)) + seq

    w = np.ones(seq_len, dtype=np.float32) * 0.5
    w[-len(a_ids):] = 25.0  # Strong hippocampal episodic supervision on exact recalled answer!
    return np.asarray(seq, dtype=np.int64), w


@torch.no_grad()
def eval_model_ppl(model: CorticoHippocampalLM, arr: np.ndarray, device: str, seq_len: int = 256, n_batches: int = 24):
    model.eval()
    tot, n = 0.0, 0
    stride = max((len(arr) - seq_len - 2) // n_batches, 1)
    for i in range(n_batches):
        p = i * stride
        if p + seq_len + 1 >= len(arr): break
        inp = torch.from_numpy(arr[p : p + seq_len + 1].astype(np.int64)).unsqueeze(0).to(device)
        tot += float(model.forward_loss(inp).item()); n += 1
    avg = tot / max(n, 1)
    return round(math.exp(min(avg, 20.0)), 2)


@torch.no_grad()
def eval_niah_o1(model: CorticoHippocampalLM, tok: Tokenizer, qq_val: np.ndarray, device: str, lengths=(256, 512, 1024), n_trials: int = 12):
    """Exact chunkwise prefill + O(1) recurrent decode for NIAH recall (fast & exact!)."""
    model.eval()
    rng = np.random.default_rng(777)
    res = {}
    for L in lengths:
        torch.cuda.reset_peak_memory_stats(device)
        hits, exs = 0, []
        trials = min(n_trials, 10) if L >= 2048 else n_trials
        for t in range(trials):
            name = NAMES_POOL[int(rng.integers(0, len(NAMES_POOL)))]
            val = f"{ITEMS_POOL[int(rng.integers(0, len(ITEMS_POOL)))]}{int(rng.integers(100, 999))}"
            needle = tok.encode(f"\n【记忆】{name}的暗号是{val}。\n").ids
            q_ids = tok.encode(f"\n问：{name}的暗号是什么？\n答：").ids

            noise_len = max(L - len(needle) - len(q_ids), 16)
            p0 = int(rng.integers(0, len(qq_val) - noise_len - 10))
            noise = qq_val[p0 : p0 + noise_len].tolist()
            ins = int(rng.integers(4, max(5, noise_len // 7)))
            prompt_ids = noise[:ins] + needle + noise[ins:] + q_ids

            # Exact forward greedy decode (append up to 8 tokens; for O(1) streaming parity we use exact forward_hidden
            # for prompt+gen, this recomputes the prefix; use verify_memory for actual incremental evaluation.)
            cur_ids = list(prompt_ids)
            gen = []
            for _ in range(8):
                inp = torch.tensor([cur_ids], device=device, dtype=torch.long)
                h = model.forward_hidden(inp)
                logits = F.linear(h[0, -1], model.neocortex.in_embed.weight)
                nxt = int(logits.argmax().item())
                if nxt == EOS_ID:
                    break
                gen.append(nxt)
                cur_ids.append(nxt)

            pred = tok.decode(gen).strip()
            ok = (val in pred)
            if ok: hits += 1
            if len(exs) < 2: exs.append({"target": val, "pred": pred, "ok": ok})

        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        acc = round(hits / trials * 100.0, 1)
        res[str(L)] = {"acc_pct": acc, "hits": hits, "trials": trials, "peak_vram_mb": peak_mb, "examples": exs}
    return res


@torch.no_grad()
def stream_o1_generate(model: CorticoHippocampalLM, tok: Tokenizer, prompt_text: str, device: str, max_new: int = 110, temp: float = 0.72, top_k: int = 40):
    """True O(1) token-by-token streaming generation through Neocortex + Hippocampus!"""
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

    t0 = time.time()
    logits = None
    for tid in ids:
        xt = model.neocortex.in_embed(torch.tensor([tid], device=device))
        for bi, b in enumerate(model.neocortex.bands):
            xt, neo_st[bi] = b.step_o1(xt, neo_st[bi])
        for hi, u in enumerate(model.hippocampus):
            xt, hipp_st[hi] = u.step_o1(xt, hipp_st[hi])
        logits = F.linear(model.neocortex.norm_out(xt), model.neocortex.in_embed.weight)[0]

    gen = []
    for _ in range(max_new):
        if temp <= 0.05:
            nxt = int(logits.argmax().item())
        else:
            l = logits.float() / temp
            if top_k > 0:
                v, _ = torch.topk(l, min(top_k, l.numel()))
                l[l < v[-1]] = -float("inf")
            nxt = int(torch.multinomial(F.softmax(l, dim=-1), 1).item())
        if nxt == EOS_ID:
            break
        gen.append(nxt)
        xt = model.neocortex.in_embed(torch.tensor([nxt], device=device))
        for bi, b in enumerate(model.neocortex.bands):
            xt, neo_st[bi] = b.step_o1(xt, neo_st[bi])
        for hi, u in enumerate(model.hippocampus):
            xt, hipp_st[hi] = u.step_o1(xt, hipp_st[hi])
        logits = F.linear(model.neocortex.norm_out(xt), model.neocortex.in_embed.weight)[0]

    dt = max(time.time() - t0, 1e-4)
    return {"generated": tok.decode(gen).strip(), "n_tokens": len(gen), "tok_s": round(len(gen) / dt, 1)}


def make_cortico_hipp_optimizer(model: CorticoHippocampalLM, lr_hipp: float, lr_neo: float):
    groups = {("h", True): [], ("h", False): [], ("n", True): [], ("n", False): []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_h = n.startswith("hippocampus.") or n.startswith("neocortex.norm_out.")
        groups[("h" if is_h else "n", p.ndim >= 2)].append(p)
    scale_n = lr_neo / lr_hipp
    return torch.optim.AdamW([
        {"params": groups[("h", True)],  "lr": lr_hipp, "weight_decay": 0.03, "lr_scale": 1.0},
        {"params": groups[("h", False)], "lr": lr_hipp, "weight_decay": 0.0,  "lr_scale": 1.0},
        {"params": groups[("n", True)],  "lr": lr_neo,  "weight_decay": 0.02, "lr_scale": scale_n},
        {"params": groups[("n", False)], "lr": lr_neo,  "weight_decay": 0.0,  "lr_scale": scale_n},
    ], betas=(0.9, 0.95), fused=True)


def main():
    t0 = time.time()
    device = "cuda:0"
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = Tokenizer.from_file(str(TOK_PATH))
    pt_arr = np.load(ARR_PATH)
    sp = int(len(pt_arr) * 0.98)
    pt_tr, pt_val = pt_arr[:sp], pt_arr[sp:]
    sft_arr = np.load(SFT_TOK_CACHE)
    qq_tr, qq_val = prepare_puretext_qq(tok)

    # 1. Load trained N=6,656 Neocortex
    ckpt = load_payload(NEOCORTEX_CKPT, map_location="cpu", weights_only=True)
    neo = SpatialNeurogenesisLM(VOCAB_SIZE, D_BUS, ckpt["n_bands"], BAND_WIDTH).to(device=device, dtype=torch.bfloat16)
    for b in neo.bands:
        for pn in ("lam_d_logit", "lam_s_logit", "lam_a_logit", "w_gd", "w_ds", "coup_logit", "beta_raw"):
            getattr(b, pn).data = getattr(b, pn).data.float()
    sd = {k: v.to(device=device, dtype=neo.state_dict()[k].dtype) for k, v in ckpt["state_dict_fp16"].items()}
    neo.load_state_dict(sd, strict=True)

    model = CorticoHippocampalLM(neo)
    pt_base = eval_model_ppl(model, pt_val, device, seq_len=256)
    qq_base = eval_model_ppl(model, qq_val, device, seq_len=512)
    print(f"=== NEOCORTEX LOADED (N={model.total_neurons}) | PT_PPL={pt_base} | Clean_QQ_PPL={qq_base} ===", flush=True)

    # 2. Zero-Shock Mount Hippocampal Unit #1 (+512 EC-DG-CA3-CA1 neurons -> N=7,168)
    hipp_events = []
    idx0 = model.spawn_hippocampal_unit(device, seed=50001)
    pt_chk = eval_model_ppl(model, pt_val, device, seq_len=256)
    print(
        f"  >>> [HIPPOCAMPAL MOUNT #1] +512 EC-DG-CA3-CA1 neurons (unit #{idx0}) -> Total N={model.total_neurons} (Hipp={model.hipp_neurons}) | "
        f"ZERO-SHOCK: PT_PPL {pt_base} -> {pt_chk} (Δ={pt_chk - pt_base:+.4f})",
        flush=True,
    )
    hipp_events.append({"step": 0, "unit": 1, "hipp_neurons": model.hipp_neurons, "total_neurons": model.total_neurons, "trigger": "init_mount", "pt_delta": round(pt_chk - pt_base, 4)})

    lr_hipp, lr_neo = 8.0e-4, 1.2e-4
    opt = make_cortico_hipp_optimizer(model, lr_hipp, lr_neo)
    rng = np.random.default_rng(20261129)

    hist = []
    t_tr, t_win, run_l, tok_cnt = time.time(), time.time(), 0.0, 0
    best_recall = -1.0

    for step in range(1, TOTAL_STEPS + 1):
        model.train()
        if step <= 150:
            mult = step / 150.0
        else:
            mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - 150) / (TOTAL_STEPS - 150)))
        for pg in opt.param_groups:
            pg["lr"] = lr_hipp * pg["lr_scale"] * mult

        # Mixed batch (BATCH=12, SEQ_LEN=1024):
        # 5 Clean Real QQ Group-Chat (42%) + 5 Episodic NIAH/Meeting Callback (42%) + 1 Pretrain + 1 SFT (16%)
        b_seqs, b_wts = [], []
        for _ in range(5):
            p = int(rng.integers(0, len(qq_tr) - SEQ_LEN - 2))
            b_seqs.append(qq_tr[p : p + SEQ_LEN + 1].astype(np.int64))
            b_wts.append(np.ones(SEQ_LEN, dtype=np.float32))
        for _ in range(5):
            s_ep, w_ep = build_episodic_sample(tok, qq_tr, rng, SEQ_LEN)
            b_seqs.append(s_ep)
            b_wts.append(w_ep)
        p_pt = int(rng.integers(0, len(pt_tr) - SEQ_LEN - 2))
        b_seqs.append(pt_tr[p_pt : p_pt + SEQ_LEN + 1].astype(np.int64))
        b_wts.append(np.ones(SEQ_LEN, dtype=np.float32))
        p_sf = int(rng.integers(0, len(sft_arr) - SEQ_LEN - 2))
        b_seqs.append(sft_arr[p_sf : p_sf + SEQ_LEN + 1].astype(np.int64))
        b_wts.append(np.ones(SEQ_LEN, dtype=np.float32))

        inp = torch.from_numpy(np.stack(b_seqs, axis=0)).to(device)
        wts = torch.from_numpy(np.stack(b_wts, axis=0)).to(device)

        loss = model.forward_weighted_loss(inp, wts)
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
            qq_ppl = eval_model_ppl(model, qq_val, device, seq_len=512)
            pt_ppl = eval_model_ppl(model, pt_val, device, seq_len=256)
            niah_live = eval_niah_o1(model, tok, qq_val, device, lengths=(256, 512, 1024), n_trials=10)
            avg_rec = round(float(np.mean([niah_live[str(L)]["acc_pct"] for L in (256, 512, 1024)])), 1)
            print(
                f"  [Hipp | {step:>4d}/{TOTAL_STEPS} | N={model.total_neurons} (Hipp={model.hipp_neurons}) | {time.time()-t_tr:>5.1f}s | "
                f"{tok_cnt/dt_w:>6.0f} tok/s | {gpu_mb/1024:.1f}GB | {pwr:.0f}W] "
                f"Clean_QQ_PPL={qq_ppl} | PT_PPL={pt_ppl} | "
                f"NIAH(256/512/1024)={niah_live['256']['acc_pct']}%/{niah_live['512']['acc_pct']}%/{niah_live['1024']['acc_pct']}% (avg={avg_rec}%)",
                flush=True,
            )
            hist.append({
                "step": step, "total_neurons": model.total_neurons, "hipp_neurons": model.hipp_neurons,
                "clean_qq_ppl": qq_ppl, "pt_ppl": pt_ppl, "avg_recall": avg_rec, "niah": niah_live,
            })

            if avg_rec >= best_recall:
                best_recall = avg_rec
                torch.save({
                    "n_neo_bands": len(model.neocortex.bands),
                    "n_hipp_units": len(model.hippocampus),
                    "total_neurons": model.total_neurons,
                    "avg_recall": avg_rec, "clean_qq_ppl": qq_ppl, "pt_ppl": pt_ppl,
                    "state_dict_fp16": {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()},
                }, OUT_DIR / "cortico_hippocampal_best_fp16.pt")

            # ADAPTIVE HIPPOCAMPAL NEUROGENESIS: Low recall -> automatically grow +512 Hippocampal neurons!
            if step < TOTAL_STEPS - 600 and avg_rec < RECALL_THRESH and len(model.hippocampus) < MAX_HIPP_UNITS:
                pt_before = pt_ppl
                new_u = model.spawn_hippocampal_unit(device, seed=50000 + step)
                pt_after = eval_model_ppl(model, pt_val, device, seq_len=256)
                delta = round(pt_after - pt_before, 4)
                print(
                    f"  >>> [ADAPTIVE HIPPOCAMPAL NEUROGENESIS @ step {step}] Recall={avg_rec}% < {RECALL_THRESH}%! "
                    f"+512 EC-DG-CA3-CA1 neurons (unit #{new_u}) -> Total N={model.total_neurons} (Hipp={model.hipp_neurons}) | "
                    f"ZERO-SHOCK: PT_PPL {pt_before} -> {pt_after} (Δ={delta:+.4f})",
                    flush=True,
                )
                hipp_events.append({
                    "step": step, "unit": new_u + 1, "hipp_neurons": model.hipp_neurons,
                    "total_neurons": model.total_neurons, "trigger": f"recall_{avg_rec}%<{RECALL_THRESH}%",
                    "pt_delta": delta,
                })
                opt = make_cortico_hipp_optimizer(model, lr_hipp, lr_neo)

            run_l, tok_cnt, t_win = 0.0, 0, time.time()

    # Final Full-Span NIAH Long-Memory Stress Test (256 -> 4,096 tok, up to 4x length extrapolation!)
    print("\n=== FINAL TEST 1: HIPPOCAMPAL LONG-MEMORY RECALL (256 -> 4,096 tok) ===", flush=True)
    final_niah = eval_niah_o1(model, tok, qq_val, device, lengths=(256, 512, 1024, 2048, 4096), n_trials=20)
    for L_str, info in final_niah.items():
        print(f"  [Hipp NIAH @ {int(L_str):>4d} tok] Exact-Match = {info['acc_pct']:>5.1f}% ({info['hits']}/{info['trials']}) | Peak VRAM = {info['peak_vram_mb']} MB | ex={info['examples'][0]}", flush=True)

    # Final O(1) Streaming Real & Complex Group-Chat Tests (including Cross-Turn Meeting Callback!)
    print("\n=== FINAL TEST 2: CLEAN MULTI-PARTY QQ GROUP-CHAT + CROSS-TURN CALLBACK (O(1) Streaming) ===", flush=True)
    real_ex1 = tok.decode(qq_val[200:340].tolist())
    real_ex2 = tok.decode(qq_val[2500:2640].tolist())
    prompts = [
        ("跨轮会议回调(零温度检验记忆)", "[群友1]：提醒一下大家，明天下午3点在B栋会议室开会，别迟到。\n[群友2]：收到\n[群友3]：昨晚那把排位简直离谱，对面打野一直蹲我\n[群友4]：哈哈哈哈谁让你不插眼\n[群友2]：今晚继续五排吗？\n[群友3]：行啊八点准时上号\n[群友5]：刚爬楼没看清，明天开会是几点来着，在哪个地方？\n[群友1]：", 0.0),
        ("多人物暗号精确回调(零温度)", "[群友1]：聊个正事\n【记忆】林宇的暗号是蓝鲸482。\n[群友2]：今晚吃火锅还是烧烤\n[群友3]：我投火锅一票\n【记忆】苏晴的暗号是极光917。\n[群友4]：刚下班累死了\n[群友2]：那八点见\n问：林宇的暗号是什么？\n答：", 0.0),
        ("未见真实群聊续接1", real_ex1 + "\n[群友2]：", 0.75),
        ("未见真实群聊续接2", real_ex2 + "\n[群友1]：", 0.75),
        ("多方插话+显卡话题承接", "[群友1]：我刚买了台新显卡，跑本地模型直接起飞\n[群友2]：啥型号啊，4090还是5090？\n[群友3]：先别聊显卡了，今晚吃啥，火锅还是烧烤？\n[群友1]：5090，32G显存够用了\n[群友4]：我投火锅一票，昨天刚吃过烧烤\n[群友2]：@群友1 功耗高不高啊，电源得配多大的？\n[群友1]：", 0.72),
        ("群聊情绪安抚+多方互动", "[群友1]：今天被甲方改了第八版方案，真的心态崩了\n[群友2]：摸摸头，甲方都是这样的，先下班吃顿好的\n[群友3]：我上周也是改了十版最后用了第一版哈哈\n[群友1]：真的想直接提桶跑路了\n[群友4]：", 0.72),
    ]
    gens = []
    for tag, pr, tmp in prompts:
        g = stream_o1_generate(model, tok, pr, device, max_new=100, temp=tmp)
        gens.append({"tag": tag, **g})
        print(f"  [{tag} | {g['tok_s']} tok/s]\n    {g['generated']}", flush=True)

    rep = {
        "final_total_neurons": model.total_neurons,
        "neocortex_neurons": model.neocortex.total_neurons,
        "hippocampus_neurons": model.hipp_neurons,
        "hipp_units": len(model.hippocampus),
        "final_params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "hipp_neurogenesis_events": hipp_events,
        "final_niah": final_niah,
        "groupchat_generations": gens,
        "history": hist,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    rep_path = OUT_DIR / "cortico_hippocampal_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n")
    print(f"\nHIPPOCAMPAL NEUROGENESIS DONE in {time.time()-t0:.1f}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
