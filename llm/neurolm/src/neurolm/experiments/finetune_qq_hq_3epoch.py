"""Portable historical recipe. See docs/TRAINING.md for data and numerical limitations."""
from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload

import gzip, json, math, pathlib, random, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer

from .train_spatial_neurogenesis_lm import SpatialNeurogenesisLM, query_gpu, OUT_DIR, TOK_PATH, VOCAB_SIZE, D_BUS, BAND_WIDTH, POWER_LIMIT_W
from .train_hippocampal_neurogenesis import CorticoHippocampalLM, EOS_ID, IMG_HASH_RE
from .train_full_human_scale import HUMAN_NICKS, AI_CLICHES, FULL_PRETRAIN_BIN, eval_ppl_2k, human_stream_generate
from .finetune_qq_80k_alignment import collate_reply_batch, forward_align_loss, eval_align_val

QQ_CLEAN_GZ = PRIVATE_DATA_DIR / "texts_clean.jsonl.gz"
QQ_REPLIES_GZ = PRIVATE_DATA_DIR / "replies_at_v4.jsonl.gz"
FULLHUMAN_CKPT = OUT_DIR / "cortico_hipp_fullhuman_best_fp16.pt"
HQ_CACHE = OUT_DIR / "qq_hq_substance_align_samples.pt"

MAX_SEQ = 512
BATCH_SIZE = 16
EPOCHS = 3
ZH_RE = re.compile(r"[\u4e00-\u9fff]")
URL_RE = re.compile(r"https?://\S+")


def clean_text(s: str) -> str:
    s = IMG_HASH_RE.sub("", s or "")
    s = URL_RE.sub("", s)
    s = re.sub(r"\[回复消息\]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_substantive_human_reply(reply: str, parent: str) -> bool:
    if len(reply) < 8 or len(reply) > 220 or len(parent) < 6:
        return False
    if reply.startswith("/") or reply.startswith(".") or reply.startswith("#"):
        return False
    zh_chars = ZH_RE.findall(reply)
    if len(zh_chars) < 5:
        return False
    # Filter pure repetition like "哈哈哈哈哈哈哈哈" or "啊啊啊啊啊啊"
    if len(set(zh_chars)) < 4:
        return False
    return True


def build_hq_qq_dataset(tok: Tokenizer):
    if HQ_CACHE.exists():
        data = load_payload(HQ_CACHE, map_location="cpu", weights_only=True)
        print(f"Loaded cached HQ QQ dataset: train={len(data['train']):,}, val={len(data['val']):,}", flush=True)
        return data["train"], data["val"]

    t0 = time.time()
    ring_by_g: dict[int, list[tuple[str, str]]] = {}
    samples = []
    raw_valid = 0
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
            txt = clean_text(ot.get("t") or "")
            hist = ring_by_g.setdefault(g, [])

            parent_off = int(or_[0])
            if parent_off >= 0 and len(or_) >= 3:
                raw_valid += 1
                parent_txt = clean_text(or_[1] or "")
                reply_txt = clean_text(or_[2] or "")
                # Strip leading @nickname from reply if present so reply is pure clean text
                reply_txt = re.sub(r"^@\S+\s*", "", reply_txt).strip()
                if is_substantive_human_reply(reply_txt, parent_txt):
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
                    if not lines or parent_txt not in lines[-1]:
                        other = nicks[len(sp_map) % len(nicks)]
                        lines.append(f"{other}：{parent_txt}")
                    prompt = "\n".join(lines) + f"\n{me}："
                    p_ids = tok.encode(prompt).ids
                    r_ids = tok.encode(reply_txt).ids + [EOS_ID]
                    if len(p_ids) + len(r_ids) > MAX_SEQ:
                        p_ids = p_ids[-(MAX_SEQ - len(r_ids)):]
                    if len(p_ids) >= 6 and len(r_ids) >= 4:
                        samples.append((p_ids, r_ids))

            if txt and len(txt) <= 240 and not txt.startswith("/"):
                hist.append((sp, txt))
                if len(hist) > 12:
                    del hist[0]

    rng.shuffle(samples)
    cut = int(len(samples) * 0.97)
    tr_s, va_s = samples[:cut], samples[cut:]
    torch.save({"train": tr_s, "val": va_s}, HQ_CACHE)
    avg_r_tok = round(float(np.mean([len(r) for _, r in tr_s[:2000]])), 1)
    print(f"Built HQ substantive QQ dataset in {time.time()-t0:.1f}s: {len(samples):,} / {raw_valid:,} kept (train={len(tr_s):,}, val={len(va_s):,}, avg_reply_tok={avg_r_tok})", flush=True)
    return tr_s, va_s


@torch.no_grad()
def run_persistent_4turn_chat(model: CorticoHippocampalLM, tok: Tokenizer, device: str):
    """4-turn continuous natural human chat with persistent O(1) Neocortical + Hippocampal state."""
    model.eval()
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

    def step_tid(tid: int):
        xt = model.neocortex.in_embed(torch.tensor([tid], device=device))
        for bi, b in enumerate(model.neocortex.bands):
            xt, neo_st[bi] = b.step_o1(xt, neo_st[bi])
        for hi, u in enumerate(model.hippocampus):
            xt, hipp_st[hi] = u.step_o1(xt, hipp_st[hi])
        return F.linear(norm_out(xt), emb_w)[0].float()

    turns = [
        "刚下班累死了，喝了杯冰美式才缓过来，你今天忙啥呢",
        "最近想换张显卡本地跑模型，5090 32G显存够不够用啊",
        "哈哈确实，那今晚准备吃点啥犒劳一下自己",
        "行，那周末有空一起打两把游戏或者出去吃顿火锅",
    ]
    transcript = []
    for i, u_msg in enumerate(turns, 1):
        pfx = f"阿明：{u_msg}\n小林：" if i == 1 else f"\n阿明：{u_msg}\n小林："
        logits = None
        for tid in tok.encode(pfx).ids:
            logits = step_tid(tid)
        gen = []
        for _ in range(72):
            l = logits / 0.72
            v, _ = torch.topk(l, 36)
            l[l < v[-1]] = -float("inf")
            nxt = int(torch.multinomial(F.softmax(l, dim=-1), 1).item())
            if nxt == EOS_ID:
                break
            gen.append(nxt)
            logits = step_tid(nxt)
        rep = tok.decode(gen).strip()
        transcript.append({"turn": i, "阿明": u_msg, "小林": rep})
        print(f"  [连续聊天 T{i}] 阿明：{u_msg}\n               小林：{rep}", flush=True)
    return transcript


def main():
    t0 = time.time()
    device = "cuda:0"
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = Tokenizer.from_file(str(TOK_PATH))
    tr_pairs, va_pairs = build_hq_qq_dataset(tok)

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

    steps_per_ep = max(len(tr_pairs) // BATCH_SIZE, 1)
    total_steps = steps_per_ep * EPOCHS
    eval_every = max(steps_per_ep // 2, 200)

    hq_base = eval_align_val(model, va_pairs, device)
    pt_base = eval_ppl_2k(model, pt_val, device, seq_len=2048)
    print(
        f"=== STAGE 2-HQ (≥8字高质量真实QQ 3 Epoch) START | N={model.total_neurons} | "
        f"train={len(tr_pairs):,} pairs | {EPOCHS} epochs = {total_steps} steps | "
        f"Base HQ_PPL={hq_base} | Base PT_2K_PPL={pt_base} ===",
        flush=True,
    )

    lr_hipp, lr_neo = 3.5e-4, 1.5e-4
    groups = {("h", True): [], ("h", False): [], ("n", True): [], ("n", False): []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_h = n.startswith("hippocampus.") or n.startswith("neocortex.norm_out.")
        groups[("h" if is_h else "n", p.ndim >= 2)].append(p)
    scale_n = lr_neo / lr_hipp
    opt = torch.optim.AdamW([
        {"params": groups[("h", True)],  "lr": lr_hipp, "weight_decay": 0.04, "lr_scale": 1.0},
        {"params": groups[("h", False)], "lr": lr_hipp, "weight_decay": 0.0,  "lr_scale": 1.0},
        {"params": groups[("n", True)],  "lr": lr_neo,  "weight_decay": 0.03, "lr_scale": scale_n},
        {"params": groups[("n", False)], "lr": lr_neo,  "weight_decay": 0.0,  "lr_scale": scale_n},
    ], betas=(0.9, 0.95), fused=True)

    rng = np.random.default_rng(20261129)
    hist = [{"step": 0, "epoch": 0.0, "hq_val_ppl": hq_base, "pt_2k_ppl": pt_base}]
    best_hq = hq_base
    t_tr, run_l = time.time(), 0.0

    # Shuffled epoch indices
    order = np.arange(len(tr_pairs))
    rng.shuffle(order)
    ptr = 0

    for step in range(1, total_steps + 1):
        model.train()
        warmup = min(200, total_steps // 15)
        mult = (step / warmup) if step <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(total_steps - warmup, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr_hipp * pg["lr_scale"] * mult

        if ptr + BATCH_SIZE > len(order):
            rng.shuffle(order)
            ptr = 0
        batch_idx = order[ptr : ptr + BATCH_SIZE]
        ptr += BATCH_SIZE

        inp, tgt = collate_reply_batch([tr_pairs[int(i)] for i in batch_idx], device)
        loss = forward_align_loss(model, inp, tgt)

        if step % 8 == 0:
            p0 = int(rng.integers(0, len(pt_tr) - 514))
            inp_pt = torch.from_numpy(np.asarray(pt_tr[p0 : p0 + 513], dtype=np.int64)).unsqueeze(0).to(device)
            loss = loss + 0.25 * model.forward_loss(inp_pt)

        assert torch.isfinite(loss), f"NaN at step {step}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_l += float(loss.detach())

        if step % eval_every == 0 or step == total_steps:
            util, gpu_mb, pwr = query_gpu()
            if pwr > POWER_LIMIT_W:
                time.sleep(0.1)
            hq_ev = eval_align_val(model, va_pairs, device)
            pt_ev = eval_ppl_2k(model, pt_val, device, seq_len=2048)
            ep = round(step / steps_per_ep, 2)
            print(
                f"  [QQ-HQ-3Ep | Ep {ep:>4.2f} | {step:>5d}/{total_steps} | {time.time()-t_tr:>5.1f}s | {gpu_mb/1024:.1f}GB | {pwr:.0f}W] "
                f"train_loss={run_l/max(1, eval_every if step % eval_every == 0 else step % eval_every):.3f} | "
                f"HQ_VAL_PPL={hq_ev} | PT_2K_PPL={pt_ev} (ΔPT={pt_ev-pt_base:+.2f})",
                flush=True,
            )
            hist.append({"step": step, "epoch": ep, "hq_val_ppl": hq_ev, "pt_2k_ppl": pt_ev})
            if hq_ev < best_hq:
                best_hq = hq_ev
                torch.save({
                    "n_neo_bands": len(model.neocortex.bands),
                    "n_hipp_units": len(model.hippocampus),
                    "total_neurons": model.total_neurons,
                    "epoch": ep, "hq_val_ppl": hq_ev, "pt_2k_ppl": pt_ev,
                    "state_dict_fp16": {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()},
                }, OUT_DIR / "cortico_hipp_qq_hq_3ep_best_fp16.pt")
            run_l = 0.0

    # Reload best checkpoint for clean evaluation
    best_ck = load_payload(OUT_DIR / "cortico_hipp_qq_hq_3ep_best_fp16.pt", map_location="cpu", weights_only=True)
    sd_b = {k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in best_ck["state_dict_fp16"].items()}
    model.load_state_dict(sd_b, strict=True)

    print("\n=== STAGE 2-HQ: 高质量真实人类对话与逐 Token Tick 实测 ===", flush=True)
    prompts = [
        ("日常朋友闲聊", "阿明：刚下班累死了，喝了杯冰美式才缓过来，你今天干嘛了\n小林："),
        ("深夜情绪吐槽", "阿明：今天被甲方改了八版方案，真的心态崩了\n老周："),
        ("技术求助回复", "小陈：有没有大佬知道本地跑模型显存不够怎么解决啊，我才16G显存\n老周："),
        ("多人群聊插话", "阿杰：我刚换了张5090显卡，跑本地模型直接起飞\n小陈：啥？32G显存那张？功耗高不高啊\n老周：先别聊显卡了，今晚吃火锅还是烧烤\n阿杰："),
        ("跨轮话题回调", "阿杰：对了明天下午3点去B栋开会别忘了\n小陈：收到\n老周：昨晚那把游戏简直离谱，对面一直蹲我\n小雨：哈哈谁让你不插眼\n小陈：刚没看清，明天开会几点在哪来着\n阿杰："),
        ("自然中文长文保留", "深秋的傍晚，风从湖面吹过来带着一点凉意。他站在桥头看着远处亮起的路灯，忽然想起三年前"),
    ]
    gens = []
    tot_cliches = 0
    for tag, pr in prompts:
        g = human_stream_generate(model, tok, pr, device, max_new=88, temp=0.72, top_k=36)
        tot_cliches += len(g["ai_cliche_hits"])
        gens.append({"tag": tag, "prompt": pr, **g})
        print(f"  [{tag} | {g['tok_s']} tok/s | settle={g['avg_settle_tick']}/16 | hipp_flip={g['hipp_flip_pct']}% | ai_cliche={len(g['ai_cliche_hits'])}]\n    {g['generated']}", flush=True)

    print("\n=== 4轮连续自然真人聊天（共享持久 O(1) 脑状态）===", flush=True)
    chat4 = run_persistent_4turn_chat(model, tok, device)

    rep = {
        "total_neurons": model.total_neurons,
        "train_hq_pairs": len(tr_pairs), "val_hq_pairs": len(va_pairs),
        "epochs": EPOCHS, "total_steps": total_steps,
        "base_hq_ppl": hq_base, "best_hq_ppl": best_hq,
        "base_pt_2k_ppl": pt_base, "final_pt_2k_ppl": hist[-1]["pt_2k_ppl"],
        "total_ai_cliche_hits": tot_cliches,
        "history": hist, "generations": gens, "continuous_4turn_chat": chat4,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    rep_path = OUT_DIR / "cortico_hipp_qq_hq_3ep_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSTAGE 2-HQ (3 EPOCHS) DONE in {time.time()-t0:.1f}s (best HQ_PPL={best_hq}) -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
