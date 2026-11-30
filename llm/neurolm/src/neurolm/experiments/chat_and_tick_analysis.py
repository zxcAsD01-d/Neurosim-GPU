"""Portable historical recipe. See docs/TRAINING.md for data and numerical limitations."""
from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload

import json, math, pathlib, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .train_spatial_neurogenesis_lm import SpatialNeurogenesisLM, OUT_DIR, TOK_PATH, VOCAB_SIZE, D_BUS, BAND_WIDTH
from .train_hippocampal_neurogenesis import CorticoHippocampalLM, EOS_ID

CKPT_PATH = OUT_DIR / "cortico_hippocampal_best_fp16.pt"
REPORT_PATH = OUT_DIR / "daily_chat_and_tick_analysis.json"

PUNCT_SET = set("，。！？、：；“”‘’（）()[]【】,.!?:; \n\t~～…—-")
FUNC_SET = set("的了是在我你他她它们这那也就都还很吗呢吧啊哦嗯呀和与或跟对把被给到从向")


def load_brain(device: str) -> CorticoHippocampalLM:
    ckpt = load_payload(CKPT_PATH, map_location="cpu", weights_only=True)
    neo = SpatialNeurogenesisLM(VOCAB_SIZE, D_BUS, ckpt["n_neo_bands"], BAND_WIDTH).to(device=device, dtype=torch.bfloat16)
    for b in neo.bands:
        for pn in ("lam_d_logit", "lam_s_logit", "lam_a_logit", "w_gd", "w_ds", "coup_logit", "beta_raw"):
            getattr(b, pn).data = getattr(b, pn).data.float()
    model = CorticoHippocampalLM(neo)
    for u in range(ckpt["n_hipp_units"]):
        model.spawn_hippocampal_unit(device, seed=u)
    sd = {k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in ckpt["state_dict_fp16"].items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


class LiveBrainSession:
    """Maintains persistent O(1) Neocortical + Hippocampal state across multi-turn conversation."""
    def __init__(self, model: CorticoHippocampalLM, tok: Tokenizer, device: str):
        self.model = model
        self.tok = tok
        self.device = device
        self.n_neo = len(model.neocortex.bands)
        self.n_hipp = len(model.hippocampus)
        self.total_ticks = self.n_neo + self.n_hipp  # 13 + 4 = 17 synaptic ticks per token
        self.reset()

    def reset(self):
        self.neo_st = [
            (
                torch.zeros(1, b.n_neurons, device=self.device, dtype=torch.float32),
                torch.zeros(1, b.n_neurons, device=self.device, dtype=torch.float32),
                torch.zeros(1, b.n_neurons, device=self.device, dtype=torch.float32),
            )
            for b in self.model.neocortex.bands
        ]
        self.hipp_st = [u.init_o1_state(self.device) for u in self.model.hippocampus]
        self.last_logits = None
        self.last_tick_logits = None
        self.total_seen_tokens = 0

    @torch.no_grad()
    def _step_one_token_with_probes(self, tid: int, record_probes: bool = False):
        xt = self.model.neocortex.in_embed(torch.tensor([tid], device=self.device))
        emb_w = self.model.neocortex.in_embed.weight
        norm_out = self.model.neocortex.norm_out
        tick_top1 = []
        tick_logits = [] if record_probes else None

        for bi, b in enumerate(self.model.neocortex.bands):
            xt, self.neo_st[bi] = b.step_o1(xt, self.neo_st[bi])
            if record_probes:
                lg = F.linear(norm_out(xt), emb_w)[0].float()
                tick_logits.append(lg)
                tick_top1.append(int(lg.argmax().item()))

        for hi, u in enumerate(self.model.hippocampus):
            xt, self.hipp_st[hi] = u.step_o1(xt, self.hipp_st[hi])
            if record_probes:
                lg = F.linear(norm_out(xt), emb_w)[0].float()
                tick_logits.append(lg)
                tick_top1.append(int(lg.argmax().item()))

        final_logits = tick_logits[-1] if record_probes else F.linear(norm_out(xt), emb_w)[0].float()
        self.last_logits = final_logits
        self.last_tick_logits = tick_logits
        self.total_seen_tokens += 1
        return final_logits, tick_logits, tick_top1

    @torch.no_grad()
    def feed_text(self, text: str):
        ids = self.tok.encode(text).ids
        for i, tid in enumerate(ids):
            # Record probes on the very last prompt token (which predicts the 1st generated token!)
            self._step_one_token_with_probes(tid, record_probes=(i == len(ids) - 1))

    @torch.no_grad()
    def generate_turn(self, max_new: int = 80, temp: float = 0.65, top_k: int = 32, stop_on_newline_role: bool = False):
        t0 = time.time()
        gen_ids = []
        token_traces = []

        for step in range(max_new):
            t_tok = time.time()
            logits = self.last_logits
            tick_logits = self.last_tick_logits

            if temp <= 0.05:
                nxt = int(logits.argmax().item())
            else:
                l = logits.clone() / temp
                if top_k > 0:
                    v, _ = torch.topk(l, min(top_k, l.numel()))
                    l[l < v[-1]] = -float("inf")
                nxt = int(torch.multinomial(F.softmax(l, dim=-1), 1).item())

            if nxt == EOS_ID:
                break

            # Analyze tick-by-tick settling for THIS chosen token `nxt`!
            probs_final = F.softmax(logits, dim=-1)
            ent_final = float(-(probs_final * probs_final.clamp_min(1e-12).log()).sum().item())
            p_final = float(probs_final[nxt].item())
            top1_final = int(logits.argmax().item())

            # Settling tick k* (1-indexed, 1..17): earliest tick where argmax == top1_final AND stays == top1_final through tick 17
            # Also track chosen_settling_tick: earliest tick where chosen `nxt` enters top-3 or reaches >=50% of its final prob
            tick_argmaxes = [int(lg.argmax().item()) for lg in tick_logits]
            tick_p_chosen = [round(float(F.softmax(lg, dim=-1)[nxt].item()), 4) for lg in tick_logits]
            settling_tick = self.total_ticks
            for k in range(self.total_ticks):
                if all(a == top1_final for a in tick_argmaxes[k:]):
                    settling_tick = k + 1
                    break

            # Did Hippocampus (ticks 14..17) change Neocortex's tick-13 Top-1 decision?
            neo_top1 = tick_argmaxes[self.n_neo - 1]
            hipp_flip = (neo_top1 != top1_final)
            p_neo_end = tick_p_chosen[self.n_neo - 1]
            p_hipp_end = tick_p_chosen[-1]
            hipp_prob_gain = round(p_hipp_end - p_neo_end, 4)

            tok_str = self.tok.decode([nxt])
            if all(ch in PUNCT_SET for ch in tok_str) or tok_str == "":
                cat = "punct"
            elif len(tok_str.strip()) == 1 and tok_str.strip() in FUNC_SET:
                cat = "func"
            else:
                cat = "content"

            gen_ids.append(nxt)
            # Advance brain state with the emitted token (with probes for the next token)
            self._step_one_token_with_probes(nxt, record_probes=True)
            dt_ms = round((time.time() - t_tok) * 1000.0, 2)

            token_traces.append({
                "pos": step,
                "token": tok_str,
                "tid": nxt,
                "category": cat,
                "settling_tick": settling_tick,           # 1..13 Neocortex, 14..17 Hippocampus
                "neo_top1_tok": self.tok.decode([neo_top1]),
                "final_top1_tok": self.tok.decode([top1_final]),
                "hipp_flip": hipp_flip,
                "p_neo_t13": p_neo_end,
                "p_hipp_t17": p_hipp_end,
                "hipp_prob_gain": hipp_prob_gain,
                "entropy": round(ent_final, 3),
                "ms": dt_ms,
            })

            if stop_on_newline_role:
                dec = self.tok.decode(gen_ids)
                if "\n用户：" in dec or "\n[群友" in dec:
                    # Trim trailing role marker
                    break

        text = self.tok.decode(gen_ids).strip()
        if stop_on_newline_role:
            for marker in ("\n用户：", "\n[群友"):
                if marker in text:
                    text = text.split(marker)[0].strip()
        dt = max(time.time() - t0, 1e-4)
        avg_settle = round(float(np.mean([x["settling_tick"] for x in token_traces])), 2) if token_traces else 0.0
        hipp_flip_rate = round(float(np.mean([x["hipp_flip"] for x in token_traces])) * 100.0, 1) if token_traces else 0.0
        return {
            "reply": text,
            "n_tokens": len(gen_ids),
            "tok_s": round(len(gen_ids) / dt, 1),
            "avg_settling_tick": avg_settle,
            "hipp_flip_pct": hipp_flip_rate,
            "token_traces": token_traces,
        }


def main():
    device = "cuda:0"
    torch.manual_seed(42)
    tok = Tokenizer.from_file(str(TOK_PATH))
    model = load_brain(device)
    print(f"Loaded CorticoHippocampalLM: Total N={model.total_neurons} (Neocortex={model.neocortex.total_neurons} [13 ticks], Hippocampus={model.hipp_neurons} [4 ticks])", flush=True)

    # =========================================================================
    # SESSION A: 1-on-1 Daily Chat (6 continuous turns with persistent O(1) state)
    # =========================================================================
    sess_a = LiveBrainSession(model, tok, device)
    turns_a = [
        "你好呀！今天过得怎么样？",
        "我刚忙完工作，喝了杯美式咖啡，准备歇一会儿。你平时喜欢喝什么？",
        "对了记住一下，我叫阿明，这周末打算去杭州西湖玩。",
        "最近有什么好看的科幻电影可以推荐一部吗？",
        "哈哈好，那周末去玩的时候需要注意些什么天气或者穿搭建议？",
        "考考你，还记得我叫什么名字、周末打算去哪玩吗？",
    ]
    print("\n================ SESSION A: 1对1 日常连续聊天 (共享持久 O(1) 脑状态) ================", flush=True)
    log_a = []
    for i, u_msg in enumerate(turns_a, 1):
        prefix = f"用户：{u_msg}\n助手：" if i == 1 else f"\n用户：{u_msg}\n助手："
        sess_a.feed_text(prefix)
        out = sess_a.generate_turn(max_new=72, temp=0.62, top_k=32, stop_on_newline_role=True)
        print(f"[Turn {i}] 用户: {u_msg}", flush=True)
        print(f"         助手: {out['reply']}", flush=True)
        print(f"         (len={out['n_tokens']} tok | {out['tok_s']} tok/s | avg_settle={out['avg_settling_tick']}/17 ticks | hipp_flip={out['hipp_flip_pct']}%)", flush=True)
        log_a.append({"turn": i, "user": u_msg, **out})

    # =========================================================================
    # SESSION B: Real Group-Chat Multi-Turn + Episodic Memory Tick Probe!
    # =========================================================================
    sess_b = LiveBrainSession(model, tok, device)
    turns_b = [
        ("[群友1]：大家晚上好，刚下班累死了，今天吃了啥？\n[群友2]：", 0.72),
        ("\n[群友1]：提醒一下大家，明天下午3点在B栋会议室开会，别迟到。\n[群友3]：收到！对了昨晚那把游戏打得真爽\n[群友4]：确实，今晚八点继续五排吗？\n[群友2]：", 0.72),
        ("\n[群友5]：刚爬楼没看清，明天开会是几点来着，在哪个地方？\n[群友1]：", 0.0),  # Zero-temp memory recall probe!
    ]
    print("\n================ SESSION B: 真实群聊日常互动 + 跨轮记忆回调 Tick 剖析 ================", flush=True)
    log_b = []
    for i, (prompt_chunk, tmp) in enumerate(turns_b, 1):
        sess_b.feed_text(prompt_chunk)
        out = sess_b.generate_turn(max_new=64, temp=tmp, top_k=32, stop_on_newline_role=(i < 3))
        print(f"[Group Turn {i}] 提示尾: {prompt_chunk.strip().splitlines()[-1]}", flush=True)
        print(f"               回复:   {out['reply']}", flush=True)
        print(f"               (len={out['n_tokens']} tok | {out['tok_s']} tok/s | avg_settle={out['avg_settling_tick']}/17 ticks | hipp_flip={out['hipp_flip_pct']}%)", flush=True)
        log_b.append({"turn": i, "prompt": prompt_chunk, **out})

    # =========================================================================
    # SESSION C: Pure Episodic Memory Recall Tick Dissection (Neocortex vs Hippocampus!)
    # =========================================================================
    sess_c = LiveBrainSession(model, tok, device)
    ep_prompt = (
        "[群友1]：聊个正事\n"
        "【记忆】林宇的暗号是蓝鲸482。\n"
        "[群友2]：今晚吃火锅还是烧烤啊\n"
        "[群友3]：我投火锅一票，昨天刚吃过烧烤\n"
        "[群友4]：行，那老地方七点半见\n"
        "[群友2]：好嘞，谁带一下饮料\n"
        "问：林宇的暗号是什么？\n答："
    )
    sess_c.feed_text(ep_prompt)
    out_c = sess_c.generate_turn(max_new=12, temp=0.0)
    print("\n================ SESSION C: 海马体精准回忆逐 Token Tick 透视 ================", flush=True)
    print(f"回忆输出: {out_c['reply']} (avg_settle={out_c['avg_settling_tick']}/17 ticks | hipp_flip={out_c['hipp_flip_pct']}%)", flush=True)
    for tr in out_c["token_traces"]:
        print(
            f"  tok='{tr['token']}' | settle_tick={tr['settling_tick']:>2d}/17 | "
            f"Neo@13='{tr['neo_top1_tok']}' (p={tr['p_neo_t13']:.3f}) -> Hipp@17='{tr['final_top1_tok']}' (p={tr['p_hipp_t17']:.3f}, Δp={tr['hipp_prob_gain']:+.3f}) | "
            f"hipp_flip={tr['hipp_flip']} | H={tr['entropy']:.2f} | {tr['ms']}ms",
            flush=True,
        )

    # =========================================================================
    # AGGREGATE TICK STATISTICS ACROSS ALL GENERATED TOKENS
    # =========================================================================
    all_traces = []
    for item in log_a:
        for tr in item["token_traces"]:
            all_traces.append({"source": "daily_chat", **tr})
    for item in log_b[:2]:
        for tr in item["token_traces"]:
            all_traces.append({"source": "group_chat", **tr})
    for tr in log_b[2]["token_traces"] + out_c["token_traces"]:
        all_traces.append({"source": "episodic_recall", **tr})

    def summarize(trs):
        if not trs:
            return {}
        st = [x["settling_tick"] for x in trs]
        return {
            "count": len(trs),
            "mean_settling_tick": round(float(np.mean(st)), 2),
            "median_settling_tick": round(float(np.median(st)), 1),
            "p90_settling_tick": round(float(np.percentile(st, 90)), 1),
            "neo_settled_pct": round(float(np.mean([x <= 13 for x in st])) * 100.0, 1),
            "hipp_settled_pct": round(float(np.mean([x > 13 for x in st])) * 100.0, 1),
            "hipp_flip_pct": round(float(np.mean([x["hipp_flip"] for x in trs])) * 100.0, 1),
            "mean_hipp_prob_gain": round(float(np.mean([x["hipp_prob_gain"] for x in trs])), 4),
            "mean_entropy": round(float(np.mean([x["entropy"] for x in trs])), 3),
            "mean_ms": round(float(np.mean([x["ms"] for x in trs])), 2),
        }

    stats = {
        "overall": summarize(all_traces),
        "by_category": {
            "punct": summarize([x for x in all_traces if x["category"] == "punct"]),
            "func": summarize([x for x in all_traces if x["category"] == "func"]),
            "content": summarize([x for x in all_traces if x["category"] == "content"]),
        },
        "by_task": {
            "daily_chat": summarize([x for x in all_traces if x["source"] == "daily_chat"]),
            "group_chat": summarize([x for x in all_traces if x["source"] == "group_chat"]),
            "episodic_recall": summarize([x for x in all_traces if x["source"] == "episodic_recall"]),
        },
    }
    print("\n================ PER-TOKEN TICK 统计汇总 (共 17 跳: 1~13 新皮层, 14~17 海马体) ================", flush=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)

    REPORT_PATH.write_text(json.dumps({
        "session_a_daily_chat": log_a,
        "session_b_group_chat": log_b,
        "session_c_episodic_probe": out_c,
        "tick_statistics": stats,
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSaved full trajectory & tick report -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
