"""Portable historical recipe. See docs/TRAINING.md for data and numerical limitations."""
from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload

import json, math, pathlib, random, subprocess, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

DATA_PATH = WORK_DIR / "pretrain_hq_200m.jsonl"
OUT_DIR = WORK_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

VOCAB_SIZE = 16384
N_NEURONS = 4096
K_MAX = 2
SEQ_LEN = 64
BATCH_SIZE = 192
STAGE1_STEPS = 450
STAGE2_STEPS = 350
TOTAL_STEPS = STAGE1_STEPS + STAGE2_STEPS
EVAL_EVERY = 200
POWER_LIMIT_W = 540.0


from ..telemetry import query_gpu


def load_or_train_tokenizer(jsonl_path: pathlib.Path, tok_path: pathlib.Path) -> Tokenizer:
    if tok_path.exists():
        return Tokenizer.from_file(str(tok_path))
    t0 = time.time()
    print("1. Training compact 16K ByteLevel BPE tokenizer on MiniMind Pretrain HQ...", flush=True)
    texts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 120000:
                break
            try:
                t = json.loads(line).get("text", "").strip()
                if len(t) >= 20:
                    texts.append(t)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Invalid JSON input record") from exc
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, min_frequency=2, special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"])
    tok.train_from_iterator(texts, trainer=trainer)
    tok.save(str(tok_path))
    print(f"   Tokenizer ready in {time.time()-t0:.1f}s (vocab={tok.get_vocab_size()}) -> {tok_path}", flush=True)
    return tok


def build_token_corpus(jsonl_path: pathlib.Path, tok: Tokenizer, cache_path: pathlib.Path):
    if cache_path.exists():
        arr = np.load(cache_path)
        return arr
    t0 = time.time()
    print("2. Tokenizing MiniMind Pretrain HQ into contiguous packed token stream...", flush=True)
    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")
    chunks = []
    buf = []
    n_docs = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                t = json.loads(line).get("text", "").strip()
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Invalid JSON input record") from exc
            if len(t) < 20:
                continue
            buf.append(t)
            if len(buf) >= 2048:
                encs = tok.encode_batch(buf)
                for e in encs:
                    chunks.append(bos_id)
                    chunks.extend(e.ids)
                    chunks.append(eos_id)
                n_docs += len(buf)
                buf = []
    if buf:
        encs = tok.encode_batch(buf)
        for e in encs:
            chunks.append(bos_id)
            chunks.extend(e.ids)
            chunks.append(eos_id)
        n_docs += len(buf)
    arr = np.array(chunks, dtype=np.uint16)
    np.save(cache_path, arr)
    print(f"   Tokenized {n_docs:,} docs -> {len(arr):,} tokens in {time.time()-t0:.1f}s", flush=True)
    return arr


def apply_2to4_srste(w: torch.Tensor) -> torch.Tensor:
    """2:4 semi-structured sparse mask with Straight-Through Estimator (SR-STE)."""
    out_f, in_f = w.shape
    wv = w.view(out_f, in_f // 4, 4)
    _, idx_zero = torch.topk(wv.abs(), k=2, dim=-1, largest=False)
    mask = torch.ones_like(wv)
    mask.scatter_(-1, idx_zero, 0.0)
    w_sparse = (wv * mask).view(out_f, in_f)
    return w + (w_sparse - w).detach()


class SimConnectomeLM(nn.Module):
    """Pure Simulation-Neuron Connectome Language Model (N=4,096, 3-state NMDA Dendritic, Autonomous Emit Gate)."""

    def __init__(self, n_neurons: int = N_NEURONS, vocab_size: int = VOCAB_SIZE, use_2to4: bool = True):
        super().__init__()
        self.N = n_neurons
        self.n_in = n_neurons // 4
        self.n_out = n_neurons // 4
        self.n_int = n_neurons - self.n_in - self.n_out
        self.vocab_size = vocab_size
        self.use_2to4 = use_2to4

        # Single recurrent connectome synaptic matrix W_syn: [N -> 2N] (NMDA gate + dendritic/soma drive)
        self.w_syn = nn.Linear(n_neurons, n_neurons * 2, bias=False)
        nn.init.normal_(self.w_syn.weight, std=0.8 / math.sqrt(n_neurons))

        # LayerNorm on recurrent soma firing keeps synaptic drive numerically crisp over long open-loop rollout
        self.s_norm = nn.RMSNorm(n_neurons)

        # Heterogeneous multi-timescale biological constants (fast sensory/motor, slow associative pool)
        lam_d_init = torch.cat([
            torch.linspace(-1.5, 0.2, self.n_in),
            torch.linspace(-1.0, 3.2, self.n_int),
            torch.linspace(-1.5, 0.5, self.n_out),
        ])
        lam_s_init = torch.cat([
            torch.linspace(-1.8, 0.0, self.n_in),
            torch.linspace(-1.2, 2.8, self.n_int),
            torch.linspace(-1.8, 0.2, self.n_out),
        ])
        lam_a_init = torch.linspace(0.8, 4.0, n_neurons)

        self.lam_d_logit = nn.Parameter(lam_d_init)
        self.lam_s_logit = nn.Parameter(lam_s_init)
        self.lam_a_logit = nn.Parameter(lam_a_init)
        self.coup_logit = nn.Parameter(torch.zeros(n_neurons))
        self.beta_raw = nn.Parameter(torch.full((n_neurons,), -1.8))

        # Sensory Input Electrodes & Motor Output Electrodes (untied so sensory gain & logit scale never fight!)
        self.in_embed = nn.Embedding(vocab_size, self.n_in)
        self.in_norm = nn.RMSNorm(self.n_in)
        self.sensory_gain = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.out_norm = nn.RMSNorm(self.n_out * 2)
        self.lm_head = nn.Linear(self.n_out * 2, vocab_size, bias=False)
        self.emit_neuron = nn.Linear(self.n_out * 2, 1)
        nn.init.constant_(self.emit_neuron.bias, -0.4)

    def _get_w_syn(self) -> torch.Tensor:
        w = self.w_syn.weight
        return apply_2to4_srste(w) if self.use_2to4 else w

    def one_tick(
        self,
        s: torch.Tensor, d: torch.Tensor, a: torch.Tensor,
        in_drive: torch.Tensor | None,
        w_eff: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_n = self.s_norm(s.to(w_eff.dtype))
        syn = F.linear(s_n, w_eff)
        u_g, u_d = syn.float().chunk(2, dim=-1)
        if in_drive is not None:
            drv = self.in_norm(in_drive).float() * self.sensory_gain
            u_d = torch.cat([u_d[:, : self.n_in] + drv, u_d[:, self.n_in :]], dim=-1)

        lam_d = torch.sigmoid(self.lam_d_logit)
        lam_s = torch.sigmoid(self.lam_s_logit)
        lam_a = torch.sigmoid(self.lam_a_logit)
        coup = torch.sigmoid(self.coup_logit)
        beta = F.softplus(self.beta_raw)

        g_nmda = torch.sigmoid(u_g)
        d_new = lam_d * d + (1.0 - lam_d) * (g_nmda * torch.tanh(u_d))
        xs = (1.0 - coup) * u_d + coup * d_new - beta * a
        s_new = lam_s * s + (1.0 - lam_s) * F.silu(xs)
        a_new = lam_a * a + (1.0 - lam_a) * torch.sigmoid(s_new)
        return s_new, d_new, a_new

    def _chunk_ponder(self, s, d, a, emb_chunk, tgt_chunk, w_eff, k_max: int):
        """Checkpointable chunk of tokens (16 tokens per chunk keeps VRAM < 5 GB!)."""
        B, C, _ = emb_chunk.shape
        device = emb_chunk.device
        lm_loss_acc = s.new_zeros(())
        ent_p_acc = s.new_zeros(())
        exp_k_acc = s.new_zeros(())
        diff_loss_acc = s.new_zeros(())

        ks = torch.arange(1, k_max + 1, device=device, dtype=torch.float32).unsqueeze(0)
        for t in range(C):
            # Sensory injection tick (tick 0): excites [0..n_in-1] so next ticks propagate to motor electrodes!
            s, d, a = self.one_tick(s, d, a, emb_chunk[:, t], w_eff)
            rem = torch.ones(B, device=device, dtype=torch.float32)
            p_list, ce_list = [], []
            q1_ent = None
            for k in range(k_max):
                s, d, a = self.one_tick(s, d, a, None, w_eff)
                out_dual = torch.cat([s[:, self.N - self.n_out :], d[:, self.N - self.n_out :]], dim=-1)
                h_out = self.out_norm(out_dual.to(w_eff.dtype))
                logits = self.lm_head(h_out)
                ce_k = F.cross_entropy(logits.float(), tgt_chunk[:, t], reduction="none")
                p_emit = torch.sigmoid(self.emit_neuron(h_out).float()).squeeze(-1)

                if k == 0:
                    pk0 = F.softmax(logits.detach().float(), dim=-1)
                    q1_ent = -(pk0 * pk0.clamp(min=1e-8).log()).sum(dim=-1)
                if k < k_max - 1:
                    pk_h = rem * p_emit
                    rem = rem * (1.0 - p_emit)
                else:
                    pk_h = rem
                p_list.append(pk_h)
                ce_list.append(ce_k)

            P_k = torch.stack(p_list, dim=1)
            CE_k = torch.stack(ce_list, dim=1)
            exp_k = (P_k * ks).sum(dim=1)
            lm_loss_acc = lm_loss_acc + (P_k * CE_k).sum(dim=1).mean()
            ent_p_acc = ent_p_acc + (-(P_k * P_k.clamp(min=1e-8).log()).sum(dim=1).mean())
            exp_k_acc = exp_k_acc + exp_k.mean()
            # Difficulty target: low entropy (<2.5) -> ~1 tick, high entropy (>5.5) -> K_MAX ticks
            k_tgt = (1.0 + 0.38 * (q1_ent - 1.5).clamp(min=0.0)).clamp(1.0, float(k_max))
            diff_loss_acc = diff_loss_acc + F.mse_loss(exp_k, k_tgt)

        return s, d, a, lm_loss_acc / C, ent_p_acc / C, exp_k_acc / C, diff_loss_acc / C

    def forward_sequence(self, input_ids: torch.Tensor, k_max: int = K_MAX, chunk_len: int = 8):
        B, T = input_ids.shape
        device = input_ids.device
        emb = self.in_embed(input_ids[:, :-1])
        tgt = input_ids[:, 1:]
        T_eff = T - 1
        w_eff = self._get_w_syn()

        s = torch.zeros((B, self.N), device=device, dtype=torch.float32)
        d = torch.zeros((B, self.N), device=device, dtype=torch.float32)
        a = torch.zeros((B, self.N), device=device, dtype=torch.float32)

        lm_l, ent_l, ek_l, df_l, n_ch = 0.0, 0.0, 0.0, 0.0, 0
        for st in range(0, T_eff, chunk_len):
            en = min(st + chunk_len, T_eff)
            if self.training:
                s, d, a, c_lm, c_ent, c_ek, c_df = checkpoint(
                    self._chunk_ponder, s, d, a, emb[:, st:en], tgt[:, st:en], w_eff, k_max, use_reentrant=False
                )
            else:
                s, d, a, c_lm, c_ent, c_ek, c_df = self._chunk_ponder(s, d, a, emb[:, st:en], tgt[:, st:en], w_eff, k_max)
            lm_l = lm_l + c_lm; ent_l = ent_l + c_ent; ek_l = ek_l + c_ek; df_l = df_l + c_df
            n_ch += 1
        return lm_l / n_ch, ent_l / n_ch, ek_l / n_ch, df_l / n_ch, s.detach(), d.detach()


@torch.inference_mode()
def evaluate_val(model: SimConnectomeLM, val_arr: np.ndarray, device: str, n_batches: int = 12):
    model.eval()
    rng = np.random.default_rng(123)
    tot_ce, tot_ek = 0.0, 0.0
    int_samples = []
    for _ in range(n_batches):
        starts = rng.integers(0, len(val_arr) - SEQ_LEN - 2, size=BATCH_SIZE)
        batch = np.stack([val_arr[p : p + SEQ_LEN + 1] for p in starts], axis=0)
        inp = torch.from_numpy(batch.astype(np.int64)).to(device)
        lm_l, _, ek_l, _, s_last, d_last = model.forward_sequence(inp, k_max=K_MAX)
        tot_ce += float(lm_l.item())
        tot_ek += float(ek_l.item())
        int_samples.append(s_last[:, model.n_in : model.N - model.n_out].cpu())
    avg_ce = tot_ce / n_batches
    # Compute internal connectome effective rank (exp(entropy of normalized singular values))
    mat = torch.cat(int_samples, dim=0).float()
    mat = mat - mat.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(mat)
    p_sv = (sv / sv.sum().clamp(min=1e-8)).clamp(min=1e-12)
    eff_rank = float(torch.exp(-(p_sv * p_sv.log()).sum()).item())
    return {
        "val_ce": round(avg_ce, 4),
        "val_ppl": round(math.exp(min(avg_ce, 20.0)), 2),
        "avg_ticks": round(tot_ek / n_batches, 2),
        "internal_eff_rank": round(eff_rank, 1),
    }


@torch.inference_mode()
def generate_open_loop(model: SimConnectomeLM, tok: Tokenizer, prompt: str, device: str, max_new: int = 80, emit_thresh: float = 0.45):
    """True continuous-time open-loop generation with autonomous emit gate (O(1) per tick!)."""
    model.eval()
    w_eff = model._get_w_syn()
    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")
    p_ids = [bos_id] + tok.encode(prompt).ids

    s = torch.zeros((1, model.N), device=device, dtype=torch.float32)
    d = torch.zeros((1, model.N), device=device, dtype=torch.float32)
    a = torch.zeros((1, model.N), device=device, dtype=torch.float32)

    # Prefill prompt tick-by-tick (1 tick per prompt token, last token ponders!)
    for tid in p_ids[:-1]:
        drv = model.in_embed(torch.tensor([tid], device=device))
        s, d, a = model.one_tick(s, d, a, drv, w_eff)

    cur_id = p_ids[-1]
    gen_ids = []
    tot_ticks = 0
    torch.manual_seed(42)
    t0 = time.perf_counter()

    for _ in range(max_new):
        # Sensory injection tick first, then autonomous pondering ticks!
        drv = model.in_embed(torch.tensor([cur_id], device=device))
        s, d, a = model.one_tick(s, d, a, drv, w_eff)
        tot_ticks += 1
        logits = None
        for k in range(K_MAX):
            s, d, a = model.one_tick(s, d, a, None, w_eff)
            tot_ticks += 1
            out_dual = torch.cat([s[:, model.N - model.n_out :], d[:, model.N - model.n_out :]], dim=-1)
            h_out = model.out_norm(out_dual.to(w_eff.dtype))
            p_emit = float(torch.sigmoid(model.emit_neuron(h_out).float()).item())
            if p_emit >= emit_thresh or k == K_MAX - 1:
                logits = model.lm_head(h_out)[0].float()
                break

        for pid in set(gen_ids[-20:]):
            logits[pid] = logits[pid] / 1.15 if logits[pid] > 0 else logits[pid] * 1.15
        logits = logits / 0.78
        probs = F.softmax(logits, dim=-1)
        sp, si = torch.sort(probs, descending=True)
        keep = torch.cumsum(sp, dim=-1) <= 0.90; keep[0] = True
        fp = sp * keep.float(); fp /= fp.sum().clamp(min=1e-8)
        nxt_id = int(si[torch.multinomial(fp, 1)].item())
        if nxt_id == eos_id:
            break
        gen_ids.append(nxt_id)
        cur_id = nxt_id

    torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-4)
    return {
        "prompt": prompt,
        "generated": tok.decode(gen_ids).strip(),
        "gen_tokens": len(gen_ids),
        "total_ticks": tot_ticks,
        "avg_ticks_per_tok": round(tot_ticks / max(len(gen_ids), 1), 2),
        "ticks_per_sec": round(tot_ticks / dt, 1),
        "tokens_per_sec": round(len(gen_ids) / dt, 1),
    }


def main():
    t0 = time.time()
    device = "cuda:0"
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = load_or_train_tokenizer(DATA_PATH, OUT_DIR / "tokenizer_16k.json")
    arr = build_token_corpus(DATA_PATH, tok, OUT_DIR / "tokens_200m_16k.npy")
    split = int(len(arr) * 0.98)
    tr_arr, val_arr = arr[:split], arr[split:]
    print(f"   Split: train={len(tr_arr):,} tok | val={len(val_arr):,} tok", flush=True)

    model = SimConnectomeLM(n_neurons=N_NEURONS, vocab_size=tok.get_vocab_size(), use_2to4=True).to(device=device, dtype=torch.bfloat16)
    for pn in ("lam_d_logit", "lam_s_logit", "lam_a_logit", "coup_logit", "beta_raw", "sensory_gain"):
        getattr(model, pn).data = getattr(model, pn).data.float()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"3. SimConnectomeLM ready: N={N_NEURONS} neurons (2:4 SR-STE) | params={n_params/1e6:.2f}M | 1 sensory + K_max={K_MAX} ponder ticks", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TOTAL_STEPS, eta_min=2.0e-4)

    rng = np.random.default_rng(42)
    t_tr, t_win = time.time(), time.time()
    run_lm, run_ek, tok_cnt, tick_cnt = 0.0, 0.0, 0, 0
    history = []

    for step in range(1, TOTAL_STEPS + 1):
        model.train()
        starts = rng.integers(0, len(tr_arr) - SEQ_LEN - 2, size=BATCH_SIZE)
        batch = np.stack([tr_arr[p : p + SEQ_LEN + 1] for p in starts], axis=0)
        inp = torch.from_numpy(batch.astype(np.int64)).to(device)

        lm_l, ent_p, exp_k, diff_l, _, _ = model.forward_sequence(inp, k_max=K_MAX)
        # Stage 1 (steps 1..1200): Unconstrained pondering; Stage 2 (1201..2000): Difficulty-constrained!
        if step <= STAGE1_STEPS:
            loss = lm_l - 0.015 * ent_p
        else:
            prog = (step - STAGE1_STEPS) / max(STAGE2_STEPS, 1)
            loss = lm_l + (0.03 * prog) * exp_k + (0.20 * prog) * diff_l

        assert torch.isfinite(loss), f"NaN at step {step}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

        run_lm += float(lm_l.detach())
        run_ek += float(exp_k.detach())
        tok_cnt += BATCH_SIZE * SEQ_LEN
        tick_cnt += BATCH_SIZE * SEQ_LEN * K_MAX

        if step % 50 == 0:
            util, gpu_mb, pwr = query_gpu()
            if pwr > POWER_LIMIT_W:
                time.sleep(0.15)
            dt_w = max(time.time() - t_win, 1e-3)
            denom = 50
            stage_tag = "S1-Free" if step <= STAGE1_STEPS else "S2-Cons"
            print(
                f"  [{stage_tag} step {step:>4d}/{TOTAL_STEPS} | {time.time()-t_tr:>5.1f}s | {tick_cnt/dt_w:>6.0f} tick/s ({tok_cnt/dt_w:>5.0f} tok/s) | "
                f"{gpu_mb/1024:.1f}GB | {pwr:.0f}W {util}%] lm_ce={run_lm/denom:.3f} (ppl={math.exp(min(run_lm/denom,15)):.1f}) | E[k]={run_ek/denom:.2f}",
                flush=True,
            )
            run_lm = 0.0; run_ek = 0.0; tok_cnt = 0; tick_cnt = 0; t_win = time.time()

        if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
            vev = evaluate_val(model, val_arr, device)
            history.append({"step": step, **vev})
            print(f"  VAL [step {step}] ppl={vev['val_ppl']} | E[k]={vev['avg_ticks']} ticks/tok | eff_rank={vev['internal_eff_rank']}", flush=True)

    print("\n=== OPEN-LOOP CONTINUOUS CHINESE GENERATION TEST (O(1) Tick-by-Tick) ===", flush=True)
    prompts = [
        "中国的首都是",
        "人工智能的发展",
        "春天来了，公园里",
        "深度学习模型在训练过程中",
        "地球围绕太阳公转",
        "在日常生活中，保持健康的方法包括",
    ]
    gens = []
    for pr in prompts:
        g = generate_open_loop(model, tok, pr, device, max_new=80)
        gens.append(g)
        print(f"  [E[k]={g['avg_ticks_per_tok']} ticks | {g['ticks_per_sec']} tick/s | {g['tokens_per_sec']} tok/s]\n    提示: {pr}\n    续写: {g['generated']}", flush=True)

    torch.save({
        "state_dict_fp16": {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()},
        "val_history": history, "generations": gens,
    }, OUT_DIR / "sim_connectome_4096_minimind_fp16.pt")
    (OUT_DIR / "sim_connectome_minimind_report.json").write_text(json.dumps({
        "n_neurons": N_NEURONS, "params_m": round(n_params / 1e6, 2),
        "val_history": history, "generations": gens, "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"\nPRETRAIN DONE in {time.time()-t0:.1f}s -> {OUT_DIR}/sim_connectome_minimind_report.json", flush=True)


if __name__ == "__main__":
    main()
