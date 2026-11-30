"""Portable historical recipe. See docs/TRAINING.md for data and numerical limitations."""
from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload

import json, math, pathlib, random, subprocess, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from ..kernels import TritonNMDADendriticScan
from ..model import SpatialCorticalBand, SpatialNeurogenesisLM

OUT_DIR = WORK_DIR
TOK_PATH = TOKENIZER_PATH
ARR_PATH = OUT_DIR / "tokens_200m_16k.npy"

VOCAB_SIZE = 16384
D_BUS = 1024           # Shared cortical plate bus width (connects z=0 input plate to z=50 output plate)
INIT_BANDS = 4         # Starts with 4 depth bands x 512 = 2,048 neurons
BAND_WIDTH = 512       # Neurons per depth band (also spawn batch size ΔN = 512)
MAX_BANDS = 8          # Cap at 8 bands = 4,096 neurons
SEQ_LEN = 256
BATCH_SIZE = 32        # 8,192 tokens/step!
TOTAL_STEPS = 1200     # ~9.83M tokens in ~3-4 minutes!
CHECK_EVERY = 200
PLATEAU_THRESH = 0.06  # Relative Val PPL drop < 6% over 200 steps OR band overload triggers neurogenesis!
POWER_LIMIT_W = 540.0


from ..telemetry import query_gpu


@torch.inference_mode()
def evaluate_val(model: SpatialNeurogenesisLM, val_arr: np.ndarray, device: str, n_batches: int = 16) -> dict:
    model.eval()
    rng = np.random.default_rng(2026)
    tot_ce = 0.0
    for _ in range(n_batches):
        starts = rng.integers(0, len(val_arr) - SEQ_LEN - 2, size=BATCH_SIZE)
        batch = np.stack([val_arr[p : p + SEQ_LEN + 1] for p in starts], axis=0)
        inp = torch.from_numpy(batch.astype(np.int64)).to(device)
        tot_ce += float(model.forward_loss(inp).item())
    avg_ce = tot_ce / n_batches
    return {"val_ce": round(avg_ce, 4), "val_ppl": round(math.exp(min(avg_ce, 20.0)), 2)}


@torch.inference_mode()
def generate_continuous(model: SpatialNeurogenesisLM, tok: Tokenizer, prompt: str, device: str, max_new: int = 80) -> dict:
    model.eval()
    bos_id, eos_id = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    p_ids = [bos_id] + tok.encode(prompt).ids
    states = [
        (torch.zeros((1, b.n_neurons), device=device), torch.zeros((1, b.n_neurons), device=device), torch.zeros((1, b.n_neurons), device=device))
        for b in model.bands
    ]
    for tid in p_ids[:-1]:
        x = model.in_embed(torch.tensor([tid], device=device))
        for bi, band in enumerate(model.bands):
            x, states[bi] = band.step_o1(x, states[bi])

    cur_id = p_ids[-1]
    gen_ids = []
    torch.manual_seed(42)
    t0 = time.perf_counter()
    for _ in range(max_new):
        x = model.in_embed(torch.tensor([cur_id], device=device))
        for bi, band in enumerate(model.bands):
            x, states[bi] = band.step_o1(x, states[bi])
        logits = F.linear(model.norm_out(x), model.in_embed.weight)[0].float()
        for pid in set(gen_ids[-20:]):
            logits[pid] = logits[pid] / 1.15 if logits[pid] > 0 else logits[pid] * 1.15
        logits = logits / 0.75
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
        "tokens_per_sec": round(len(gen_ids) / dt, 1),
    }


def make_optimizer(model: SpatialNeurogenesisLM, lr: float):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)


def main():
    t0 = time.time()
    device = "cuda:0"
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = Tokenizer.from_file(str(TOK_PATH))
    arr = np.load(ARR_PATH)
    split = int(len(arr) * 0.98)
    tr_arr, val_arr = arr[:split], arr[split:]

    model = SpatialNeurogenesisLM(VOCAB_SIZE, D_BUS, INIT_BANDS, BAND_WIDTH).to(device=device, dtype=torch.bfloat16)
    for b in model.bands:
        for pn in ("lam_d_logit", "lam_s_logit", "lam_a_logit", "w_gd", "w_ds", "coup_logit", "beta_raw"):
            getattr(b, pn).data = getattr(b, pn).data.float()

    base_lr = 1.5e-3
    opt = make_optimizer(model, base_lr)
    rng = np.random.default_rng(42)

    print(
        f"1. SpatialNeurogenesisLM init: {model.total_neurons:,} neurons ({len(model.bands)} 3D bands) | "
        f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M | trigger=rel_drop<{PLATEAU_THRESH*100:.0f}%",
        flush=True,
    )

    t_tr, t_win, run_l, tok_cnt = time.time(), time.time(), 0.0, 0
    prev_val_ppl = 1e9
    band_grad_loads = [0.0 for _ in model.bands]
    spawn_events = []
    history = []

    for step in range(1, TOTAL_STEPS + 1):
        model.train()
        # Cosine LR schedule
        cur_lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / TOTAL_STEPS)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        starts = rng.integers(0, len(tr_arr) - SEQ_LEN - 2, size=BATCH_SIZE)
        batch = np.stack([tr_arr[p : p + SEQ_LEN + 1] for p in starts], axis=0)
        inp = torch.from_numpy(batch.astype(np.int64)).to(device)

        loss = model.forward_loss(inp)
        assert torch.isfinite(loss), f"NaN at step {step}"
        opt.zero_grad(set_to_none=True)
        loss.backward()

        # Accumulate per-band gradient load for 3D hotspot detection
        for bi, b in enumerate(model.bands):
            if b.in_3proj.weight.grad is not None:
                band_grad_loads[bi] += float(b.in_3proj.weight.grad.detach().float().norm().item())

        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        run_l += float(loss.detach())
        tok_cnt += BATCH_SIZE * SEQ_LEN

        if step % 100 == 0:
            util, gpu_mb, pwr = query_gpu()
            if pwr > POWER_LIMIT_W:
                time.sleep(0.1)
            dt_w = max(time.time() - t_win, 1e-3)
            print(
                f"  [step {step:>4d}/{TOTAL_STEPS} | N={model.total_neurons:>4d} | {time.time()-t_tr:>5.1f}s | "
                f"{tok_cnt/dt_w:>6.0f} tok/s | {gpu_mb/1024:.1f}GB | {pwr:.0f}W {util}%] train_ce={run_l/100:.3f} (ppl={math.exp(min(run_l/100,15)):.1f})",
                flush=True,
            )
            run_l = 0.0; tok_cnt = 0; t_win = time.time()

        # Periodic 3D spatial migration + threshold check for Neurogenesis!
        if step % CHECK_EVERY == 0:
            vev = evaluate_val(model, val_arr, device)
            rel_drop = (prev_val_ppl - vev["val_ppl"]) / max(prev_val_ppl, 1e-6) if prev_val_ppl < 1e8 else 1.0
            mean_dz = float(np.mean([b.migrate_3d(lr_pos=0.25) for b in model.bands]))
            z_profile = [round(float(b.pos_3d[:, 2].mean()), 1) for b in model.bands]
            print(
                f"  VAL [step {step} | N={model.total_neurons}] ppl={vev['val_ppl']} (rel_drop={rel_drop*100:.1f}%) | "
                f"3D_migrate |Δz|={mean_dz:.2f} | z_bands={z_profile}",
                flush=True,
            )
            history.append({"step": step, "n_neurons": model.total_neurons, **vev, "rel_drop_pct": round(rel_drop * 100, 2), "z_bands": z_profile})

            # THRESHOLD-TRIGGERED NEUROGENESIS (ONLY spawn when rel_drop < threshold & step < TOTAL_STEPS!)
            if step < TOTAL_STEPS and len(model.bands) < MAX_BANDS and rel_drop < PLATEAU_THRESH:
                hot_idx = int(np.argmax(band_grad_loads))
                ppl_before = vev["val_ppl"]
                ins_pos, z_new = model.spawn_band_at_hotspot(hot_idx, device, seed=500 + step)
                # Verify ZERO-SHOCK immediately after spawning!
                vev_after = evaluate_val(model, val_arr, device)
                ppl_after = vev_after["val_ppl"]
                shock_delta = round(ppl_after - ppl_before, 4)
                n_params_now = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
                print(
                    f"  >>> [NEUROGENESIS TRIGGERED @ step {step}] rel_drop={rel_drop*100:.1f}% < {PLATEAU_THRESH*100:.0f}%! "
                    f"Spawned +{BAND_WIDTH} neurons at band #{ins_pos} (z={z_new}) -> N={model.total_neurons} ({n_params_now}M params) | "
                    f"ZERO-SHOCK CHECK: PPL {ppl_before} -> {ppl_after} (Δ={shock_delta:+.4f}!)",
                    flush=True,
                )
                spawn_events.append({
                    "step": step, "trigger_rel_drop_pct": round(rel_drop * 100, 2),
                    "hot_band": hot_idx, "inserted_band": ins_pos, "z_new": z_new,
                    "new_total_neurons": model.total_neurons, "new_params_m": n_params_now,
                    "ppl_before_spawn": ppl_before, "ppl_after_spawn": ppl_after, "zero_shock_delta": shock_delta,
                })
                # Rebuild optimizer cleanly to include the newly spawned neurons!
                opt = make_optimizer(model, cur_lr)
                band_grad_loads = [0.0 for _ in model.bands]
            else:
                band_grad_loads = [0.0 for _ in model.bands]
            prev_val_ppl = vev["val_ppl"]

    # Measure total 3D displacement of all bands
    final_z = [round(float(b.pos_3d[:, 2].mean()), 2) for b in model.bands]
    total_drift = [round(float((b.pos_3d[:, 2] - b.pos_3d_init[:, 2]).abs().mean()), 2) for b in model.bands]
    print(f"\n=== 3D SPATIAL FINAL STATE: N={model.total_neurons} ({len(model.bands)} bands) | z={final_z} | mean|Δz|={total_drift} ===", flush=True)

    print("\n=== OPEN-LOOP CONTINUOUS CHINESE GENERATION TEST (O(1) Streaming) ===", flush=True)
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
        g = generate_continuous(model, tok, pr, device, max_new=80)
        gens.append(g)
        print(f"  [{g['tokens_per_sec']} tok/s] 提示: {pr}\n    续写: {g['generated']}", flush=True)

    torch.save({
        "n_bands": len(model.bands), "total_neurons": model.total_neurons,
        "state_dict_fp16": {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()},
        "spawn_events": spawn_events, "val_history": history, "generations": gens,
    }, OUT_DIR / "spatial_neurogenesis_lm_fp16.pt")
    (OUT_DIR / "spatial_neurogenesis_report.json").write_text(json.dumps({
        "init_neurons": INIT_BANDS * BAND_WIDTH, "final_neurons": model.total_neurons,
        "final_params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "spawn_events": spawn_events, "final_z": final_z, "mean_abs_dz": total_drift,
        "val_history": history, "generations": gens, "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {OUT_DIR}/spatial_neurogenesis_report.json", flush=True)


if __name__ == "__main__":
    main()
