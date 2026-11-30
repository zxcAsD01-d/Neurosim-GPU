"""Portable historical recipe. See docs/TRAINING.md for data and numerical limitations."""
from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload

import json, math, pathlib, random, sys, time
import numpy as np
import torch
from torch import nn
from tokenizers import Tokenizer

from .train_spatial_neurogenesis_lm import SpatialNeurogenesisLM, evaluate_val, generate_continuous, make_optimizer, query_gpu, OUT_DIR, TOK_PATH, ARR_PATH, VOCAB_SIZE, D_BUS, BAND_WIDTH, SEQ_LEN, BATCH_SIZE, POWER_LIMIT_W

EPOCH_STEPS = 5200      # 5200 * 32 * 256 = 42.6M tokens ≈ 1 full Epoch of train_arr (42.87M tok)
TOTAL_STEPS = EPOCH_STEPS * 2  # Epoch 2 + Epoch 3 = 10,400 steps (~85.2M tokens)
CHECK_EVERY = 650       # 8 checks per epoch (every ~5.3M tokens)
MAX_BANDS_E23 = 10      # Up to 5,120 pure NMDA dendritic neurons (~60M params)
PLATEAU_THRESH = 0.035  # Trigger +512 neurogenesis ONLY when rel_drop < 3.5%!


def main():
    t0 = time.time()
    device = "cuda:0"
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = Tokenizer.from_file(str(TOK_PATH))
    arr = np.load(ARR_PATH)
    split = int(len(arr) * 0.98)
    tr_arr, val_arr = arr[:split], arr[split:]

    ckpt = load_payload(OUT_DIR / "spatial_neurogenesis_cont_fp16.pt", map_location="cpu", weights_only=True)
    model = SpatialNeurogenesisLM(VOCAB_SIZE, D_BUS, ckpt["n_bands"], BAND_WIDTH).to(device=device, dtype=torch.bfloat16)
    for b in model.bands:
        for pn in ("lam_d_logit", "lam_s_logit", "lam_a_logit", "w_gd", "w_ds", "coup_logit", "beta_raw"):
            getattr(b, pn).data = getattr(b, pn).data.float()
    sd = {k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in ckpt["state_dict_fp16"].items()}
    model.load_state_dict(sd, strict=True)

    init_ev = evaluate_val(model, val_arr, device)
    print(f"=== EPOCH 2 & 3 START | N={model.total_neurons} ({len(model.bands)} bands) | Start VAL PPL={init_ev['val_ppl']} ===", flush=True)

    base_lr = 7.5e-4
    opt = make_optimizer(model, base_lr)
    rng = np.random.default_rng(2026)

    prev_val_ppl = init_ev["val_ppl"]
    band_grad_loads = [0.0 for _ in model.bands]
    spawn_events = list(ckpt.get("spawn_events", []))
    history = [{"epoch_step": 0, "epoch": 1.0, "n_neurons": model.total_neurons, **init_ev}]
    t_tr, t_win, run_l, tok_cnt = time.time(), time.time(), 0.0, 0
    best_ppl = init_ev["val_ppl"]

    for step in range(1, TOTAL_STEPS + 1):
        model.train()
        cur_lr = base_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * step / TOTAL_STEPS)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        starts = rng.integers(0, len(tr_arr) - SEQ_LEN - 2, size=BATCH_SIZE)
        batch = np.stack([tr_arr[p : p + SEQ_LEN + 1] for p in starts], axis=0)
        inp = torch.from_numpy(batch.astype(np.int64)).to(device)

        loss = model.forward_loss(inp)
        assert torch.isfinite(loss), f"NaN at step {step}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for bi, b in enumerate(model.bands):
            if b.in_3proj.weight.grad is not None:
                band_grad_loads[bi] += float(b.in_3proj.weight.grad.detach().float().norm().item())
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        run_l += float(loss.detach())
        tok_cnt += BATCH_SIZE * SEQ_LEN

        if step % CHECK_EVERY == 0:
            util, gpu_mb, pwr = query_gpu()
            if pwr > POWER_LIMIT_W:
                time.sleep(0.1)
            dt_w = max(time.time() - t_win, 1e-3)
            vev = evaluate_val(model, val_arr, device)
            rel_drop = (prev_val_ppl - vev["val_ppl"]) / max(prev_val_ppl, 1e-6)
            _ = [b.migrate_3d(lr_pos=0.20) for b in model.bands]
            z_prof = [round(float(b.pos_3d[:, 2].mean()), 1) for b in model.bands]
            ep_num = round(1.0 + step / EPOCH_STEPS, 2)
            print(
                f"  [Ep {ep_num:>4.2f} | step {step:>5d}/{TOTAL_STEPS} | N={model.total_neurons:>4d} | {time.time()-t_tr:>5.1f}s | "
                f"{tok_cnt/dt_w:>6.0f} tok/s | {gpu_mb/1024:.1f}GB | {pwr:.0f}W] "
                f"train_ppl={math.exp(min(run_l/CHECK_EVERY,15)):.1f} | VAL ppl={vev['val_ppl']} (rel_drop={rel_drop*100:.1f}%) | z={z_prof}",
                flush=True,
            )
            history.append({"epoch_step": step, "epoch": ep_num, "n_neurons": model.total_neurons, **vev, "rel_drop_pct": round(rel_drop * 100, 2), "z_bands": z_prof})

            if vev["val_ppl"] < best_ppl:
                best_ppl = vev["val_ppl"]
                torch.save({
                    "n_bands": len(model.bands), "total_neurons": model.total_neurons, "epoch": ep_num,
                    "val_ppl": vev["val_ppl"],
                    "state_dict_fp16": {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()},
                    "spawn_events": spawn_events,
                }, OUT_DIR / "spatial_neurogenesis_ep3_best_fp16.pt")

            if step < TOTAL_STEPS - 650 and len(model.bands) < MAX_BANDS_E23 and rel_drop < PLATEAU_THRESH:
                hot_idx = int(np.argmax(band_grad_loads))
                ppl_before = vev["val_ppl"]
                ins_pos, z_new = model.spawn_band_at_hotspot(hot_idx, device, seed=2000 + step)
                vev_after = evaluate_val(model, val_arr, device)
                ppl_after = vev_after["val_ppl"]
                delta = round(ppl_after - ppl_before, 4)
                n_params_now = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
                print(
                    f"  >>> [NEUROGENESIS @ Ep {ep_num:.2f}] rel_drop={rel_drop*100:.1f}% < {PLATEAU_THRESH*100:.1f}%! "
                    f"+{BAND_WIDTH} neurons @ band #{ins_pos} (z={z_new}) -> N={model.total_neurons} ({n_params_now}M params) | "
                    f"ZERO-SHOCK: PPL {ppl_before} -> {ppl_after} (Δ={delta:+.4f})",
                    flush=True,
                )
                spawn_events.append({
                    "epoch": ep_num, "step": step, "trigger_rel_drop_pct": round(rel_drop * 100, 2),
                    "hot_band": hot_idx, "inserted_band": ins_pos, "z_new": z_new,
                    "new_total_neurons": model.total_neurons, "new_params_m": n_params_now,
                    "ppl_before": ppl_before, "ppl_after": ppl_after, "zero_shock_delta": delta,
                })
                opt = make_optimizer(model, cur_lr)
                band_grad_loads = [0.0 for _ in model.bands]
            else:
                band_grad_loads = [0.0 for _ in model.bands]

            prev_val_ppl = vev["val_ppl"]
            run_l = 0.0; tok_cnt = 0; t_win = time.time()

    print("\n=== EPOCH 3 OPEN-LOOP CONTINUOUS CHINESE GENERATION TEST (O(1) Streaming) ===", flush=True)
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
        g = generate_continuous(model, tok, pr, device, max_new=100)
        gens.append(g)
        print(f"  [{g['tokens_per_sec']} tok/s] 提示: {pr}\n    续写: {g['generated']}", flush=True)

    final_z = [round(float(b.pos_3d[:, 2].mean()), 2) for b in model.bands]
    (OUT_DIR / "spatial_neurogenesis_ep3_report.json").write_text(json.dumps({
        "final_neurons": model.total_neurons,
        "final_params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "best_val_ppl": best_ppl, "spawn_events": spawn_events, "final_z": final_z,
        "val_history": history, "generations": gens, "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"\nEPOCH 2 & 3 DONE in {time.time()-t0:.1f}s (best VAL PPL={best_ppl}, N={model.total_neurons}) -> {OUT_DIR}/spatial_neurogenesis_ep3_report.json", flush=True)


if __name__ == "__main__":
    main()
