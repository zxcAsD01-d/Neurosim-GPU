from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload

import argparse
import json
import math
import pathlib
import random
import subprocess
import time
import warnings

import numpy as np
import torch
from torch import nn

from . import train_hippocampal_neurogenesis as base

ROOT = WORK_DIR
RUN_DIR = ROOT / 'hippocampal_incremental_continuation_v2_20261130'
SOURCE_CKPT = checkpoint_source(ROOT / 'hippocampal_incremental_continuation_20261130' / 'latest.pt')


from ..telemetry import gpu_status


def load_model(device: str):
    ckpt = load_payload(SOURCE_CKPT, map_location='cpu', weights_only=True)
    neo = base.SpatialNeurogenesisLM(
        base.VOCAB_SIZE,
        base.D_BUS,
        ckpt['n_neo_bands'],
        base.BAND_WIDTH,
    ).to(device=device, dtype=torch.bfloat16)
    for band in neo.bands:
        for name in ('lam_d_logit', 'lam_s_logit', 'lam_a_logit', 'w_gd', 'w_ds', 'coup_logit', 'beta_raw'):
            getattr(band, name).data = getattr(band, name).data.float()
    model = base.CorticoHippocampalLM(neo)
    for idx in range(ckpt['n_hipp_units']):
        model.spawn_hippocampal_unit(device, seed=50001 + idx)
    target_sd = model.state_dict()
    sd = {k: v.to(device=device, dtype=target_sd[k].dtype) for k, v in ckpt['state_dict_fp16'].items()}
    model.load_state_dict(sd, strict=True)
    return model


def make_optimizer(model, lr_hipp: float, lr_neo: float):
    groups = {('h', True): [], ('h', False): [], ('n', True): [], ('n', False): []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_hipp = name.startswith('hippocampus.') or name.startswith('neocortex.norm_out.')
        groups[('h' if is_hipp else 'n', param.ndim >= 2)].append(param)
    scale = lr_neo / lr_hipp
    kwargs = dict(
        params=[
            {'params': groups[('h', True)], 'lr': lr_hipp, 'weight_decay': 0.03, 'lr_scale': 1.0},
            {'params': groups[('h', False)], 'lr': lr_hipp, 'weight_decay': 0.0, 'lr_scale': 1.0},
            {'params': groups[('n', True)], 'lr': lr_neo, 'weight_decay': 0.02, 'lr_scale': scale},
            {'params': groups[('n', False)], 'lr': lr_neo, 'weight_decay': 0.0, 'lr_scale': scale},
        ],
        betas=(0.9, 0.95),
    )
    try:
        return torch.optim.AdamW(**kwargs, fused=True)
    except (TypeError, RuntimeError) as exc:
        warnings.warn(f"Fused AdamW unavailable: {exc}", RuntimeWarning)
        return torch.optim.AdamW(**kwargs)


def sample_batch(tok, qq_tr, pt_tr, sft_arr, rng, batch_size, seq_len, sample_offset=0):
    pattern = ('qq', 'episodic', 'episodic', 'qq', 'pt', 'episodic', 'qq', 'episodic', 'episodic', 'qq', 'pt', 'sft')
    seqs, weights = [], []
    for idx in range(batch_size):
        kind = pattern[(sample_offset + idx) % len(pattern)]
        if kind == 'episodic':
            seq, weight = base.build_episodic_sample(tok, qq_tr, rng, seq_len)
        else:
            arr = qq_tr if kind == 'qq' else pt_tr if kind == 'pt' else sft_arr
            start = int(rng.integers(0, len(arr) - seq_len - 2))
            seq = arr[start:start + seq_len + 1].astype(np.int64)
            weight = np.ones(seq_len, dtype=np.float32)
        seqs.append(seq)
        weights.append(weight)
    return (
        torch.from_numpy(np.stack(seqs, axis=0)).to('cuda:0'),
        torch.from_numpy(np.stack(weights, axis=0)).to('cuda:0'),
    )


def save_checkpoint(model, step, metrics, path):
    payload = {
        'step': step,
        'source_checkpoint': str(SOURCE_CKPT),
        'n_neo_bands': len(model.neocortex.bands),
        'n_hipp_units': len(model.hippocampus),
        'total_neurons': model.total_neurons,
        'metrics': metrics,
        'state_dict_fp16': {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()},
    }
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def write_report(history, base_metrics, step, elapsed):
    report = {
        'source_checkpoint': str(SOURCE_CKPT),
        'run_dir': str(RUN_DIR),
        'base_metrics': base_metrics,
        'last_step': step,
        'elapsed_sec': round(elapsed, 1),
        'history': history,
    }
    (RUN_DIR / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=3600)
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--grad-accum', type=int, default=2)
    parser.add_argument('--seq-len', type=int, default=1024)
    parser.add_argument('--eval-every', type=int, default=300)
    parser.add_argument('--save-every', type=int, default=300)
    parser.add_argument('--niah-trials', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        args.steps = 2
        args.batch_size = 2
        args.grad_accum = 6
        args.eval_every = 1
        args.save_every = 1
        args.niah_trials = 1
        args.seq_len = 256

    if min(args.steps, args.batch_size, args.grad_accum, args.seq_len, args.eval_every, args.save_every, args.niah_trials) < 1:
        parser.error('All numeric training arguments must be positive')

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / 'config.json').write_text(json.dumps(vars(args), indent=2) + '\n')
    random.seed(20261130)
    np.random.seed(20261130)
    torch.manual_seed(20261130)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    device = 'cuda:0'
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')

    tok = base.Tokenizer.from_file(str(base.TOK_PATH))
    pt_arr = np.load(base.ARR_PATH)
    split = int(len(pt_arr) * 0.98)
    pt_tr, pt_val = pt_arr[:split], pt_arr[split:]
    sft_arr = np.load(base.SFT_TOK_CACHE)
    qq_tr, qq_val = base.prepare_puretext_qq(tok)

    model = load_model(device)
    base_metrics = {
        'pt_ppl': base.eval_model_ppl(model, pt_val, device, seq_len=min(256, args.seq_len), n_batches=8),
        'qq_ppl': base.eval_model_ppl(model, qq_val, device, seq_len=min(512, args.seq_len), n_batches=8),
    }
    used, total, util, power = gpu_status()
    print(f'LOADED source={SOURCE_CKPT.name} N={model.total_neurons} hipp={model.hipp_neurons} '
          f'PT_PPL={base_metrics["pt_ppl"]} QQ_PPL={base_metrics["qq_ppl"]} '
          f'GPU={used:.0f}/{total:.0f}MiB util={util:.0f}% power={power:.0f}W', flush=True)

    lr_hipp, lr_neo = 4.0e-4, 6.0e-5
    opt = make_optimizer(model, lr_hipp=lr_hipp, lr_neo=lr_neo)
    rng = np.random.default_rng(20261130)
    print('MIXTURE per 12 samples: QQ=4, episodic=5, pretrain=2, SFT=1', flush=True)
    history = []
    best_score = -float('inf')
    t0 = time.time()

    for step in range(1, args.steps + 1):
        model.train()
        if step <= 150:
            mult = step / 150.0
        else:
            mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - 150) / max(args.steps - 150, 1)))
        for group in opt.param_groups:
            group['lr'] = group['lr_scale'] * lr_hipp * mult
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for micro_idx in range(args.grad_accum):
            inp, weights = sample_batch(tok, qq_tr, pt_tr, sft_arr, rng, args.batch_size, args.seq_len, sample_offset=micro_idx * args.batch_size)
            loss = model.forward_weighted_loss(inp, weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite loss at step {step}')
            (loss / args.grad_accum).backward()
            loss_sum += float(loss.detach())
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            used, total, util, power = gpu_status()
            if used > total * 0.90:
                raise RuntimeError(f'GPU memory exceeded 90%: {used:.0f}/{total:.0f} MiB')
            qq_ppl = base.eval_model_ppl(model, qq_val, device, seq_len=min(512, args.seq_len), n_batches=8)
            pt_ppl = base.eval_model_ppl(model, pt_val, device, seq_len=min(256, args.seq_len), n_batches=8)
            niah = base.eval_niah_o1(
                model, tok, qq_val, device,
                lengths=(256, 512, min(1024, args.seq_len * 2)),
                n_trials=args.niah_trials,
            )
            eval_lengths = (256, 512, min(1024, args.seq_len * 2))
            avg_recall = round(float(np.mean([niah[str(length)]['acc_pct'] for length in eval_lengths])), 1)
            score = avg_recall - 0.5 * max(0.0, pt_ppl - base_metrics['pt_ppl']) - 0.2 * max(0.0, qq_ppl - base_metrics['qq_ppl'])
            item = {
                'step': step,
                'loss': round(loss_sum / args.grad_accum, 5),
                'pt_ppl': pt_ppl,
                'qq_ppl': qq_ppl,
                'avg_recall': avg_recall,
                'niah': niah,
                'gpu_used_mib': round(used, 1),
                'gpu_total_mib': round(total, 1),
                'gpu_util_pct': round(util, 1),
                'power_w': round(power, 1),
                'tok_per_sec_est': round(step * args.batch_size * args.grad_accum * args.seq_len / max(time.time() - t0, 1e-3), 1),
                'score': round(score, 3),
            }
            history.append(item)
            print(f'[step {step}/{args.steps}] loss={item["loss"]:.4f} '
                  f'PT_PPL={pt_ppl} QQ_PPL={qq_ppl} '
                  f'NIAH={niah["256"]["acc_pct"]}/{niah["512"]["acc_pct"]}/{niah[str(min(1024, args.seq_len * 2))]["acc_pct"]}% '
                  f'GPU={used:.0f}/{total:.0f}MiB {util:.0f}%', flush=True)
            with (RUN_DIR / 'metrics.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
            write_report(history, base_metrics, step, time.time() - t0)
            if score > best_score:
                best_score = score
                save_checkpoint(model, step, item, RUN_DIR / 'best.pt')
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(model, step, history[-1] if history else {}, RUN_DIR / 'latest.pt')

    print(f'DONE steps={args.steps} elapsed={time.time() - t0:.1f}s output={RUN_DIR}', flush=True)


if __name__ == '__main__':
    main()
