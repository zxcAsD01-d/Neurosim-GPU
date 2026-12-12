"""Replay the two fixed-sign rules using an identical, recorded scaling schedule.

This is a post hoc diagnostic. The original four comparisons stay unchanged.
The simulator uses legacy v0.3.0 neural, chemical and eligibility transitions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FAMILIES = ('dense', 'sparse')
RATES = (0.2, 0.4008063195081741)
STAGES = (512, 5120, 9728, 12800, 15872)


def inputs(seed):
    """Independent reconstruction of the archived covariance learning drives."""
    drive = np.zeros((STAGES[-1], 32))
    dendrite = np.zeros_like(drive)
    outcome = np.zeros(len(drive))
    noise = np.random.default_rng(seed + 40000).normal(size=(len(drive), 16))
    for t in range(len(drive)):
        noise[t] = 0.95 * (noise[t - 1] if t else 0.0) + np.sqrt(1 - 0.95**2) * noise[t]
    drive[:, np.r_[0:8, 24:32]] = np.maximum(0, 0.12 * (1 + 0.5 * noise))
    for episode in range(96):
        t = STAGES[0] + 128 * episode
        first = 4 * (episode % 2)
        drive[t + 16:t + 32, first:first + 4] += 0.4
        if episode < 72:
            drive[t + 20:t + 36, 8:24] = 0.18
            dendrite[t + 20:t + 36, 8:24] = 0.3
            outcome[t + 64] = (-1.0 if episode % 2 else 1.0) * (1.0 if episode < 36 else -1.0)
    return drive, dendrite, outcome


def trajectory(src, dst, initial, drive, dendrite, outcomes, rate, soft, schedule, record):
    """Record a closed-loop donor schedule or impose one without updating it."""
    w = initial.copy()
    signs = np.sign(w)
    s, d, a, pre, post, q = (np.zeros(32), np.zeros(32), np.zeros(32),
                             np.zeros(32), np.zeros(32), np.zeros(32))
    e = np.zeros(len(w))
    rd, ra, re = np.exp(-1 / 4.), np.exp(-1 / 25.), np.exp(-1 / 32.)
    rt, rq = np.exp(-1 / 64.), np.exp(-1 / 256.)
    c = 0.5
    snapshots = np.empty((5, len(w)))
    stage = 0
    for t in range(len(drive)):
        current = np.zeros(32)
        for k in range(len(w)):
            current[dst[k]] += w[k] * s[src[k]]
        d = rd*d + (1-rd)*np.tanh(current + dendrite[t])
        sn = np.clip(0.7*s + 0.24*np.tanh(0.5*current + 0.5*d - 0.3*a + drive[t]), 0., 1.)
        a = ra*a + (1-ra)*sn
        factor = np.clip(d, 0., 1.)
        q = rq*q + (1-rq)*sn
        reward = outcomes[t]
        release = 0.1*(1 - max(0., -reward)) + 0.8*max(0., reward)
        c = max(0., c + release - 0.2*c)
        gate = c/(0.5+c) - 0.5
        if record and t >= STAGES[0]:
            for j in range(8, 24):
                schedule[t, j-8] = np.exp(min(0.002, max(-0.002, 0.02*(0.04-q[j]))))
        for k in range(len(w)):
            i, j = src[k], dst[k]
            product = (s[i]-pre[i])*(factor[j]-post[j])
            e[k] = min(1., max(-1., re*e[k] + (1-re)*product))
            if t < STAGES[0]:
                continue
            magnitude = abs(w[k])
            inc = rate * (gate if j < 16 else -gate) * e[k]
            if soft:
                fraction = magnitude / 0.2
                inc *= 1 - fraction if inc >= 0 else fraction
            w[k] = signs[k] * min(0.2, max(0., magnitude+inc))
            if w[k] > 0:
                w[k] = min(0.2, w[k]*schedule[t, j-8])
        pre = rt*pre + (1-rt)*s
        post = rt*post + (1-rt)*factor
        s = sn
        if t+1 == STAGES[stage]:
            snapshots[stage] = w
            stage += 1
    return snapshots


def generate(evidence, dest):
    from numba import njit
    run = njit(trajectory)
    dest.mkdir(parents=True, exist_ok=False)
    design = json.loads((evidence/'protocol.json').read_text())
    for spec in design['topologies']:
        name = f"{spec['family']}-{spec['graph']:02}"
        with np.load(evidence/f'{name}.npz') as dataset:
            src, dst = dataset['src'], dataset['dst']
            archived = dataset['weights']
            shared = np.empty((4, 2, 2, 5, len(src)))
            schedule_hashes = []
            for i, seed in enumerate(spec['input_seeds']):
                args = (src, dst, dataset['initial'][i], *inputs(seed))
                for r, rate in enumerate(RATES):
                    for donor in (0, 1):
                        schedule = np.ones((STAGES[-1], 16))
                        own = run(*args, rate, donor == 1, schedule, True)
                        archived_cell = archived[i, r*6 + donor*3 + 2]
                        np.testing.assert_allclose(own, archived_cell, atol=5e-12, rtol=0.)
                        replay = run(*args, rate, donor == 1, schedule, False)
                        np.testing.assert_array_equal(own, replay)
                        digest = hashlib.sha256(schedule.tobytes()).hexdigest()
                        shared[i, r, donor] = run(*args, rate, donor == 0, schedule, False)
                        if hashlib.sha256(schedule.tobytes()).hexdigest() != digest:
                            raise ValueError('Scaling schedule was modified during replay')
                        schedule_hashes.append(digest)
        np.savez_compressed(dest/f'{name}.npz', cross_weights=shared, schedule_hashes=schedule_hashes)
        print(name, '16 donors, 16 self-replays, 16 cross-replays', flush=True)


def summarize(evidence, dest):
    results = {}
    for family in FAMILIES:
        rows = []
        for graph in range(16):
            filename = f'{family}-{graph:02}.npz'
            with np.load(evidence/filename) as d, np.load(dest/filename) as x:
                w, cross = d['weights'], x['cross_weights']
                if cross.shape != (4, 2, 2, 5, w.shape[-1]) or not np.isfinite(cross).all():
                    raise ValueError(f'Invalid cross-replay data: {filename}')
                if (np.abs(cross) > 0.2).any() or (cross * d['initial'][:, None, None, None, :] < 0).any():
                    raise ValueError(f'Invalid efficacy or sign: {filename}')
                np.testing.assert_array_equal(cross[:, :, :, 0], np.broadcast_to(
                    d['initial'][:, None, None, :], cross[:, :, :, 0].shape))
                mask = (d['src'] >= 24) & (d['src'] < 28)
                initial = np.abs(d['initial'][:, None, None, :])
                closed = w.reshape(4, 2, 2, 3, 5, -1)[:, :, :, 2, 4]
                own = np.abs(np.abs(closed)-initial)[..., mask].mean(axis=(0, 3))
                imposed = np.abs(np.abs(cross[:, :, :, 4])-initial)[..., mask].mean(axis=(0, 3))
                rows.append(np.stack([own[:, 1]-own[:, 0], imposed[:, 0]-own[:, 0],
                                      own[:, 1]-imposed[:, 1]], axis=1))
        effects = np.asarray(rows)
        results[family] = dict(means=effects.mean(axis=0).tolist(),
            negatives=(effects < 0).sum(axis=0).tolist(), by_graph=effects.tolist())
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regenerate', type=Path, help='Empty new directory for all replays')
    parser.add_argument('--evidence', type=Path, default=ROOT/'evidence')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = args.regenerate or ROOT/'yoked'
    if args.regenerate:
        generate(args.evidence, data)
    results = summarize(args.evidence, data)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for family, values in results.items():
        print(family, values['means'], values['negatives'])

