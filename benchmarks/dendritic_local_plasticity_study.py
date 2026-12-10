"""Frozen causal local-plasticity ablation; no target trajectories or BPTT."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from neurosim_gpu import (DendriticDopamineMatrixRuntime, DendriticDynamics,
    DendriticPlasticityConfig, DopamineReceptors, Dynamics, RegionalDopamineField, SparseTopology)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "benchmarks/dendritic_local_plasticity_study.py",
    "src/neurosim_gpu/dendritic_plasticity.py", "src/neurosim_gpu/compartmental.py",
    "src/neurosim_gpu/neurochem.py", "src/neurosim_gpu/chemistry.py",
    "src/neurosim_gpu/dopamine.py", "src/neurosim_gpu/dynamics.py",
    "src/neurosim_gpu/topology.py", "src/neurosim_gpu/runtime.py",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def array_hash(value):
    value = np.asarray(value)
    return digest(str((str(value.dtype), tuple(value.shape))).encode() + value.tobytes())


def fixture(seed, background, protocol):
    study = protocol["study"]
    n, steps = study["neurons"], study["steps"]
    rng = np.random.default_rng(seed)
    # Cue and control sources have matched outdegrees to all 16 recipients.
    src = np.repeat(np.r_[np.arange(8), np.arange(24, 32)], 16)
    dst = np.tile(np.arange(8, 24), 16)
    src = np.r_[src, np.arange(8, 24)]
    dst = np.r_[dst, 8 + (np.arange(16) + 1) % 16]
    weight = rng.uniform(.02, .06, len(src)) * np.where(src >= 28, -1., 1.)
    order = np.argsort(src * n + dst, kind="stable")
    src, dst, weight = src[order], dst[order], weight[order]
    soma, dend = np.zeros((steps, n)), np.zeros((steps, n))
    soma[:, :8] = background
    soma[:, 24:] = background
    soma[24:40, :8] += rng.uniform(.35, .45, (1, 8))
    soma[28:44, 8:24] = .18
    dend[28:44, 8:24] = rng.uniform(.25, .35, (1, 16))
    return dict(src=src, dst=dst, weight=weight, soma_drive=soma, dendritic_drive=dend)


def build(frozen, arrays, factor, tau, learning, *, device="cpu", theta=None):
    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float64, device=device)
    st = frozen["study"]; n = st["neurons"]
    graph = SparseTopology.from_edges(n, torch.as_tensor(arrays["src"], device=device),
                                    torch.as_tensor(arrays["dst"], device=device), tensor(arrays["weight"]))
    model = DendriticDynamics.from_time_constants(
        Dynamics(tensor([.7] * n), tensor([.8] * n)), dt=1., tau_dendrite=4.,
        tau_adaptation=25., coupling=.5, adaptation_strength=.3)
    empty = torch.empty(0, dtype=torch.long, device=device)
    chemistry = RegionalDopamineField(tensor([.5]), tensor([.2]), tensor([0.]),
                                     tensor([[1.]]), empty, empty, tensor([]), dt=1., burst_gain=.8)
    d1, d2 = np.zeros(n), np.zeros(n)
    d1[8:16], d2[16:24] = 1., 1.
    cls = DendriticDopamineMatrixRuntime
    kwargs = {}
    if theta is not None:
        from neurosim_gpu import DendriticDopaminePELSRuntime
        cls = DendriticDopaminePELSRuntime
        kwargs["theta"] = theta
    return cls(
        graph, model, tensor(np.zeros((1, n))), chemistry=chemistry,
        receptors=DopamineReceptors(tensor(d1), tensor(d2), tonic_concentration=.5,
                                    d1_half_saturation=.5, d2_half_saturation=.5),
        neuron_region=torch.zeros(n, dtype=torch.long, device=device),
        config=DendriticPlasticityConfig(
            postsynaptic_factor=factor, drive_scale=0., log_gain_scale=0.,
            learning_rate=st["learning_rate"] if learning else 0.,
            pre_trace_decay=float(np.exp(-1 / 4)), post_trace_decay=float(np.exp(-1 / 4)),
            eligibility_decay=float(np.exp(-1 / tau)), potentiation_scale=1.,
            depression_scale=0., minimum_weight=-.2, maximum_weight=.2), **kwargs)


def metrics(initial, final, eligibility, src, dst, concentration):
    delta = np.abs(final) - np.abs(initial)
    groups = {}
    for prefix, mask in (("cue", src < 8), ("control", src >= 24)):
        for receptor, post in (("d1", (dst >= 8) & (dst < 16)),
                               ("d2", (dst >= 16) & (dst < 24))):
            for sign, pre in (("excitatory", initial > 0), ("inhibitory", initial < 0)):
                selected = mask & post & pre
                if np.any(selected):
                    groups[f"{prefix}_{receptor}_{sign}"] = {
                        "edges": int(selected.sum()),
                        "mean_magnitude_change": float(delta[selected].mean()),
                        "mean_eligibility_at_reward": float(eligibility[selected].mean()),
                    }
    return {"groups": groups, "maximum_absolute_weight_change": float(np.max(np.abs(final - initial))),
            "weight_sign_preserved": bool(np.all(final * initial >= 0)),
            "concentration_peak": float(np.max(concentration)),
            "weight_bound_hits": int(np.sum(np.abs(final) >= .2)),
            "all_finite": bool(np.isfinite(final).all() and np.isfinite(concentration).all())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.protocol = args.protocol.resolve()
    args.output = args.output.resolve()
    frozen = json.loads(args.protocol.read_text(encoding="utf-8"))
    hashes = {p: digest((ROOT / p).read_bytes()) for p in SOURCES}
    if not frozen.get("locked_before_run") or hashes != frozen["source_sha256"]:
        raise ValueError("protocol/source freeze mismatch")
    torch.set_num_threads(1)
    st = frozen["study"]; n, steps = st["neurons"], st["steps"]
    grid = list(itertools.product(st["seeds"], st["background_drives"],
                st["postsynaptic_factors"], st["eligibility_tau_ticks"],
                st["outcome_delays_ticks"], (False, True)))
    all_traces = np.empty((len(grid), steps, 3, n), dtype=np.float64)
    all_c = np.empty((len(grid), steps), dtype=np.float64)
    all_w, all_e, reward_e, rows = [], [], [], []
    fixtures = {}
    started = time.perf_counter()
    for index, (seed, background, factor, tau, delay, learning) in enumerate(grid):
        key = f"seed_{seed}_background_{background:g}"
        if key not in fixtures:
            fixtures[key] = fixture(seed, background, frozen)
        arrays = fixtures[key]
        runtime = build(frozen, arrays, factor, tau, learning)
        drives, ddrives = (torch.from_numpy(arrays[name]) for name in ("soma_drive", "dendritic_drive"))
        reward_tick = st["outcome_base_tick_zero_index"] + delay
        at_reward = None
        for tick in range(steps):
            runtime.step(drives[tick:tick + 1], dendritic_drive=ddrives[tick:tick + 1],
                         rpe=torch.tensor([[1. if tick == reward_tick else 0.]], dtype=torch.float64))
            for compartment, name in enumerate(("state", "dendritic_state", "adaptation_state")):
                all_traces[index, tick, compartment] = getattr(runtime, name)[0].numpy()
            all_c[index, tick] = runtime.concentration.item()
            if tick == reward_tick:
                at_reward = runtime.eligibility.numpy().copy()
        final = runtime.topology.weight.numpy().copy()
        all_w.append(final); all_e.append(runtime.eligibility.numpy().copy()); reward_e.append(at_reward)
        row = dict(index=index, seed=seed, background=background, factor=factor, tau=tau,
                   delay=delay, learning=learning, fixture=key, reward_tick_zero_index=reward_tick,
                   trace_sha256=array_hash(all_traces[index]),
                   final_weight_sha256=array_hash(final),
                   metrics=metrics(arrays["weight"], final, at_reward, arrays["src"], arrays["dst"], all_c[index]))
        rows.append(row)
        if (index + 1) % 36 == 0:
            print(f"{index + 1}/{len(grid)} trajectories", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trajectory_path = args.output.with_suffix(".npz")
    archive = dict(states=all_traces, concentration=all_c, final_weights=np.asarray(all_w),
                   final_eligibility=np.asarray(all_e), reward_eligibility=np.asarray(reward_e))
    for key, arrays in fixtures.items():
        for name, array in arrays.items():
            archive[f"{key}__{name}"] = array
    np.savez_compressed(trajectory_path, **archive)
    payload = dict(protocol=frozen, protocol_sha256=digest(args.protocol.read_bytes()),
                   source_sha256=hashes, command=[sys.executable, *sys.argv],
                   environment=dict(device="cpu", dtype="float64", torch=torch.__version__,
                                    numpy=np.__version__, torch_threads=1),
                   trajectory_file=str(trajectory_path.relative_to(ROOT)),
                   trajectory_sha256=digest(trajectory_path.read_bytes()), runs=rows,
                   elapsed_seconds=time.perf_counter() - started,
                   scope="synthetic local plasticity ablation in arbitrary tick units; no target loss, optimizer, biological fit or speedup measurement")
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"saved {len(rows)} trajectories x {steps} ticks; {trajectory_path.stat().st_size} archive bytes")


if __name__ == "__main__":
    main()
