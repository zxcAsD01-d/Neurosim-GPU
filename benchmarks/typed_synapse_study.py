"""Frozen local-learning ablation: silent synapses and efficacy dependence.

Shared inputs/episodes with homeostatic_learning_study. No BPTT, readout or
task-loss optimization. All neural states and phase synaptic states are kept.
"""
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import time

import numba
import numpy as np
import torch

from homeostatic_learning_study import fixture, probe, build_torch as build_homeostatic
from neurosim_gpu.typed_plasticity import (TypedPlasticityConfig,
    TypedDendriticMatrixRuntime, TypedDendriticPELSRuntime)

ROOT = Path(__file__).resolve().parents[1]
MODES = ("legacy", "fixed_sign", "soft_bound")
RULES = ("trace", "covariance", "positive_covariance")
FIELDS = ("weight_snapshots", "mean_snapshots", "trace_snapshots",
          "eligibility_snapshots", "concentration_snapshots",
          "phase_moments", "phase_counts", "projection_counts")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024): h.update(block)
    return h.hexdigest()


def grid(st):
    return list(itertools.product(st["seeds"], st["backgrounds"], st["rules"],
        st["weight_rules"], st["scaling_strengths"], st["controls"]))


@numba.njit(cache=True)
def simulate(src, dst, w0, drive, ddrive, outcome, phase_ends, rule, mode,
             strength, frozen, lr, target, tau_mean, max_log, warmup):
    steps, n = drive.shape; edges = len(src)
    w = w0.copy(); identity = np.sign(w0)
    s = np.zeros(n); d = np.zeros(n); a = np.zeros(n); q = np.zeros(n)
    pre = np.zeros(n); post = np.zeros(n); e = np.zeros(edges); c = .5
    states = np.empty((steps, 3, n)); snapshots = np.empty((5, edges))
    means = np.empty((5, n)); traces = np.empty((5, 2, n)); es = np.empty((5, edges)); cs = np.empty(5)
    moments = np.zeros((4, 3)); counts = np.zeros(4, dtype=np.int64)
    bounds = np.zeros(2, dtype=np.int64); snapshot = 0
    rd, ra, re, rq, rt = np.exp(-1/4.), np.exp(-1/25.), np.exp(-1/32.), np.exp(-1/tau_mean), np.exp(-1/(4. if rule == 0 else 64.))
    for tick in range(steps):
        current = np.zeros(n)
        for edge in range(edges): current[dst[edge]] += w[edge] * s[src[edge]]
        dn = rd*d + (1-rd)*np.tanh(current + ddrive[tick])
        sn = np.minimum(1., np.maximum(0., .7*s + .24*np.tanh(.5*current + .5*dn - .3*a + drive[tick])))
        an = ra*a + (1-ra)*sn; factor = np.minimum(1., np.maximum(0., dn))
        if rule == 0:
            pre = rt*pre + (1-rt)*s; post = rt*post + (1-rt)*factor
        for edge in range(edges):
            i, j = src[edge], dst[edge]
            if rule == 0: local = pre[i]*factor[j]
            else:
                x, y = s[i]-pre[i], factor[j]-post[j]
                if rule == 2: x, y = max(0., x), max(0., y)
                local = x*y
            e[edge] = min(1., max(-1., re*e[edge] + (1-re)*min(1., max(-1., local))))
        if rule != 0:
            pre = rt*pre + (1-rt)*s; post = rt*post + (1-rt)*factor
        r = outcome[tick]
        release = .1*(1-min(1., max(0., -r))) + .8*max(0., r)
        c = max(0., c + release - .2*c)
        if tick >= warmup and not frozen:
            for edge in range(edges):
                j = dst[edge]; gate = 0.
                if 8 <= j < 16: gate = c/(.5+c)-.5
                elif 16 <= j < 24: gate = -(c/(.5+c)-.5)
                magnitude = abs(w[edge]); increment = lr*gate*e[edge]
                if mode == 2:
                    fraction = min(1., max(0., magnitude/.2))
                    increment *= (1-fraction) if increment >= 0 else fraction
                candidate = magnitude + increment
                if candidate < 0 or candidate > .2: bounds[0] += 1
                sign = np.sign(w[edge]) if mode == 0 else identity[edge]
                w[edge] = sign*min(.2, max(0., candidate))
        q = rq*q + (1-rq)*sn
        if tick >= warmup and not frozen and strength > 0:
            for edge in range(edges):
                if w[edge] > 0:
                    log_scale = min(max_log, max(-max_log, strength*(target-q[dst[edge]])))
                    candidate = w[edge]*np.exp(log_scale)
                    if candidate > .2: bounds[1] += 1
                    w[edge] = min(.2, candidate)
        s, d, a = sn, dn, an
        states[tick, 0] = s; states[tick, 1] = d; states[tick, 2] = a
        if tick >= warmup:
            phase = 0
            while phase < 3 and tick >= phase_ends[phase+1]: phase += 1
            for neuron in range(8,24):
                moments[phase,0] += s[neuron]
                moments[phase,1] += (q[neuron]-target)**2
                if s[neuron] >= .99: moments[phase,2] += 1
            counts[phase] += 16
        if snapshot < 5 and tick+1 == phase_ends[snapshot]:
            snapshots[snapshot] = w; means[snapshot] = q
            traces[snapshot,0] = pre; traces[snapshot,1] = post
            es[snapshot] = e; cs[snapshot] = c; snapshot += 1
    return states, snapshots, means, traces, es, cs, moments, counts, bounds


def build_torch(f, row, st, *, device="cpu", theta=None):
    base = build_homeostatic(f, row, st, device=device, theta=theta)
    if row["weight_rule"] == "legacy": return base
    options = {name: getattr(base.config, name) for name in base.config.__dataclass_fields__}
    cls = TypedDendriticMatrixRuntime if theta is None else TypedDendriticPELSRuntime
    return cls(base.topology, base.compartment_dynamics, base.state, chemistry=base.chemistry,
        receptors=base.receptors, neuron_region=base.neuron_region,
        config=TypedPlasticityConfig(**options, weight_rule=row["weight_rule"]),
        **({} if theta is None else dict(theta=theta)))


def main():
    path = ROOT/"results/protocols/typed_synapse_20261209.json"
    protocol = json.loads(path.read_text()); st = protocol["study"]
    assert protocol["locked_before_run"]
    for name, value in protocol["source_sha256"].items(): assert sha(ROOT/name) == value, name
    combinations = grid(st); data = ROOT/"data/typed_synapse"; data.mkdir(parents=True, exist_ok=True)
    state_path = data/"all_states.npy"
    states = np.lib.format.open_memmap(state_path, mode="w+", dtype=np.float64,
        shape=(len(combinations), st["steps"], 3, 32))
    collected = {name: [] for name in FIELDS}; fixtures = {}; probes = []; rows = []
    started = time.perf_counter()
    for index, values in enumerate(combinations):
        seed, bg, rule, mode, strength, control = values
        key = f"seed{seed}_bg{bg:g}"
        if key not in fixtures: fixtures[key] = fixture(seed, bg, st)
        f = fixtures[key]
        result = simulate(f["src"], f["dst"], f["weight"], f["soma_drive"],
            f["dendritic_drive"], f["outcome_"+control], f["phase_ends"], RULES.index(rule),
            MODES.index(mode), strength, control == "frozen", st["learning_rate"],
            st["target_activity"], st["mean_tau_ticks"], st["maximum_log_scale"], st["warmup_ticks"])
        states[index] = result[0]
        for name, value in zip(FIELDS, result[1:]): collected[name].append(value)
        probes.append(np.stack([probe(f["src"], f["dst"], w, bg) for w in result[1]]))
        rows.append(dict(index=index, seed=seed, background=bg, rule=rule, weight_rule=mode,
            strength=strength, control=control, fixture=key,
            trace_sha256=hashlib.sha256(result[0].tobytes()).hexdigest(),
            all_finite=bool(np.isfinite(result[0]).all()),
            sign_preserved=bool(np.all(result[1] * f["weight"][None,:] >= 0))))
        if (index+1) % 48 == 0: print(f"{index+1}/{len(combinations)} trajectories", flush=True)
    states.flush(); del states
    arrays = {name: np.array(value) for name,value in collected.items()}
    arrays["probe_states"] = np.array(probes)
    for key,f in fixtures.items():
        for name,value in f.items(): arrays[key+"__"+name] = value
    output = ROOT/"results/raw/mainline/typed_synapse_cpu.json"; bundle = output.with_suffix(".npz")
    np.savez_compressed(bundle, **arrays)
    output.write_text(json.dumps(dict(protocol=protocol, protocol_sha256=sha(path),
        source_sha256=protocol["source_sha256"], states_file=state_path.relative_to(ROOT).as_posix(),
        states_sha256=sha(state_path), archive_file=bundle.relative_to(ROOT).as_posix(),
        archive_sha256=sha(bundle), runs=rows, elapsed_seconds=time.perf_counter()-started,
        environment=dict(numpy=np.__version__, numba=numba.__version__, torch=torch.__version__),
        scope="local rate-learning hypotheses, no behavioral task or biological time calibration"),
        indent=2, allow_nan=False)+"\n")
    print(f"saved {len(rows)} trajectories / {len(rows)*st['steps']} ticks in {time.perf_counter()-started:.1f}s")


if __name__ == "__main__": main()
