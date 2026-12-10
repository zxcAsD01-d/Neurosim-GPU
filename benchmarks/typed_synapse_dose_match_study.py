"""Held-out local-plasticity comparison with preregistered update-dose matching."""
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import time

import numba
import numpy as np
import torch

from homeostatic_learning_study import fixture, probe
from typed_synapse_study import MODES, RULES, simulate

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_SEEDS = (71, 72, 73, 74, 75)
VALIDATION_SEEDS = (81, 82, 83, 84, 85)
BACKGROUNDS = (0.04, 0.12)
RULES_TO_TEST = ("covariance", "positive_covariance")
VARIANTS = ("legacy", "fixed_sign", "soft_native", "soft_matched")
CONTROLS = ("learning", "none", "shuffled", "frozen")
STRENGTHS = (0.0, 0.02)
FIELDS = ("weight_snapshots", "mean_snapshots", "trace_snapshots",
          "eligibility_snapshots", "concentration_snapshots",
          "phase_moments", "phase_counts", "projection_counts")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def study_config():
    phase_episodes = (36, 36, 24, 24)
    warmup, episode_ticks = 512, 128
    return dict(seeds=list(VALIDATION_SEEDS), backgrounds=list(BACKGROUNDS),
        rules=list(RULES_TO_TEST), variants=list(VARIANTS),
        scaling_strengths=list(STRENGTHS), controls=list(CONTROLS),
        warmup_ticks=warmup, phase_episodes=list(phase_episodes),
        episode_ticks=episode_ticks, steps=warmup+sum(phase_episodes)*episode_ticks,
        initial_learning_rate=0.2, target_activity=0.04, mean_tau_ticks=256.0,
        maximum_log_scale=0.002, neurons=32, edges=272,
        validation_background=0.12)


@numba.njit(cache=True)
def frozen_local_signals(src, dst, w0, drive, ddrive, outcome, rule, warmup,
                         calibration_end):
    """Local gated eligibility proposals on one shared, fixed-weight trajectory."""
    steps, n = drive.shape
    edges = len(src)
    s = np.zeros(n); d = np.zeros(n); a = np.zeros(n)
    pre = np.zeros(n); post = np.zeros(n); eligibility = np.zeros(edges)
    concentration = 0.5
    signals = np.zeros((calibration_end-warmup, edges))
    rd, ra, re = np.exp(-1/4.), np.exp(-1/25.), np.exp(-1/32.)
    rt = np.exp(-1/(4. if rule == 0 else 64.))
    for tick in range(steps):
        current = np.zeros(n)
        for edge in range(edges):
            current[dst[edge]] += w0[edge]*s[src[edge]]
        dend = rd*d + (1-rd)*np.tanh(current+ddrive[tick])
        soma = np.minimum(1., np.maximum(0., .7*s+.24*np.tanh(.5*current+.5*dend-.3*a+drive[tick])))
        adaptation = ra*a+(1-ra)*soma
        factor = np.minimum(1., np.maximum(0., dend))
        if rule == 0:
            pre = rt*pre+(1-rt)*s; post=rt*post+(1-rt)*factor
        for edge in range(edges):
            i, j = src[edge], dst[edge]
            if rule == 0:
                local = pre[i]*factor[j]
            else:
                x, y = s[i]-pre[i], factor[j]-post[j]
                if rule == 2:
                    x, y = max(0.,x), max(0.,y)
                local = x*y
            eligibility[edge] = min(1.,max(-1.,re*eligibility[edge]+(1-re)*min(1.,max(-1.,local))))
        if rule != 0:
            pre = rt*pre+(1-rt)*s; post=rt*post+(1-rt)*factor
        r = outcome[tick]
        release=.1*(1-min(1.,max(0.,-r)))+.8*max(0.,r)
        concentration=max(0.,concentration+release-.2*concentration)
        if warmup <= tick < calibration_end:
            for edge in range(edges):
                j=dst[edge]; gate=0.
                if 8 <= j < 16: gate=concentration/(.5+concentration)-.5
                elif 16 <= j < 24: gate=-(concentration/(.5+concentration)-.5)
                signals[tick-warmup,edge]=gate*eligibility[edge]
        s,d,a=soma,dend,adaptation
    return signals


def calibration(st):
    per_stratum=[]; additive_dose=0.; soft_unit_dose=0.; fixture_count=0
    calibration_end=st["warmup_ticks"]+st["phase_episodes"][0]*st["episode_ticks"]
    for seed,bg,rule in itertools.product(CALIBRATION_SEEDS,BACKGROUNDS,RULES_TO_TEST):
        f=fixture(seed,bg,st); rule_index=RULES.index(rule)
        signal=frozen_local_signals(f["src"],f["dst"],f["weight"],
            f["soma_drive"],f["dendritic_drive"],f["outcome_learning"],
            rule_index,st["warmup_ticks"],calibration_end)
        magnitude=np.abs(f["weight"])/.2
        fraction=np.minimum(1.,np.maximum(0.,magnitude))[None,:]
        attenuation=np.where(signal>=0.,1.-fraction,fraction)
        base=st["initial_learning_rate"]*float(np.abs(signal).sum())
        matched=st["initial_learning_rate"]*float(np.abs(signal*attenuation).sum())
        additive_dose+=base; soft_unit_dose+=matched; fixture_count+=1
        per_stratum.append(dict(seed=seed,background=bg,rule=rule,
            shared_fixed_weight_additive_dose=base,
            shared_fixed_weight_soft_bound_dose_at_native_lr=matched,
            soft_to_additive_ratio=matched/base if base else None))
    if not np.isfinite(additive_dose+soft_unit_dose) or soft_unit_dose<=0:
        raise RuntimeError("dose-matching calibration has zero or non-finite proposal dose")
    matched_lr=st["initial_learning_rate"]*additive_dose/soft_unit_dose
    return dict(calibration_seeds=list(CALIBRATION_SEEDS),backgrounds=list(BACKGROUNDS),
        rules=list(RULES_TO_TEST),fixtures=fixture_count,window="first acquisition phase after 512-tick warmup, 36x128 ticks",
        method="sum absolute gate*eligibility efficacy proposals on identical frozen-weight neural/trace/chemistry trajectories; soft-bound attenuation uses initial |w|/0.2; no weight updates, clipping or homeostatic scaling during dose calculation",
        additive_native_total_dose=additive_dose,soft_native_total_dose=soft_unit_dose,
        soft_native_to_additive_ratio=soft_unit_dose/additive_dose,
        frozen_soft_learning_rate=matched_lr,matched_total_dose_at_formula=soft_unit_dose*matched_lr/st["initial_learning_rate"],
        target_total_dose=additive_dose,per_stratum=per_stratum)


def combinations(st):
    return list(itertools.product(st["seeds"],st["rules"],st["variants"],
        st["scaling_strengths"],st["controls"]))


def main():
    protocol_path=ROOT/"results/protocols/typed_synapse_dose_match_20261209.json"
    protocol=json.loads(protocol_path.read_text(encoding="utf-8"))
    if not protocol.get("locked_before_run"):
        raise RuntimeError("study protocol must be frozen before numerical runs")
    for rel,expected in protocol["source_sha256"].items():
        if sha(ROOT/rel)!=expected: raise RuntimeError(f"source hash differs from frozen protocol: {rel}")
    st=protocol["study"]; dose=calibration(st)
    matched_lr=dose["frozen_soft_learning_rate"]
    combos=combinations(st)
    state_path=ROOT/"data/typed_synapse_dose_match/all_states.npy"
    state_path.parent.mkdir(parents=True,exist_ok=True)
    states=np.lib.format.open_memmap(state_path,mode="w+",dtype=np.float64,
        shape=(len(combos),st["steps"],3,st["neurons"]))
    collected={name:[] for name in FIELDS}; fixtures={}; probe_states=[]; rows=[]
    started=time.perf_counter()
    for index,(seed,rule,variant,strength,control) in enumerate(combos):
        bg=st["validation_background"];key=f"seed{seed}_bg{bg:g}"
        if key not in fixtures: fixtures[key]=fixture(seed,bg,st)
        f=fixtures[key]
        mode={"legacy":"legacy","fixed_sign":"fixed_sign",
              "soft_native":"soft_bound","soft_matched":"soft_bound"}[variant]
        lr=matched_lr if variant=="soft_matched" else st["initial_learning_rate"]
        out=simulate(f["src"],f["dst"],f["weight"],f["soma_drive"],
            f["dendritic_drive"],f["outcome_"+control],f["phase_ends"],
            RULES.index(rule),MODES.index(mode),strength,control=="frozen",lr,
            st["target_activity"],st["mean_tau_ticks"],st["maximum_log_scale"],st["warmup_ticks"])
        states[index]=out[0]
        for name,value in zip(FIELDS,out[1:]): collected[name].append(value)
        probe_states.append(np.stack([probe(f["src"],f["dst"],w,bg) for w in out[1]]))
        rows.append(dict(index=index,seed=seed,background=bg,rule=rule,variant=variant,
            weight_rule=mode,strength=strength,control=control,learning_rate=lr,fixture=key,
            trace_sha256=hashlib.sha256(out[0].tobytes()).hexdigest(),
            all_finite=bool(np.isfinite(out[0]).all()),
            sign_preserved=bool(np.all(out[1]*f["weight"][None,:]>=0))))
        if (index+1)%32==0: print(f"{index+1}/{len(combos)} trajectories",flush=True)
    states.flush();del states
    arrays={name:np.asarray(values) for name,values in collected.items()}
    arrays["probe_states"]=np.asarray(probe_states)
    for key,f in fixtures.items():
        for name,value in f.items(): arrays[key+"__"+name]=value
    output=ROOT/"results/raw/mainline/typed_synapse_dose_match_cpu.json"
    archive=output.with_suffix(".npz");np.savez_compressed(archive,**arrays)
    output.write_text(json.dumps(dict(protocol=protocol,protocol_sha256=sha(protocol_path),
        source_sha256=protocol["source_sha256"],calibration=dose,
        states_file=state_path.relative_to(ROOT).as_posix(),states_sha256=sha(state_path),
        archive_file=archive.relative_to(ROOT).as_posix(),archive_sha256=sha(archive),
        runs=rows,elapsed_seconds=time.perf_counter()-started,
        environment=dict(numpy=np.__version__,numba=numba.__version__,torch=torch.__version__),
        scope="held-out local rate-learning dose-matched ablation; no behavioral task or biological time calibration"),
        indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"saved {len(rows)} trajectories / {len(rows)*st['steps']} ticks; matched soft LR={matched_lr:.12g}; {time.perf_counter()-started:.1f}s",flush=True)


if __name__=="__main__": main()
