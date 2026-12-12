"""Stream a fresh 30-seed replication without changing the five-seed study.

Generate full states for one seed, independently replay every tick in memory,
then retain snapshots/probes/fixtures and per-trajectory state hashes. The
original simulation and independent NumPy recurrence are imported unchanged.
"""
import argparse
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import scipy
from scipy.stats import binomtest, rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from homeostatic_learning_study import fixture, probe
from typed_synapse_study import FIELDS, MODES, RULES, simulate
from typed_synapse_dose_match_study import sha
from verify_dose_matched_synapse import independent_calibration, replay_group, replay_probes

OUT = ROOT / "results/extensions/dose_match_30seed_20261210"
PROTOCOL = OUT / "protocol.json"
PARENT = ROOT / "results/raw/mainline/typed_synapse_dose_match_cpu.json"
ENDPOINTS = ("acquisition_contrast_gain", "absolute_full_retention_contrast_drift",
             "final_untrained_positive_edge_change")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf8"))
    assert protocol["locked_before_new_seed_run"]
    for rel, digest in protocol["source_sha256"].items():
        assert sha(ROOT / rel) == digest, rel
    assert sha(PARENT) == protocol["parent_artifact_sha256"]
    return protocol


def lock():
    if PROTOCOL.exists():
        load_protocol()
        print("Existing protocol preserved and hashes verified.", flush=True)
        return
    parent = json.loads(PARENT.read_text(encoding="utf8"))
    for rel, digest in parent["source_sha256"].items():
        assert sha(ROOT / rel) == digest, rel
    st = dict(parent["protocol"]["study"], seeds=list(range(86, 116)))
    assert set(st["seeds"]).isdisjoint(parent["protocol"]["study"]["seeds"])
    assert set(st["seeds"]).isdisjoint(parent["calibration"]["calibration_seeds"])
    sources = dict(parent["source_sha256"])
    for rel in ("benchmarks/extended_dose_match_20261210.py",
                "scripts/verify_dose_matched_synapse.py"):
        sources[rel] = sha(ROOT / rel)
    write_json(PROTOCOL, dict(
        locked_before_new_seed_run=True,
        locked_local=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        parent_artifact=PARENT.relative_to(ROOT).as_posix(), parent_artifact_sha256=sha(PARENT),
        source_sha256=sources, study=st,
        learning_rate=parent["calibration"]["frozen_soft_learning_rate"],
        calibration_seeds=parent["calibration"]["calibration_seeds"],
        excluded_pilot_seeds=parent["protocol"]["study"]["seeds"],
        selection_history="The model, endpoints, and comparison were chosen using the existing five-seed results; the 30 new seeds were not inspected before this lock. No public preregistration is claimed.",
        primary_statistics=dict(unit="one independent weight/input random seed; fixed wiring",
            contrast="soft_matched minus legacy", control="learning",
            endpoints=list(ENDPOINTS), rules=st["rules"], scaling_strengths=st["scaling_strengths"],
            family_size=12, test="two-sided paired Wilcoxon signed-rank; zero_method=wilcox; method=auto; no rounding of paired differences",
            assumption="Wilcoxon location interpretation assumes a symmetric distribution of paired differences.",
            adjustment="Holm step-down over all 12 primary comparisons; alpha=0.05",
            sensitivity="exact two-sided sign test, independently Holm-adjusted across the same 12 comparisons",
            descriptive="median, Q1, Q3, mean, sample SD, paired differences, rank-biserial effect",
            interval="10000 seed-paired percentile-bootstrap mean-difference intervals, descriptive 95%, not simultaneous",
            bootstrap_seed=20261210, bootstrap_resamples=10000),
        retention_policy="Full FP64 states for each seed exist in memory during independent verification, then are released. Every trajectory hash and all snapshots, deterministic probes, fixtures, and verification maxima are archived. Rerun this exact locked source to regenerate per-tick states.",
        scope="Conditional Monte Carlo replication in the existing synthetic 32-unit, 272-edge fixed-wiring model. No biological replicates, task accuracy, new decoder, topology generalization, structural Pareto proof, or publication claim."))
    print(f"Locked 30 fresh seeds, 1920 trajectories, 12 paired primary comparisons: {PROTOCOL}", flush=True)


def endpoints(weights, probes, initial, src):
    delta = probes[:, 1:, 16:80, 0, :] - probes[:, :1, 16:80, 0, :]
    d1 = delta[:, :, :, 8:16].mean(axis=(2, 3))
    contrast = d1[:, 0] - d1[:, 1]
    mask = (src >= 24) & (initial > 0)
    drift = np.abs(np.abs(weights[:, mask]) - np.abs(initial[mask])).mean(axis=1)
    return dict(acquisition_contrast_gain=float(contrast[1]-contrast[0]),
        absolute_full_retention_contrast_drift=float(abs(contrast[4]-contrast[2])),
        final_untrained_positive_edge_change=float(drift[4]),
        probe_D1_A_minus_B=contrast.tolist(), untrained_positive_edge_change_by_stage=drift.tolist())


def generate(seed, protocol):
    started = time.perf_counter()
    st = protocol["study"]; bg = st["validation_background"]
    f = fixture(seed, bg, st)
    combos = list(itertools.product(st["rules"], st["variants"], st["scaling_strengths"], st["controls"]))
    states = np.empty((len(combos), st["steps"], 3, 32), dtype=np.float64)
    collected = {name: [] for name in FIELDS}; probes = []; rows = []
    for index, (rule, variant, strength, control) in enumerate(combos):
        mode = {"legacy":"legacy", "fixed_sign":"fixed_sign", "soft_native":"soft_bound", "soft_matched":"soft_bound"}[variant]
        lr = protocol["learning_rate"] if variant == "soft_matched" else st["initial_learning_rate"]
        out = simulate(f["src"], f["dst"], f["weight"], f["soma_drive"], f["dendritic_drive"],
            f["outcome_"+control], f["phase_ends"], RULES.index(rule), MODES.index(mode), strength,
            control == "frozen", lr, st["target_activity"], st["mean_tau_ticks"], st["maximum_log_scale"], st["warmup_ticks"])
        states[index] = out[0]
        for name, value in zip(FIELDS, out[1:]): collected[name].append(value)
        p = np.stack([probe(f["src"], f["dst"], w, bg) for w in out[1]])
        probes.append(p)
        assert np.isfinite(out[0]).all() and np.all(out[1] * f["weight"][None, :] >= 0)
        rows.append(dict(index=index, seed=seed, background=bg, rule=rule, variant=variant,
            weight_rule=mode, strength=strength, control=control, learning_rate=lr,
            trace_sha256=hashlib.sha256(out[0].tobytes()).hexdigest(),
            metrics=endpoints(out[1], p, f["weight"], f["src"])))
    data = {name: np.asarray(values) for name, values in collected.items()}
    data["probe_states"] = np.asarray(probes)
    maxima = {}; replay_group(f, rows, st, data, states, maxima); replay_probes(f, rows, data, maxima)
    prefixes = frozen = 0
    for row in rows:
        idx = row["index"]
        if row["control"] == "learning":
            np.testing.assert_array_equal(states[idx, :st["warmup_ticks"]+65], states[idx+1, :st["warmup_ticks"]+65])
            prefixes += 1
        if row["control"] == "frozen":
            np.testing.assert_array_equal(data["weight_snapshots"][idx], np.broadcast_to(f["weight"], (5, len(f["weight"]))))
            frozen += 1
    report = dict(status="passed", seed=seed, trajectories=len(rows),
        independently_replayed_ticks=len(rows)*st["steps"],
        independently_replayed_probe_ticks=len(rows)*5*4*128,
        maximum_errors=maxima, paired_none_causal_prefixes=prefixes,
        exact_frozen_weight_conditions=frozen, elapsed_seconds=time.perf_counter()-started)
    return rows, data, f, states, report


def pilot_check():
    protocol = load_protocol(); parent = json.loads(PARENT.read_text(encoding="utf8"))
    rows, data, f, states, report = generate(81, protocol)
    with np.load(ROOT / parent["archive_file"], allow_pickle=False) as original:
        for name, values in data.items():
            np.testing.assert_array_equal(values, original[name][:64])
    old = np.load(ROOT / parent["states_file"], mmap_mode="r", allow_pickle=False)
    np.testing.assert_array_equal(states, old[:64])
    assert all(r["trace_sha256"] == parent["runs"][r["index"]]["trace_sha256"] for r in rows)
    write_json(OUT / "pilot_equivalence.json", dict(**report, protocol_sha256=sha(PROTOCOL),
        parent_artifact_sha256=sha(PARENT), full_states_and_all_archived_fields_bitwise_equal=True))
    print("Pilot seed 81: all 64 full state trajectories and all archived fields reproduced bitwise; independent replay passed.", flush=True)


def run():
    protocol = load_protocol()
    independent = independent_calibration(protocol["study"])
    np.testing.assert_allclose(independent["learning_rate"], protocol["learning_rate"], rtol=5e-12, atol=1e-14)
    write_json(OUT / "calibration_verification.json", dict(status="passed", independent=independent,
        protocol_sha256=sha(PROTOCOL), learning_rate_reused_without_refit=protocol["learning_rate"]))
    for i, seed in enumerate(protocol["study"]["seeds"]):
        jp = OUT / f"seed_{seed}.json"; ap = jp.with_suffix(".npz")
        if jp.exists():
            record = json.loads(jp.read_text())
            assert record["protocol_sha256"] == sha(PROTOCOL) and record["archive_sha256"] == sha(ap)
            assert record["verification"]["status"] == "passed"
            print(f"{i+1}/30 seed {seed}: verified existing checkpoint", flush=True)
            continue
        rows, data, f, states, verification = generate(seed, protocol)
        del states
        data.update({"fixture__"+k:v for k,v in f.items()})
        np.savez_compressed(ap, **data)
        write_json(jp, dict(protocol_sha256=sha(PROTOCOL), archive_file=ap.name, archive_sha256=sha(ap),
            runs=rows, verification=verification,
            environment=dict(numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version())))
        del data, f
        print(f"{i+1}/30 seed {seed}: 64 full trajectories + probes independently passed; max state error={verification['maximum_errors']['states']:.3g}; {verification['elapsed_seconds']:.1f}s", flush=True)


def describe(x):
    x = np.asarray(x, dtype=float)
    return dict(n=len(x), median=float(np.median(x)), q1=float(np.quantile(x,.25)),
        q3=float(np.quantile(x,.75)), mean=float(x.mean()), sample_sd=float(x.std(ddof=1)),
        minimum=float(x.min()), maximum=float(x.max()))


def holm(pvalues):
    p = np.asarray(pvalues); order = np.argsort(p, kind="stable"); result = np.empty_like(p)
    result[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p),0,-1)))
    return result.tolist()


def summarize():
    protocol = load_protocol(); rows = []; verifies = []
    for seed in protocol["study"]["seeds"]:
        path = OUT / f"seed_{seed}.json"; record = json.loads(path.read_text())
        assert record["protocol_sha256"] == sha(PROTOCOL)
        assert record["archive_sha256"] == sha(OUT / record["archive_file"])
        assert record["verification"]["status"] == "passed"
        rows.extend(record["runs"]); verifies.append(record["verification"])
    assert len(rows) == 1920 and len({(r['seed'],r['rule'],r['variant'],r['strength'],r['control']) for r in rows}) == 1920
    tests = []; rng = np.random.default_rng(protocol["primary_statistics"]["bootstrap_seed"])
    resamples = rng.integers(0,30,size=(10000,30))
    for rule, strength, endpoint in itertools.product(protocol["study"]["rules"], protocol["study"]["scaling_strengths"], ENDPOINTS):
        groups = {}
        for variant in ("legacy", "soft_matched"):
            selected = sorted([r for r in rows if r["rule"]==rule and r["strength"]==strength and r["control"]=="learning" and r["variant"]==variant], key=lambda r:r["seed"])
            assert [r["seed"] for r in selected] == protocol["study"]["seeds"]
            groups[variant] = np.array([r["metrics"][endpoint] for r in selected])
        diff = groups["soft_matched"] - groups["legacy"]
        nz = diff[diff != 0]; ranks = rankdata(abs(nz))
        w = wilcoxon(diff, zero_method="wilcox", alternative="two-sided", method="auto") if len(nz) else None
        sign_p = binomtest(int(np.sum(nz>0)), len(nz), .5).pvalue if len(nz) else 1.
        tests.append(dict(rule=rule, scaling_strength=strength, endpoint=endpoint, n=30,
            legacy=describe(groups["legacy"]), soft_matched=describe(groups["soft_matched"]),
            paired_difference=describe(diff), differences=diff.tolist(),
            bootstrap_mean_difference_95pct=np.quantile(diff[resamples].mean(axis=1),[.025,.975]).tolist(),
            wilcoxon_statistic=float(w.statistic) if w else 0., wilcoxon_p=float(w.pvalue) if w else 1.,
            rank_biserial=float(np.sum(ranks*np.sign(nz))/ranks.sum()) if len(nz) else 0.,
            sign_test_p=float(sign_p), positive=int(np.sum(diff>0)), negative=int(np.sum(diff<0)), zero=int(np.sum(diff==0))))
    assert len(tests) == 12
    for test, p, ps in zip(tests, holm([x['wilcoxon_p'] for x in tests]), holm([x['sign_test_p'] for x in tests])):
        test.update(wilcoxon_p_holm=p, sign_test_p_holm=ps)
    maxima = {name:max(v['maximum_errors'][name] for v in verifies) for name in verifies[0]['maximum_errors']}
    report = dict(protocol_sha256=sha(PROTOCOL), seed_count=30, pilot_seeds_pooled=False,
        statistics=protocol['primary_statistics'], comparisons=tests,
        verification=dict(status="passed", trajectories=1920, independently_replayed_ticks=sum(v['independently_replayed_ticks'] for v in verifies),
            independently_replayed_probe_ticks=sum(v['independently_replayed_probe_ticks'] for v in verifies),
            exact_frozen_weight_conditions=sum(v['exact_frozen_weight_conditions'] for v in verifies),
            paired_none_causal_prefixes=sum(v['paired_none_causal_prefixes'] for v in verifies), maximum_errors=maxima),
        scope=protocol['scope'])
    write_json(OUT / 'statistics.json', report)
    lines = ['# Fresh 30-seed dose-matching replication', '',
        'Seeds 86–115; calibration seeds 71–75 and pilot seeds 81–85 excluded. Frozen LR reused without fitting to these results. All 64 conditions per seed run and independently replayed.', '',
        'Paired unit: weight/input seed with fixed wiring. Positive differences mean soft-matched > legacy; lower retention and untrained-edge drift are preferred. Bootstrap intervals describe paired mean differences and are not simultaneous intervals.', '',
        '| Rule | Scaling | Endpoint | Legacy median [Q1, Q3] | Matched median [Q1, Q3] | Paired mean difference [95% bootstrap] | Wilcoxon Holm p | Sign-test Holm p |',
        '|---|---:|---|---|---|---|---:|---:|']
    def fmt(s): return f"{s['median']:.6g} [{s['q1']:.6g}, {s['q3']:.6g}]"
    for t in tests:
        ci=t['bootstrap_mean_difference_95pct']
        lines.append(f"| {t['rule']} | {t['scaling_strength']} | {t['endpoint']} | {fmt(t['legacy'])} | {fmt(t['soft_matched'])} | {t['paired_difference']['mean']:.6g} [{ci[0]:.6g}, {ci[1]:.6g}] | {t['wilcoxon_p_holm']:.4g} | {t['sign_test_p_holm']:.4g} |")
    lines += ['', 'These Monte Carlo tests apply to the specified simulator/seed-generating procedure. They do not provide biological inference or establish a structural Pareto frontier. Wilcoxon location inference additionally assumes symmetric paired differences; the sign test is a separate sensitivity analysis.', '', 'The deterministic probes do not provide independent trial noise or a trained/tested decoder. No classification accuracy or behavioral performance is claimed.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(report['verification'], indent=2), flush=True)
    print(f"Saved 12 multiplicity-adjusted comparisons: {OUT/'statistics.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "pilot-check", "run", "summarize"))
    action = parser.parse_args().action
    {"lock":lock, "pilot-check":pilot_check, "run":run, "summarize":summarize}[action]()
