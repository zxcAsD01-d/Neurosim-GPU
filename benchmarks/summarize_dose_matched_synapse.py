"""Descriptive five-seed summaries for the frozen typed-synapse study."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def stats(values):
    x = np.asarray(values, dtype=np.float64)
    return dict(mean=np.mean(x, axis=0).tolist(),
                population_sd=np.std(x, axis=0).tolist(),
                minimum=np.min(x, axis=0).tolist(),
                maximum=np.max(x, axis=0).tolist(), seeds=len(x))


def main():
    source = ROOT / "results/raw/mainline/typed_synapse_dose_match_cpu.json"
    result = json.loads(source.read_text(encoding="utf-8"))
    protocol = result["protocol"]["study"]
    with np.load(ROOT / result["archive_file"], allow_pickle=False) as archive:
        weights = archive["weight_snapshots"]
        probes = archive["probe_states"]
        phase_moments = archive["phase_moments"]
        phase_counts = archive["phase_counts"]
        projection_counts = archive["projection_counts"]
        fixtures = {name: archive[name] for name in archive.files
                    if name.endswith("__src") or name.endswith("__weight")}

    runs, grouped = [], {}
    for row in result["runs"]:
        i, fixture = row["index"], row["fixture"]
        initial = fixtures[fixture + "__weight"]
        src = fixtures[fixture + "__src"]
        p = probes[i]
        # Same-weight, no-cue subtraction; three cue probes are A, B, untrained control.
        delta = p[:, 1:, 16:80, 0, :] - p[:, :1, 16:80, 0, :]
        d1 = delta[:, :, :, 8:16].mean(axis=(2, 3))
        d2 = delta[:, :, :, 16:24].mean(axis=(2, 3))
        contrast = d1[:, 0] - d1[:, 1]
        magnitude_change = np.abs(weights[i]) - np.abs(initial)[None, :]
        control_edges = (src >= 24) & (initial > 0)
        w = weights[i]
        count = phase_counts[i]
        metrics = dict(
            probe_D1_A_minus_B=contrast.tolist(),
            probe_D1_untrained_control=d1[:, 2].tolist(),
            probe_D2_A_minus_B=(d2[:, 0] - d2[:, 1]).tolist(),
            acquisition_contrast_gain=float(contrast[1] - contrast[0]),
            reversal_contrast_change=float(contrast[2] - contrast[1]),
            unrewarded_cue_contrast_drift=float(contrast[3] - contrast[2]),
            quiet_retention_contrast_drift=float(contrast[4] - contrast[3]),
            full_retention_contrast_drift=float(contrast[4] - contrast[2]),
            phase_mean_activity=(phase_moments[i, :, 0] / count).tolist(),
            phase_homeostatic_rmse=np.sqrt(phase_moments[i, :, 1] / count).tolist(),
            phase_soma_saturation_fraction=(phase_moments[i, :, 2] / count).tolist(),
            untrained_positive_control_mean_abs_weight_change=np.abs(
                magnitude_change[:, control_edges]).mean(axis=1).tolist(),
            mean_abs_weight=np.abs(w).mean(axis=1).tolist(),
            zero_weight_fraction=(w == 0).mean(axis=1).tolist(),
            upper_bound_fraction=(np.abs(w) >= .2 - 1e-14).mean(axis=1).tolist(),
            weight_abs_quantiles=np.quantile(np.abs(w), [0, .1, .5, .9, 1], axis=1).T.tolist(),
            retention_weight_L1=float(np.abs(w[4] - w[2]).sum()),
            reward_bound_proposals=int(projection_counts[i, 0]),
            scaling_bound_proposals=int(projection_counts[i, 1]),
        )
        entry = dict(**row, metrics=metrics)
        runs.append(entry)
        key = (row["background"], row["rule"], row["variant"],
               row["strength"], row["control"])
        grouped.setdefault(key, []).append(entry)

    conditions = []
    for key, entries in sorted(grouped.items()):
        assert len(entries) == len(protocol["seeds"])
        assert sorted(item["seed"] for item in entries) == protocol["seeds"]
        names = entries[0]["metrics"]
        conditions.append(dict(
            **dict(zip(("background", "induction_rule", "variant",
                        "scaling_strength", "control"), key)),
            metrics={name: stats([item["metrics"][name] for item in entries])
                     for name in names},
        ))

    output = ROOT / "results/raw/mainline/typed_synapse_dose_match_summary.json"
    summary = dict(
        source_artifact=source.relative_to(ROOT).as_posix(),
        source_artifact_sha256=sha(source),
        archive_sha256=result["archive_sha256"],
        verification_sha256=sha(ROOT / "results/raw/mainline/typed_synapse_dose_match_verification.json"),
        summarizer_sha256=sha(Path(__file__)),
        seed_count=len(protocol["seeds"]),
        runs=runs, conditions=conditions,
        scope=("Within-five-seed descriptive means, population SD and ranges."
               " Fixed-weight probes are not behavior accuracy; no inferential tests,"
               " biological calibration, or universal rule ranking."),
    )
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    chosen = [item for item in conditions if item["background"] == .12
              and item["induction_rule"] == "positive_covariance"
              and item["scaling_strength"] == .02 and item["control"] == "learning"]
    print(f"saved {len(runs)} run summaries and {len(conditions)} five-seed conditions")
    for item in chosen:
        m = item["metrics"]
        print(item["variant"], json.dumps({name: m[name]["mean"] for name in (
            "probe_D1_A_minus_B", "acquisition_contrast_gain",
            "full_retention_contrast_drift", "phase_homeostatic_rmse",
            "untrained_positive_control_mean_abs_weight_change",
            "zero_weight_fraction", "upper_bound_fraction")}, allow_nan=False))


if __name__ == "__main__":
    main()
