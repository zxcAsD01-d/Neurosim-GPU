"""Calibrated activity-rate study for the three-state PELS path.

Thresholds are calibrated from an exact matrix rollout, then each target rate is
measured with the same graph, inputs and initial state.  The report separates
the requested rate from the actually emitted edge fraction and compares every
approximate trajectory with the exact matrix trajectory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch

from neurosim_gpu import (
    DendriticDynamics,
    DendriticMatrixRuntime,
    DendriticPELSRuntime,
    Dynamics,
    NativeDendriticMatrixRuntime,
    NativeDendriticPELSRuntime,
    random_topology,
)
from neurosim_gpu.native import load_native_extension


def drive_at(tick: int, batch: int, neurons: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = torch.float32
    t = torch.tensor(float(tick), device=device, dtype=dtype)
    n = torch.arange(neurons, device=device, dtype=dtype).view(1, -1)
    b = torch.arange(batch, device=device, dtype=dtype).view(-1, 1)
    drive = 0.2 + 0.08 * torch.sin(0.11 * t + 0.037 * n + 0.19 * b)
    dendritic = 0.08 + 0.03 * torch.cos(0.07 * t + 0.021 * n)
    return drive, dendritic.expand(batch, -1)


def make_model(neurons: int, device: torch.device) -> DendriticDynamics:
    soma = Dynamics(
        torch.full((neurons,), 0.72, device=device),
        torch.full((neurons,), 0.8, device=device),
    )
    return DendriticDynamics.from_time_constants(
        soma, dt=1.0, tau_dendrite=4.0, tau_adaptation=25.0,
        coupling=0.5, adaptation_strength=0.2,
    )


@torch.inference_mode()
def measure_active_edge_fraction(graph, model, initial, theta: float, steps: int) -> float:
    runtime = DendriticPELSRuntime(
        graph, model, initial.clone(), theta=theta, propagation="matrix"
    )
    active_edges = 0
    total_edges = 0
    warmup = max(1, steps // 4)
    for tick in range(warmup + steps):
        drive, dendritic = drive_at(tick, initial.shape[0], graph.n_neurons, initial.device)
        _, stats = runtime.step(drive, dendritic_drive=dendritic, collect_stats=True)
        if tick >= warmup:
            active_edges += stats.active_edges
            total_edges += graph.n_edges * initial.shape[0]
    return active_edges / max(total_edges, 1)


@torch.inference_mode()
def calibrate_thresholds(graph, model, initial, calibration_steps: int, rates: list[float]):
    thresholds = {}
    diagnostics = {}
    for rate in rates:
        observations = []
        if rate >= 1.0:
            threshold = 0.0
            observations.append({
                "theta": threshold,
                "active_edge_fraction": measure_active_edge_fraction(
                    graph, model, initial, threshold, calibration_steps
                ),
            })
        else:
            low, high = 0.0, 1.0
            # Thresholding changes the emitted history, so calibrate by running
            # the complete reference PELS state machine at every probe value.
            # We audit monotonicity over observed probes rather than assume it.
            for _ in range(12):
                mid = (low + high) * 0.5
                fraction = measure_active_edge_fraction(
                    graph, model, initial, mid, calibration_steps
                )
                observations.append({"theta": mid, "active_edge_fraction": fraction})
                if fraction > rate:
                    low = mid
                else:
                    high = mid
            # Select a threshold that was actually measured, not the untested
            # midpoint between the final bracket values.
            selected = min(
                observations,
                key=lambda row: abs(row["active_edge_fraction"] - rate),
            )
            threshold = selected["theta"]
        ordered = sorted(observations, key=lambda row: row["theta"])
        monotonic = all(
            right["active_edge_fraction"] <= left["active_edge_fraction"] + 1e-12
            for left, right in zip(ordered, ordered[1:])
        )
        thresholds[str(rate)] = float(threshold)
        diagnostics[str(rate)] = {
            "selected_calibration_active_edge_fraction": selected["active_edge_fraction"]
            if rate < 1.0 else observations[0]["active_edge_fraction"],
            "selected_calibration_abs_target_error": abs(
                (selected["active_edge_fraction"] if rate < 1.0
                 else observations[0]["active_edge_fraction"]) - rate
            ),
            "sampled_activity_nonincreasing_with_threshold": monotonic,
            "sampled_thresholds": ordered,
        }
    return thresholds, diagnostics


def state_error(candidate, exact) -> dict[str, float]:
    errors = []
    for field in ("state", "dendritic_state", "adaptation_state"):
        error = getattr(candidate, field) - getattr(exact, field)
        errors.append((field, error))
    return {
        f"{field}_{metric}": value
        for field, error in errors
        for metric, value in (
            ("mae", float(error.abs().mean())),
            ("rmse", float(error.square().mean().sqrt())),
            ("max_abs", float(error.abs().max())),
        )
    }


@torch.inference_mode()
def profile_activity(graph, model, initial, theta: float, steps: int, warmup: int) -> dict[str, float]:
    runtime = DendriticPELSRuntime(
        graph, model, initial.clone(), theta=theta, propagation="matrix"
    )
    active_edges = 0
    active_neurons = 0
    total_edges = steps * graph.n_edges * initial.shape[0]
    total_neurons = steps * graph.n_neurons * initial.shape[0]
    for tick in range(warmup + steps):
        drive, dendritic = drive_at(tick, initial.shape[0], graph.n_neurons, initial.device)
        _, stats = runtime.step(drive, dendritic_drive=dendritic, collect_stats=True)
        if tick >= warmup:
            active_edges += stats.active_edges
            active_neurons += stats.active_neurons
    return {
        "active_edge_fraction": active_edges / max(total_edges, 1),
        "active_neuron_fraction": active_neurons / max(total_neurons, 1),
    }


@torch.inference_mode()
def trajectory_probe(graph, model, initial, theta: float, steps: int) -> dict[str, float]:
    exact = DendriticMatrixRuntime(graph, model, initial.clone())
    candidate = DendriticPELSRuntime(
        graph, model, initial.clone(), theta=theta, propagation="matrix"
    )
    maxima = {
        f"{field}_{metric}": 0.0
        for field in ("state", "dendritic_state", "adaptation_state")
        for metric in ("mae", "rmse", "max_abs")
    }
    for tick in range(steps):
        drive, dendritic = drive_at(tick, initial.shape[0], graph.n_neurons, initial.device)
        exact.step(drive, dendritic_drive=dendritic)
        candidate.step(drive, dendritic_drive=dendritic)
        row = state_error(candidate, exact)
        for key, value in row.items():
            maxima[key] = max(maxima[key], value)
    return maxima


def timed_runtime(runtime, inputs: tuple[torch.Tensor, torch.Tensor], steps: int, warmup: int) -> float:
    soma, dendritic = inputs
    with torch.inference_mode():
        for tick in range(warmup):
            runtime.step(soma[tick], dendritic_drive=dendritic[tick])
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for tick in range(warmup, warmup + steps):
            runtime.step(soma[tick], dendritic_drive=dendritic[tick])
        end_event.record()
        end_event.synchronize()
    return start_event.elapsed_time(end_event) / steps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neurons", type=int, default=4096)
    parser.add_argument("--edges", type=int, default=65536)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--calibration-steps", type=int, default=64)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rates", default="0.01,0.05,0.1,0.2,0.5,1.0")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output", type=Path, default=Path("runs/mainline/activity-rate-sweep.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the deployed activity-rate study")
    if min(args.neurons, args.edges, args.batch, args.calibration_steps, args.steps, args.warmup, args.repeats) <= 0:
        parser.error("sizes and repeats must be positive")
    rates = [float(value) for value in args.rates.split(",")]
    if any(not 0 < value <= 1 for value in rates):
        parser.error("rates must lie in (0, 1]")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    graph = random_topology(args.neurons, args.edges, device=device, seed=args.seed, weight_scale=0.15)
    model = make_model(args.neurons, device)
    initial = torch.full((args.batch, args.neurons), 0.25, device=device)
    thresholds, calibration = calibrate_thresholds(
        graph, model, initial, args.calibration_steps, rates
    )
    extension = load_native_extension()
    generated_inputs = [
        drive_at(tick, args.batch, args.neurons, device)
        for tick in range(args.warmup + args.steps)
    ]
    timing_inputs = tuple(
        torch.stack([row[axis] for row in generated_inputs]) for axis in (0, 1)
    )
    rows = []
    order = list(range(len(rates)))
    rng = random.Random(19)
    timing_orders = {}
    for rate in rates:
        schedule = [["matrix", "pels"], ["pels", "matrix"]] * (args.repeats // 2)
        if args.repeats % 2:
            schedule.append(["matrix", "pels"] if rng.random() < 0.5 else ["pels", "matrix"])
        rng.shuffle(schedule)
        timing_orders[str(rate)] = schedule
    for repeat in range(args.repeats):
        rng.shuffle(order)
        for index in order:
            rate = rates[index]
            theta = thresholds[str(rate)]
            timing_order = timing_orders[str(rate)][repeat]
            times = {}
            for path in timing_order:
                if path == "matrix":
                    runtime = NativeDendriticMatrixRuntime(
                        graph, model, initial.clone(), extension=extension
                    )
                else:
                    runtime = NativeDendriticPELSRuntime(
                        graph, model, initial.clone(), theta=theta, extension=extension
                    )
                times[path] = timed_runtime(
                    runtime, timing_inputs, args.steps, args.warmup
                )
            profile = profile_activity(graph, model, initial, theta, args.steps, args.warmup)
            errors = trajectory_probe(graph, model, initial, theta, args.steps)
            rows.append({
                "repeat": repeat,
                "target_active_edge_fraction": rate,
                "theta": theta,
                "calibration": calibration[str(rate)],
                "profile": profile,
                "trajectory_error_vs_exact_matrix": errors,
                "timing_order": timing_order,
                "native_matrix_ms_per_tick": times["matrix"],
                "native_pels_ms_per_tick": times["pels"],
                "native_pels_speedup_vs_native_matrix": times["matrix"] / times["pels"],
            })
            print(json.dumps(rows[-1]), flush=True)
    grouped = {}
    for rate in rates:
        selected = [row for row in rows if row["target_active_edge_fraction"] == rate]
        grouped[str(rate)] = {
            "theta": selected[0]["theta"],
            "calibration_active_edge_fraction": selected[0]["calibration"]["selected_calibration_active_edge_fraction"],
            "calibration_abs_target_error": selected[0]["calibration"]["selected_calibration_abs_target_error"],
            "sampled_activity_nonincreasing_with_threshold": all(
                row["calibration"]["sampled_activity_nonincreasing_with_threshold"]
                for row in selected
            ),
            "actual_active_edge_fraction_mean": statistics.mean(row["profile"]["active_edge_fraction"] for row in selected),
            "speedup_median": statistics.median(row["native_pels_speedup_vs_native_matrix"] for row in selected),
            "pels_ms_per_tick_median": statistics.median(row["native_pels_ms_per_tick"] for row in selected),
            "matrix_ms_per_tick_median": statistics.median(row["native_matrix_ms_per_tick"] for row in selected),
            "max_state_rmse": max(row["trajectory_error_vs_exact_matrix"]["state_rmse"] for row in selected),
            "max_state_abs": max(row["trajectory_error_vs_exact_matrix"]["state_max_abs"] for row in selected),
        }
    root = Path(__file__).resolve().parents[1]
    tracked = (
        "benchmarks/activity_rate_sweep.py",
        "src/neurosim_gpu/compartmental.py",
        "src/neurosim_gpu/native_compartmental.py",
        "src/neurosim_gpu/runtime.py",
        "csrc/compartmental.cu",
    )
    payload = {
        "environment": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "neurons": args.neurons,
            "candidate_edges": args.edges,
            "actual_edges": graph.n_edges,
            "batch": args.batch,
        },
        "protocol": {
            "seed": args.seed,
            "calibration_steps": args.calibration_steps,
            "steps": args.steps,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "threshold_calibration": "binary search against reference PELS matrix active-edge fraction",
            "calibration_method": "12-step bisection; select the closest measured probe and record its activity",
            "calibration_note": "threshold changes emitted history; sampled probe monotonicity is reported but does not establish global monotonicity",
            "timing_pair_order": "balanced randomized matrix-first/PELS-first order per target rate",
            "speed_reference": "native fused matrix path on the same graph and inputs",
            "error_reference": "exact reference matrix path on the same graph and inputs",
            "error_metrics": "trajectory maxima over the measured ticks; not a formal bound",
        },
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in tracked},
        "thresholds": thresholds,
        "summary": grouped,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
