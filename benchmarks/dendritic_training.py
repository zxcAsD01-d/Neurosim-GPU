"""Controlled training study for the soma--dendrite--adaptation mainline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch

from neurosim_gpu import (
    DendriticDynamics,
    DendriticMatrixRuntime,
    DendriticTrainer,
    DendriticTrainingConfig,
    Dynamics,
    random_topology,
)


def make_model(n: int, device: torch.device, teacher: bool) -> DendriticDynamics:
    dtype = torch.float64 if device.type == "cpu" else torch.float32
    soma = Dynamics(
        torch.full((n,), 0.68 if teacher else 0.72, device=device, dtype=dtype),
        torch.full((n,), 0.78 if teacher else 0.80, device=device, dtype=dtype),
    )
    return DendriticDynamics.from_time_constants(
        soma,
        dt=1.0,
        tau_dendrite=3.0 if teacher else 4.0,
        tau_adaptation=28.0 if teacher else 20.0,
        coupling=0.62 if teacher else 0.50,
        adaptation_strength=0.26 if teacher else 0.20,
    )


def make_inputs(
    steps: int,
    batch: int,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    phase: float = 0.0,
):
    t = torch.arange(steps, device=device, dtype=dtype).view(steps, 1, 1)
    i = torch.arange(n, device=device, dtype=dtype).view(1, 1, n)
    b = torch.arange(batch, device=device, dtype=dtype).view(1, batch, 1)
    drive = 0.16 + 0.04 * torch.sin(0.17 * t + 0.03 * i + 0.11 * b + phase)
    dendritic_drive = 0.05 * torch.sin(0.11 * t + 0.05 * i + phase * 0.7)
    return drive, dendritic_drive


@torch.no_grad()
def rollout(graph, model, initial, drive, dendritic_drive):
    runtime = DendriticMatrixRuntime(graph, model, initial.clone())
    states, dendrites, adaptations = [], [], []
    for tick in range(drive.shape[0]):
        states.append(runtime.step(drive[tick], dendritic_drive=dendritic_drive[tick]))
        dendrites.append(runtime.dendritic_state.clone())
        adaptations.append(runtime.adaptation_state.clone())
    return torch.stack(states), torch.stack(dendrites), torch.stack(adaptations)


def scalar(value: torch.Tensor) -> float:
    return float(value.detach().cpu())


def train_variant(
    name,
    seed,
    graph,
    initial,
    drive,
    dendritic_drive,
    targets,
    eval_drive,
    eval_dendritic_drive,
    eval_targets,
    config,
    epochs,
):
    model = make_model(graph.n_neurons, initial.device, teacher=False)
    trainer = DendriticTrainer(graph, model, initial, config)
    with torch.no_grad():
        before = trainer.rollout(drive, dendritic_drive, steps=drive.shape[0])
        before_terms = trainer.loss(*before, targets)
    history = trainer.fit(drive, targets, dendritic_drive, epochs=epochs)
    with torch.no_grad():
        after = trainer.rollout(drive, dendritic_drive, steps=drive.shape[0])
        after_terms = trainer.loss(*after, targets)
        evaluation = trainer.rollout(
            eval_drive, eval_dendritic_drive, steps=eval_drive.shape[0]
        )
        eval_terms = trainer.loss(*evaluation, eval_targets)
        learned = trainer.constrained_dynamics()
    return {
        "name": name,
        "seed": seed,
        "config": {
            "train_dynamics": config.train_dynamics,
            "optimizer": config.optimizer,
            "learning_rate": config.learning_rate,
            "target_rate": config.target_rate,
        },
        "before": {key: scalar(value) for key, value in before_terms.items()},
        "after": {key: scalar(value) for key, value in after_terms.items()},
        "eval_after": {key: scalar(value) for key, value in eval_terms.items()},
        "phase_shifted_test_minus_train_task_mse": scalar(
            eval_terms["task"] - after_terms["task"]
        ),
        "history": history,
        "learned_parameter_means": {
            "alpha": scalar(learned.soma.alpha.mean()),
            "gain": scalar(learned.soma.gain.mean()),
            "dendrite_decay": scalar(learned.dendrite_decay.mean()),
            "adaptation_decay": scalar(learned.adaptation_decay.mean()),
            "coupling": scalar(learned.coupling.mean()),
            "adaptation_strength": scalar(learned.adaptation_strength.mean()),
        },
        "state_ranges": {
            "soma": [scalar(after[0].min()), scalar(after[0].max())],
            "dendrite": [scalar(after[1].min()), scalar(after[1].max())],
            "adaptation": [scalar(after[2].min()), scalar(after[2].max())],
            "all_finite": bool(all(torch.isfinite(value).all() for value in after)),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--neurons", type=int, default=64)
    parser.add_argument("--edges", type=int, default=512)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--seeds",
        default="17,23,31",
        help="comma-separated graph/training seeds; use one value for a smoke run",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/mainline/dendritic-training.json"))
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if min(args.neurons, args.batch, args.steps, args.epochs) <= 0 or args.edges < 0:
        parser.error("neurons, batch, steps and epochs must be positive; edges must be non-negative")
    device = torch.device(args.device)
    dtype = torch.float64 if device.type == "cpu" else torch.float32
    try:
        seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    except ValueError as error:
        parser.error(f"invalid --seeds: {error}")
    if not seeds:
        parser.error("--seeds must contain at least one integer")
    if len(set(seeds)) != len(seeds):
        parser.error("--seeds must not contain duplicates; replicates need distinct seeds")
    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        graph = random_topology(
            args.neurons, args.edges, device=device, dtype=dtype,
            seed=seed, weight_scale=0.12,
        )
        initial = torch.zeros(args.batch, args.neurons, device=device, dtype=dtype)
        drive, dendritic_drive = make_inputs(
            args.steps, args.batch, args.neurons, device, dtype, phase=0.0
        )
        eval_drive, eval_dendritic_drive = make_inputs(
            args.steps, args.batch, args.neurons, device, dtype, phase=1.7
        )
        teacher = make_model(args.neurons, device, teacher=True)
        targets, _, _ = rollout(graph, teacher, initial, drive, dendritic_drive)
        eval_targets, _, _ = rollout(
            graph, teacher, initial, eval_drive, eval_dendritic_drive
        )
        config_base = dict(
            learning_rate=0.02 if device.type == "cpu" else 0.01,
            target_rate=float(targets.mean()),
            homeostatic_loss_weight=0.02,
            adaptation_smoothness_weight=0.01,
            dendritic_smoothness_weight=0.005,
            gradient_clip_norm=2.0,
            weight_l2=1e-5,
        )
        results.extend([
            train_variant(
                "synapse_only", seed, graph, initial, drive, dendritic_drive, targets,
                eval_drive, eval_dendritic_drive, eval_targets,
                DendriticTrainingConfig(train_dynamics=False, **config_base), args.epochs,
            ),
            train_variant(
                "joint_synapse_and_dynamics", seed, graph, initial, drive, dendritic_drive, targets,
                eval_drive, eval_dendritic_drive, eval_targets,
                DendriticTrainingConfig(train_dynamics=True, **config_base), args.epochs,
            ),
        ])
    root = Path(__file__).resolve().parents[1]
    tracked = (
        "src/neurosim_gpu/training.py",
        "src/neurosim_gpu/compartmental.py",
        "src/neurosim_gpu/runtime.py",
        "benchmarks/dendritic_training.py",
    )
    payload = {
        "protocol": {
            "seeds": seeds,
            "device": str(device),
            "torch": torch.__version__,
            "neurons": args.neurons,
            "candidate_edges": args.edges,
            "actual_edges": graph.n_edges,
            "batch": args.batch,
            "steps": args.steps,
            "epochs": args.epochs,
            "train_phase": 0.0,
            "evaluation_phase": 1.7,
            "evaluation_protocol": "phase-shifted deterministic input schedule; same graph and teacher parameters",
            "evaluation_phase_shift": 1.7,
            "evaluation_is_independent_biological_data": False,
            "objective": "teacher trajectory MSE plus homeostatic and state-smoothness regularizers",
            "teacher_is_same_model_family": True,
            "teacher_is_biologically_fitted": False,
        },
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in tracked},
        "replicates": len(seeds),
        "runs": results,
    }
    aggregates = {}
    for name in ("synapse_only", "joint_synapse_and_dynamics"):
        rows = [row for row in results if row["name"] == name]
        aggregates[name] = {}
        for split, field in (("train_after", "after"), ("heldout_after", "eval_after")):
            for metric in ("total", "task", "mean_rate"):
                values = [row[field][metric] for row in rows]
                aggregates[name][f"{split}_{metric}_mean"] = statistics.mean(values)
                aggregates[name][f"{split}_{metric}_std"] = statistics.pstdev(values) if len(values) > 1 else 0.0
        deltas = [row["phase_shifted_test_minus_train_task_mse"] for row in rows]
        aggregates[name]["phase_shifted_test_minus_train_task_mse_mean"] = statistics.mean(deltas)
        aggregates[name]["phase_shifted_test_minus_train_task_mse_std"] = statistics.pstdev(deltas) if len(deltas) > 1 else 0.0
    payload["aggregates"] = aggregates
    fixed_by_seed = {
        row["seed"]: row for row in results if row["name"] == "synapse_only"
    }
    joint_by_seed = {
        row["seed"]: row for row in results
        if row["name"] == "joint_synapse_and_dynamics"
    }
    matched_seeds = sorted(set(fixed_by_seed) & set(joint_by_seed))
    relative_reductions = [
        1.0 - joint_by_seed[seed]["eval_after"]["task"]
        / fixed_by_seed[seed]["eval_after"]["task"]
        for seed in matched_seeds
    ]
    payload["paired_phase_shifted_test"] = {
        "matched_seeds": matched_seeds,
        "joint_lower_mse_seed_count": sum(value > 0 for value in relative_reductions),
        "joint_relative_task_mse_reduction_mean": statistics.mean(relative_reductions),
        "joint_relative_task_mse_reduction_std": (
            statistics.pstdev(relative_reductions) if len(relative_reductions) > 1 else 0.0
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for result in results:
        print(json.dumps({
            "run": result["name"],
            "seed": result["seed"],
            "before_total": result["before"]["total"],
            "after_total": result["after"]["total"],
            "after_task": result["after"]["task"],
            "eval_after_task": result["eval_after"]["task"],
            "phase_shifted_test_minus_train_task_mse": result[
                "phase_shifted_test_minus_train_task_mse"
            ],
            "after_mean_rate": result["after"]["mean_rate"],
        }))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
