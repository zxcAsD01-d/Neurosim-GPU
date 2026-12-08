"""Controlled training study for the soma--dendrite--adaptation mainline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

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


def make_inputs(steps: int, batch: int, n: int, device: torch.device, dtype: torch.dtype):
    t = torch.arange(steps, device=device, dtype=dtype).view(steps, 1, 1)
    i = torch.arange(n, device=device, dtype=dtype).view(1, 1, n)
    b = torch.arange(batch, device=device, dtype=dtype).view(1, batch, 1)
    drive = 0.16 + 0.04 * torch.sin(0.17 * t + 0.03 * i + 0.11 * b)
    dendritic_drive = 0.05 * torch.sin(0.11 * t + 0.05 * i)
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


def train_variant(name, graph, initial, drive, dendritic_drive, targets, config, epochs):
    model = make_model(graph.n_neurons, initial.device, teacher=False)
    trainer = DendriticTrainer(graph, model, initial, config)
    with torch.no_grad():
        before = trainer.rollout(drive, dendritic_drive, steps=drive.shape[0])
        before_terms = trainer.loss(*before, targets)
    history = trainer.fit(drive, targets, dendritic_drive, epochs=epochs)
    with torch.no_grad():
        after = trainer.rollout(drive, dendritic_drive, steps=drive.shape[0])
        after_terms = trainer.loss(*after, targets)
        learned = trainer.constrained_dynamics()
    return {
        "name": name,
        "config": {
            "train_dynamics": config.train_dynamics,
            "optimizer": config.optimizer,
            "learning_rate": config.learning_rate,
            "target_rate": config.target_rate,
        },
        "before": {key: scalar(value) for key, value in before_terms.items()},
        "after": {key: scalar(value) for key, value in after_terms.items()},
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
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output", type=Path, default=Path("runs/mainline/dendritic-training.json"))
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if min(args.neurons, args.batch, args.steps, args.epochs) <= 0 or args.edges < 0:
        parser.error("neurons, batch, steps and epochs must be positive; edges must be non-negative")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.float64 if device.type == "cpu" else torch.float32
    graph = random_topology(args.neurons, args.edges, device=device, dtype=dtype, seed=args.seed, weight_scale=0.12)
    initial = torch.zeros(args.batch, args.neurons, device=device, dtype=dtype)
    drive, dendritic_drive = make_inputs(args.steps, args.batch, args.neurons, device, dtype)
    teacher = make_model(args.neurons, device, teacher=True)
    targets, _, _ = rollout(graph, teacher, initial, drive, dendritic_drive)
    config_base = dict(
        learning_rate=0.02 if device.type == "cpu" else 0.01,
        target_rate=float(targets.mean()),
        homeostatic_loss_weight=0.02,
        adaptation_smoothness_weight=0.01,
        dendritic_smoothness_weight=0.005,
        gradient_clip_norm=2.0,
        weight_l2=1e-5,
    )
    results = [
        train_variant(
            "synapse_only", graph, initial, drive, dendritic_drive, targets,
            DendriticTrainingConfig(train_dynamics=False, **config_base), args.epochs
        ),
        train_variant(
            "joint_synapse_and_dynamics", graph, initial, drive, dendritic_drive, targets,
            DendriticTrainingConfig(train_dynamics=True, **config_base), args.epochs
        ),
    ]
    root = Path(__file__).resolve().parents[1]
    tracked = (
        "src/neurosim_gpu/training.py",
        "src/neurosim_gpu/compartmental.py",
        "src/neurosim_gpu/runtime.py",
        "benchmarks/dendritic_training.py",
    )
    payload = {
        "protocol": {
            "seed": args.seed,
            "device": str(device),
            "torch": torch.__version__,
            "neurons": args.neurons,
            "candidate_edges": args.edges,
            "actual_edges": graph.n_edges,
            "batch": args.batch,
            "steps": args.steps,
            "epochs": args.epochs,
            "objective": "teacher trajectory MSE plus homeostatic and state-smoothness regularizers",
            "teacher_is_same_model_family": True,
            "teacher_is_biologically_fitted": False,
        },
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in tracked},
        "target_soma_mean": float(targets.mean()),
        "runs": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for result in results:
        print(json.dumps({
            "run": result["name"],
            "before_total": result["before"]["total"],
            "after_total": result["after"]["total"],
            "after_task": result["after"]["task"],
            "after_mean_rate": result["after"]["mean_rate"],
        }))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
