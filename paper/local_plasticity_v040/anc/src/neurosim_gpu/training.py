"""Differentiable training utilities for the three-state dendritic core.

The training path deliberately stays on the compartmental simulation mainline.
It optimizes sparse synapses and, optionally, the soma/dendrite/adaptation
time constants through constrained re-parameterizations.  The objective can
combine a task trace with homeostatic and slow-state regularizers so that a
lower task loss does not silently erase the intended neural dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Literal

import torch
from torch import nn

from .compartmental import DendriticDynamics, DendriticMatrixRuntime
from .dynamics import Dynamics
from .topology import SparseTopology


OptimizerName = Literal["adamw", "sgd"]


def _inverse_sigmoid(value: torch.Tensor, eps: float) -> torch.Tensor:
    value = value.clamp(eps, 1.0 - eps)
    return torch.logit(value)


def _inverse_softplus(value: torch.Tensor, eps: float) -> torch.Tensor:
    value = value.clamp_min(eps)
    # Stable inverse: unlike log(expm1(x)), this does not overflow for large x.
    return value + torch.log(-torch.expm1(-value))


@dataclass(frozen=True)
class DendriticTrainingConfig:
    """Training protocol with explicit biological regularizers.

    ``target_rate`` is a dimensionless activity target for the soma.  It is a
    homeostatic prior, not a claim that the simulator is calibrated to a
    particular cell type or firing rate.
    """

    optimizer: OptimizerName = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    momentum: float = 0.9
    gradient_clip_norm: float | None = 1.0
    train_dynamics: bool = True
    parameter_epsilon: float = 1e-5
    weight_min: float = -1.0
    weight_max: float = 1.0
    preserve_weight_sign: bool = True
    target_rate: float = 0.1
    task_loss_weight: float = 1.0
    homeostatic_loss_weight: float = 0.02
    adaptation_smoothness_weight: float = 0.01
    dendritic_smoothness_weight: float = 0.005
    dendritic_loss_weight: float = 0.0
    adaptation_loss_weight: float = 0.0
    weight_l1: float = 0.0
    weight_l2: float = 1e-5

    def __post_init__(self) -> None:
        if self.optimizer not in ("adamw", "sgd"):
            raise ValueError("optimizer must be 'adamw' or 'sgd'")
        for name in ("learning_rate", "weight_decay", "momentum",
                     "parameter_epsilon", "weight_l1", "weight_l2",
                     "task_loss_weight", "homeostatic_loss_weight",
                     "adaptation_smoothness_weight",
                     "dendritic_smoothness_weight", "dendritic_loss_weight",
                     "adaptation_loss_weight"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum must lie in [0, 1)")
        if not 0 < self.parameter_epsilon < 0.5:
            raise ValueError("parameter_epsilon must lie in (0, 0.5)")
        if not math.isfinite(self.weight_min) or not math.isfinite(self.weight_max):
            raise ValueError("weight bounds must be finite")
        if self.weight_min > self.weight_max:
            raise ValueError("weight_min must not exceed weight_max")
        if not 0 <= self.target_rate <= 1:
            raise ValueError("target_rate must lie in [0, 1]")
        if self.gradient_clip_norm is not None and (
            not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0
        ):
            raise ValueError("gradient_clip_norm must be positive or None")


class DendriticTrainer:
    """Train a differentiable sparse three-state neural simulation.

    Inputs and targets use ``[T, B, N]``.  A scalar or ``[B, N]`` drive is
    accepted and broadcast for every tick.  Each call builds a fresh runtime
    while retaining the same trainable leaves, which makes truncated rollout
    training explicit and prevents stale runtime state from leaking between
    optimizer steps.
    """

    _DYNAMICS_FIELDS = (
        "alpha",
        "gain",
        "dendrite_decay",
        "adaptation_decay",
        "coupling",
        "adaptation_strength",
    )

    def __init__(
        self,
        topology: SparseTopology,
        dynamics: DendriticDynamics,
        initial_state: torch.Tensor,
        config: DendriticTrainingConfig | None = None,
    ) -> None:
        if initial_state.ndim != 2 or initial_state.shape[1] != topology.n_neurons:
            raise ValueError("initial_state must have shape [batch, n_neurons]")
        if initial_state.dtype not in (torch.float32, torch.float64):
            raise ValueError("training currently supports float32 and float64 states")
        if topology.weight.dtype != initial_state.dtype:
            raise ValueError("topology and initial_state must share a dtype")
        if topology.weight.device != initial_state.device:
            raise ValueError("topology and initial_state must share a device")
        if dynamics.soma.alpha.device != initial_state.device:
            raise ValueError("dynamics and initial_state must share a device")
        if dynamics.soma.alpha.dtype != initial_state.dtype:
            raise ValueError("dynamics and initial_state must share a dtype")

        self.topology = topology
        self.initial_state = initial_state.detach().clone()
        self.config = config or DendriticTrainingConfig()
        self._fixed_dynamics = DendriticDynamics(
            Dynamics(dynamics.soma.alpha.detach().clone(), dynamics.soma.gain.detach().clone()),
            dynamics.dendrite_decay.detach().clone(),
            dynamics.adaptation_decay.detach().clone(),
            dynamics.coupling.detach().clone(),
            dynamics.adaptation_strength.detach().clone(),
        )
        if self.config.preserve_weight_sign and not (
            self.config.weight_min <= 0 <= self.config.weight_max
        ):
            raise ValueError("sign-preserving weight bounds must include zero")
        eps = self.config.parameter_epsilon

        self.weight = nn.Parameter(topology.weight.detach().clone())
        self._initial_sign = torch.sign(self.weight.detach())
        self._in_order = topology.out_weight_index.argsort()

        self._raw: dict[str, nn.Parameter] = {}
        if self.config.train_dynamics:
            values = {
                "alpha": dynamics.soma.alpha.detach(),
                "gain": dynamics.soma.gain.detach(),
                "dendrite_decay": dynamics.dendrite_decay.detach(),
                "adaptation_decay": dynamics.adaptation_decay.detach(),
                "coupling": dynamics.coupling.detach(),
                "adaptation_strength": dynamics.adaptation_strength.detach(),
            }
            for name, value in values.items():
                if name in ("alpha", "dendrite_decay", "adaptation_decay", "coupling"):
                    raw = _inverse_sigmoid(value, eps)
                else:
                    raw = _inverse_softplus(value, eps)
                parameter = nn.Parameter(raw.clone())
                self._raw[name] = parameter
                setattr(self, f"raw_{name}", parameter)

        self.optimizer = self._make_optimizer()
        self.step_index = 0

    def _make_optimizer(self) -> torch.optim.Optimizer:
        parameters: Iterable[nn.Parameter] = [self.weight, *self._raw.values()]
        if self.config.optimizer == "sgd":
            return torch.optim.SGD(
                parameters,
                lr=self.config.learning_rate,
                momentum=self.config.momentum,
                weight_decay=self.config.weight_decay,
            )
        return torch.optim.AdamW(
            parameters,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    @property
    def parameters(self) -> tuple[nn.Parameter, ...]:
        return (self.weight, *self._raw.values())

    def constrained_dynamics(self) -> DendriticDynamics:
        """Return the current model with all biological bounds enforced."""
        if not self.config.train_dynamics:
            return self._fixed_dynamics
        eps = self.config.parameter_epsilon
        alpha = torch.sigmoid(self._raw["alpha"]) * (1.0 - eps)
        dendrite_decay = torch.sigmoid(self._raw["dendrite_decay"]) * (1.0 - eps)
        adaptation_decay = torch.sigmoid(self._raw["adaptation_decay"]) * (1.0 - eps)
        coupling = torch.sigmoid(self._raw["coupling"])
        gain = torch.nn.functional.softplus(self._raw["gain"])
        adaptation_strength = torch.nn.functional.softplus(
            self._raw["adaptation_strength"]
        )
        return DendriticDynamics(
            Dynamics(alpha, gain),
            dendrite_decay,
            adaptation_decay,
            coupling,
            adaptation_strength,
        )

    def _topology(self) -> SparseTopology:
        # The runtime consumes destination-major CSR values, while optimization
        # keeps one source-major leaf.  The fixed permutation preserves one
        # parameter per canonical edge without copying gradients into a second
        # optimizer-owned tensor.
        return SparseTopology(
            n_neurons=self.topology.n_neurons,
            src=self.topology.src,
            dst=self.topology.dst,
            weight=self.weight,
            out_rowptr=self.topology.out_rowptr,
            in_rowptr=self.topology.in_rowptr,
            in_col=self.topology.in_col,
            out_weight_index=self.topology.out_weight_index,
            in_weight=self.weight.index_select(0, self._in_order),
            weight_version=self.topology.weight_version,
        )

    @staticmethod
    def _as_sequence(value: torch.Tensor | float, steps: int, state: torch.Tensor) -> list[torch.Tensor | float]:
        if not isinstance(value, torch.Tensor):
            return [value] * steps
        if value.ndim == 0:
            return [value] * steps
        try:
            is_broadcast_field = torch.broadcast_shapes(value.shape, state.shape) == state.shape
        except RuntimeError:
            is_broadcast_field = False
        if is_broadcast_field and value.ndim <= 2:
            return [value] * steps
        if value.ndim == 3 and value.shape[0] == steps:
            return [value[t] for t in range(steps)]
        raise ValueError("sequence input must be scalar, [B,N], or [T,B,N]")

    def rollout(
        self,
        drive: torch.Tensor | float,
        dendritic_drive: torch.Tensor | float = 0.0,
        *,
        initial_state: torch.Tensor | None = None,
        steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a fresh differentiable rollout and return three state traces."""
        inferred_steps = drive.shape[0] if isinstance(drive, torch.Tensor) and drive.ndim >= 3 else 1
        if steps is None:
            steps = inferred_steps
        if steps <= 0:
            raise ValueError("steps must be positive")
        if isinstance(dendritic_drive, torch.Tensor) and dendritic_drive.ndim >= 3:
            if inferred_steps == 1 and steps == 1:
                steps = dendritic_drive.shape[0]
            elif dendritic_drive.shape[0] != steps:
                raise ValueError("drive and dendritic_drive sequence lengths differ")
        state0 = self.initial_state if initial_state is None else initial_state
        if state0.shape != self.initial_state.shape:
            raise ValueError("initial_state shape differs from trainer state")
        runtime = DendriticMatrixRuntime(
            self._topology(), self.constrained_dynamics(), state0
        )
        drives = self._as_sequence(drive, steps, state0)
        dendritic_drives = self._as_sequence(dendritic_drive, steps, state0)
        states: list[torch.Tensor] = []
        dendrites: list[torch.Tensor] = []
        adaptations: list[torch.Tensor] = []
        for current_drive, current_dendritic_drive in zip(drives, dendritic_drives):
            states.append(runtime.step(current_drive, dendritic_drive=current_dendritic_drive))
            dendrites.append(runtime.dendritic_state)
            adaptations.append(runtime.adaptation_state)
        return torch.stack(states), torch.stack(dendrites), torch.stack(adaptations)

    def loss(
        self,
        states: torch.Tensor,
        dendrites: torch.Tensor,
        adaptations: torch.Tensor,
        targets: torch.Tensor,
        *,
        dendritic_targets: torch.Tensor | None = None,
        adaptation_targets: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Fit soma traces and explicitly supplied optional state observations.

        Hidden-state loss weights default to zero. A positive weight requires
        an observed target; the trainer never invents latent observations.
        All targets are dimensionless model states, not membrane voltages.
        """
        if states.shape != targets.shape:
            raise ValueError("targets must have the same shape as simulated states")
        if states.device != targets.device or states.dtype != targets.dtype:
            raise ValueError("targets must match simulated state device and dtype")
        if not bool(torch.isfinite(targets).all()):
            raise ValueError("targets must be finite")
        task = torch.nn.functional.mse_loss(states, targets)
        mean_rate = states.mean(dim=(0, 1))
        homeostatic = (mean_rate - self.config.target_rate).square().mean()
        adaptation_smoothness = (adaptations[1:] - adaptations[:-1]).square().mean() if len(adaptations) > 1 else states.new_zeros(())
        dendritic_smoothness = (dendrites[1:] - dendrites[:-1]).square().mean() if len(dendrites) > 1 else states.new_zeros(())
        # An isolated cell has no synaptic parameters to regularize. Taking
        # mean() over its empty vector yields NaN even with coefficient zero.
        l1 = self.weight.abs().mean() if self.weight.numel() else states.new_zeros(())
        l2 = self.weight.square().mean() if self.weight.numel() else states.new_zeros(())

        def observed_loss(actual, target, weight, label):
            if target is None:
                if weight > 0:
                    raise ValueError(f"{label} required when its loss weight is positive")
                return states.new_zeros(())
            if target.shape != actual.shape:
                raise ValueError(f"{label} must have the same shape as its state trace")
            if target.device != actual.device or target.dtype != actual.dtype:
                raise ValueError(f"{label} must match state device and dtype")
            if not bool(torch.isfinite(target).all()):
                raise ValueError(f"{label} must be finite")
            return torch.nn.functional.mse_loss(actual, target)

        dendritic_task = observed_loss(
            dendrites, dendritic_targets, self.config.dendritic_loss_weight, "dendritic_targets"
        )
        adaptation_task = observed_loss(
            adaptations, adaptation_targets, self.config.adaptation_loss_weight, "adaptation_targets"
        )
        total = (
            self.config.task_loss_weight * task
            + self.config.homeostatic_loss_weight * homeostatic
            + self.config.adaptation_smoothness_weight * adaptation_smoothness
            + self.config.dendritic_smoothness_weight * dendritic_smoothness
            + self.config.weight_l1 * l1
            + self.config.weight_l2 * l2
            + self.config.dendritic_loss_weight * dendritic_task
            + self.config.adaptation_loss_weight * adaptation_task
        )
        return {
            "total": total,
            "task": task,
            "dendritic_task": dendritic_task,
            "adaptation_task": adaptation_task,
            "homeostatic": homeostatic,
            "adaptation_smoothness": adaptation_smoothness,
            "dendritic_smoothness": dendritic_smoothness,
            "weight_l1": l1,
            "weight_l2": l2,
            "mean_rate": mean_rate.mean(),
        }

    @torch.no_grad()
    def _project_weights(self) -> None:
        self.weight.clamp_(self.config.weight_min, self.config.weight_max)
        if self.config.preserve_weight_sign:
            nonzero = self._initial_sign != 0
            self.weight[nonzero] = (
                self.weight[nonzero].abs() * self._initial_sign[nonzero]
            )
            self.weight[~nonzero] = 0

    def train_step(
        self,
        drive: torch.Tensor | float,
        targets: torch.Tensor,
        dendritic_drive: torch.Tensor | float = 0.0,
        *,
        initial_state: torch.Tensor | None = None,
        dendritic_targets: torch.Tensor | None = None,
        adaptation_targets: torch.Tensor | None = None,
    ) -> dict[str, float]:
        self.optimizer.zero_grad(set_to_none=True)
        states, dendrites, adaptations = self.rollout(
            drive, dendritic_drive, initial_state=initial_state, steps=targets.shape[0]
        )
        terms = self.loss(
            states, dendrites, adaptations, targets,
            dendritic_targets=dendritic_targets, adaptation_targets=adaptation_targets,
        )
        if not bool(torch.isfinite(terms["total"])):
            raise FloatingPointError("non-finite training loss; optimizer was not updated")
        terms["total"].backward()
        if any(
            parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
            for parameter in self.parameters
        ):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("non-finite training gradient; optimizer was not updated")
        if self.config.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.parameters, self.config.gradient_clip_norm
            )
        self.optimizer.step()
        self._project_weights()
        self.step_index += 1
        return {name: float(value.detach()) for name, value in terms.items()}

    def fit(
        self,
        drive: torch.Tensor | float,
        targets: torch.Tensor,
        dendritic_drive: torch.Tensor | float = 0.0,
        *,
        epochs: int,
        dendritic_targets: torch.Tensor | None = None,
        adaptation_targets: torch.Tensor | None = None,
    ) -> list[dict[str, float]]:
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        return [
            self.train_step(
                drive, targets, dendritic_drive,
                dendritic_targets=dendritic_targets, adaptation_targets=adaptation_targets,
            )
            for _ in range(epochs)
        ]

