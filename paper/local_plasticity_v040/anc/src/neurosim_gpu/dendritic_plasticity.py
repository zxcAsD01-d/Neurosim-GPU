"""Causal local plasticity for the soma--dendrite--adaptation simulator.

This dimensionless rate surrogate reuses the regional chemistry and bounded
three-factor rule. It does not approximate backpropagation or implement STDP,
membrane voltage, calcium or a measured biological eligibility window.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .compartmental import DendriticDynamics, _CompartmentState
from .neurochem import DopamineMatrixRuntime, DopaminePlasticityConfig, DopamineStepStats
from .runtime import _validate_emission_threshold
from .topology import SparseTopology


@dataclass(frozen=True)
class DendriticPlasticityConfig(DopaminePlasticityConfig):
    """Select a local postsynaptic factor without adding a target loss.

    ``coincidence`` multiplies soma activity by positive local dendritic
    activity. This is an explicit hypothesis ablation, not a calcium model.
    The other plasticity and chemistry fields retain their existing semantics.
    """

    postsynaptic_factor: Literal["soma", "dendrite", "coincidence"] = "soma"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.postsynaptic_factor not in ("soma", "dendrite", "coincidence"):
            raise ValueError("postsynaptic_factor must be soma, dendrite or coincidence")


class DendriticDopamineMatrixRuntime(_CompartmentState, DopamineMatrixRuntime):
    """Three neural states, regional chemistry and online local learning.

    W_t/C_t advance all three neural states; that transition updates
    eligibility; the supplied outcome then advances chemistry and W_(t+1).
    Exact shared online plasticity requires B=1. Execution is reference CSR
    in the supplied FP32/FP64 dtype on CPU or CUDA; no native kernel is selected.
    Full-edge eligibility costs O(BM), including when emissions are sparse.
    """

    def __init__(
        self, topology: SparseTopology, dynamics: DendriticDynamics,
        initial_state: torch.Tensor, *,
        config: DendriticPlasticityConfig | None = None, **chemistry_kwargs,
    ) -> None:
        resolved = config or DendriticPlasticityConfig()
        if not isinstance(resolved, DendriticPlasticityConfig):
            raise ValueError("config must be a DendriticPlasticityConfig")
        self._init_precision(initial_state, "fp32")
        self._init_compartments(topology, dynamics, initial_state)
        super().__init__(topology, dynamics.soma, initial_state,
                         config=resolved, **chemistry_kwargs)

    def _validated_drive(self, value, name):
        result = torch.as_tensor(value, dtype=self.state.dtype, device=self.state.device)
        try:
            shape = torch.broadcast_shapes(result.shape, self.state.shape)
        except RuntimeError as error:
            raise ValueError(f"{name} must broadcast to [batch, neurons]") from error
        if shape != self.state.shape:
            raise ValueError(f"{name} must broadcast to [batch, neurons]")
        if self.config.validate_inputs and not bool(torch.isfinite(result).all()):
            raise ValueError(f"{name} must be finite")
        return result

    def _neural_current(self):
        return self._propagate(self.state)

    def _emit_soma(self, next_state):
        pass

    def _resynchronize_weights(self):
        pass

    @torch.no_grad()
    def step(
        self, drive: torch.Tensor | float = 0.0, *,
        dendritic_drive: torch.Tensor | float = 0.0, rpe: torch.Tensor,
        source_release: torch.Tensor | None = None, collect_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, DopamineStepStats]:
        self._validate_step_inputs(rpe, source_release)
        drive = self._validated_drive(drive, "drive")
        dendritic_drive = self._validated_drive(dendritic_drive, "dendritic_drive")
        model = self.compartment_dynamics
        previous = self.state
        current = self._neural_current()
        dendrite = (model.dendrite_decay * self.dendritic_state
                    + (1 - model.dendrite_decay) * torch.tanh(current + dendritic_drive))
        combined = ((1 - model.coupling) * current + model.coupling * dendrite
                    - model.adaptation_strength * self.adaptation_state)
        soma = model.soma.advance_modulated(
            previous, combined, drive, drive_shift=self._drive_shift, gain_scale=self._gain_scale)
        adaptation = (model.adaptation_decay * self.adaptation_state
                      + (1 - model.adaptation_decay) * soma)
        self._emit_soma(soma)
        post_factor = soma
        if self.config.postsynaptic_factor == "dendrite":
            post_factor = dendrite.clamp(0, 1)
        elif self.config.postsynaptic_factor == "coincidence":
            post_factor = soma * dendrite.clamp(0, 1)
        self._update_eligibility(previous, post_factor)
        concentration, signals, delta, plasticity, chemistry = (
            self._advance_chemistry_and_weights(rpe, source_release))
        self._resynchronize_weights()
        self.state, self.dendritic_state, self.adaptation_state = soma, dendrite, adaptation
        self.concentration, self.current_signals = concentration, signals
        if chemistry and self.config.refresh_receptors:
            self._drive_shift, self._gain_scale = self._modulation(signals)
        self._tick += 1
        if not collect_stats:
            return self.state
        return self.state, self._step_stats(concentration, signals, delta, plasticity, chemistry)


class DendriticDopaminePELSRuntime(DendriticDopamineMatrixRuntime):
    """Reference persistent delta propagation with exact plasticity refresh.

    The emitter advances every tick; weight changes rebuild W @ emitted_soma
    even when no soma emitted. This route uses CSR for deltas and makes no
    sparse-event performance claim. Positive theta is approximate, theta=0
    is a finite-precision equivalence control.
    """

    def __init__(self, *args, theta: float | torch.Tensor, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.theta = _validate_emission_threshold(
            torch.as_tensor(theta, dtype=self.state.dtype, device=self.state.device), self.topology)
        self.emitted_state = self.state.clone()
        self.persistent_current = self._propagate(self.emitted_state).contiguous()
        self._weight_version = self.topology.weight_version

    def _neural_current(self):
        self._resynchronize_weights()
        return self.persistent_current

    def _emit_soma(self, next_state):
        residual = next_state - self.emitted_state
        delta = torch.where(residual.abs() >= self.theta, residual, torch.zeros_like(residual))
        self.persistent_current = (self.persistent_current + self._propagate(delta)).contiguous()
        self.emitted_state = self.emitted_state + delta

    def _resynchronize_weights(self):
        if self._weight_version != self.topology.weight_version:
            self.persistent_current = self._propagate(self.emitted_state).contiguous()
            self._weight_version = self.topology.weight_version
