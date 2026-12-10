"""Experimental two-compartment adaptive LIF with explicit physical units.

Voltage mV, time ms, capacitance pF, conductance nS, current pA. This is a
reduced circuit model, not fitted morphology or an ion-channel simulation.
Implicit voltage/adaptation integration is first order; synaptic decay is
exact. Threshold crossing/reset occurs only at tick endpoints.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math

import torch

from .topology import SparseTopology


@dataclass(frozen=True)
class ConductanceParameters:
    soma_capacitance_pF: torch.Tensor
    dendrite_capacitance_pF: torch.Tensor
    soma_leak_nS: torch.Tensor
    dendrite_leak_nS: torch.Tensor
    coupling_nS: torch.Tensor
    soma_rest_mV: torch.Tensor
    dendrite_rest_mV: torch.Tensor
    threshold_mV: torch.Tensor
    reset_mV: torch.Tensor
    adaptation_coupling_nS: torch.Tensor
    adaptation_jump_pA: torch.Tensor
    adaptation_tau_ms: torch.Tensor
    excitatory_reversal_mV: torch.Tensor
    inhibitory_reversal_mV: torch.Tensor
    excitatory_tau_ms: torch.Tensor
    inhibitory_tau_ms: torch.Tensor

    def __post_init__(self):
        reference = self.soma_capacitance_pF
        if reference.ndim != 1 or not reference.is_floating_point() or reference.numel() == 0:
            raise ValueError("parameters require nonempty floating [N] vectors")
        for field in fields(self):
            value = getattr(self, field.name)
            if value.shape != reference.shape or value.device != reference.device or value.dtype != reference.dtype:
                raise ValueError(f"{field.name} must match parameter shape/device/dtype")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{field.name} must be finite")
            if field.name.endswith(("_pF", "_tau_ms")) and bool((value <= 0).any()):
                raise ValueError(f"{field.name} must be positive")
            if field.name.endswith(("_nS", "_pA")) and bool((value < 0).any()):
                raise ValueError(f"{field.name} must be nonnegative")
        if bool((self.reset_mV >= self.threshold_mV).any()):
            raise ValueError("reset_mV must be below threshold_mV")
        if bool((self.excitatory_reversal_mV <= self.inhibitory_reversal_mV).any()):
            raise ValueError("excitatory reversal must exceed inhibitory reversal")

    @classmethod
    def homogeneous(cls, neurons, *, device="cpu", dtype=torch.float64, **overrides):
        defaults = dict(soma_capacitance_pF=200., dendrite_capacitance_pF=200.,
            soma_leak_nS=10., dendrite_leak_nS=10., coupling_nS=5.,
            soma_rest_mV=-65., dendrite_rest_mV=-65., threshold_mV=-50., reset_mV=-65.,
            adaptation_coupling_nS=2., adaptation_jump_pA=40., adaptation_tau_ms=100.,
            excitatory_reversal_mV=0., inhibitory_reversal_mV=-80.,
            excitatory_tau_ms=5., inhibitory_tau_ms=10.)
        unknown = set(overrides) - set(defaults)
        if unknown:
            raise ValueError(f"unknown parameters: {sorted(unknown)}")
        defaults.update(overrides)
        if not isinstance(neurons, int) or neurons <= 0:
            raise ValueError("neurons must be a positive integer")
        return cls(**{name: torch.full((neurons,), float(value), device=device, dtype=dtype)
                      for name, value in defaults.items()})


@dataclass(frozen=True)
class ConductanceState:
    soma_mV: torch.Tensor
    dendrite_mV: torch.Tensor
    adaptation_pA: torch.Tensor
    excitatory_nS: torch.Tensor
    inhibitory_nS: torch.Tensor
    spikes: torch.Tensor


class ConductanceLIFRuntime:
    """Sparse fixed-weight reference simulator; one soma and passive dendrite.

    A signed edge magnitude is a conductance jump in nS: positive=excitatory,
    negative=inhibitory. All outgoing nonzero edges must have one source sign.
    Spikes from the previous tick enter dendritic conductance at this tick's
    left boundary. External conductance jumps use that same boundary. Actual
    spike booleans are separate from all rate-model/PELS emission decisions.

    Average exponential conductances over a tick feed a backward-Euler solve
    of coupled voltages and adaptation. Reset/jump applies at the right
    endpoint, at most one spike per neuron/tick, no absolute refractory clamp.
    The fixed-tick spike schedule must be checked by dt refinement.
    """

    def __init__(self, topology: SparseTopology, parameters: ConductanceParameters, *,
                 dt_ms: float, batch: int = 1, validate_inputs: bool = True,
                 initial_state: ConductanceState | None = None):
        if not math.isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        if not isinstance(batch, int) or batch <= 0:
            raise ValueError("batch must be a positive integer")
        ref = parameters.soma_capacitance_pF
        if (topology.n_neurons != ref.numel() or topology.weight.dtype != ref.dtype
                or topology.weight.device != ref.device or not bool(torch.isfinite(topology.weight).all())):
            raise ValueError("topology and parameters must have matching finite dtype/device/count")
        src = topology.src.long()
        n = topology.n_neurons
        positive = torch.zeros(n, dtype=torch.long, device=ref.device).index_add_(0, src, (topology.weight > 0).long())
        negative = torch.zeros_like(positive).index_add_(0, src, (topology.weight < 0).long())
        if bool(((positive > 0) & (negative > 0)).any()):
            raise ValueError("outgoing nonzero edges must preserve each source's sign")
        self.topology, self.parameters, self.dt_ms = topology, parameters, float(dt_ms)
        self.validate_inputs, self.batch, self.tick = bool(validate_inputs), batch, 0
        self._weight_version = topology.weight_version
        self._weight_tensor_versions = (topology.weight._version, topology.in_weight._version)
        self._excitatory = self._matrix(topology.in_weight.clamp_min(0))
        self._inhibitory = self._matrix((-topology.in_weight).clamp_min(0))
        self._re = torch.exp(-dt_ms / parameters.excitatory_tau_ms)
        self._ri = torch.exp(-dt_ms / parameters.inhibitory_tau_ms)
        self._mean_e = -torch.expm1(-dt_ms / parameters.excitatory_tau_ms) / (dt_ms / parameters.excitatory_tau_ms)
        self._mean_i = -torch.expm1(-dt_ms / parameters.inhibitory_tau_ms) / (dt_ms / parameters.inhibitory_tau_ms)
        zeros = torch.zeros((batch, n), device=ref.device, dtype=ref.dtype)
        state = initial_state or ConductanceState(
            parameters.soma_rest_mV.expand(batch, -1).clone(),
            parameters.dendrite_rest_mV.expand(batch, -1).clone(),
            zeros.clone(), zeros.clone(), zeros.clone(), torch.zeros_like(zeros, dtype=torch.bool))
        self._validate_state(state)
        self.state = ConductanceState(**{f.name: getattr(state, f.name).detach().clone() for f in fields(state)})

    def _matrix(self, weights):
        graph = self.topology
        return torch.sparse_csr_tensor(graph.in_rowptr, graph.in_col, weights,
            size=(graph.n_neurons, graph.n_neurons), check_invariants=False)

    def _validate_state(self, state):
        ref = self.parameters.soma_capacitance_pF
        for f in fields(state):
            value = getattr(state, f.name)
            expected_dtype = torch.bool if f.name == "spikes" else ref.dtype
            if value.shape != (self.batch, ref.numel()) or value.dtype != expected_dtype or value.device != ref.device:
                raise ValueError(f"initial {f.name} must match [B,N] dtype/device")
            if f.name != "spikes" and not bool(torch.isfinite(value).all()):
                raise ValueError(f"initial {f.name} must be finite")
        if bool(((state.excitatory_nS < 0) | (state.inhibitory_nS < 0)).any()):
            raise ValueError("initial conductances must be nonnegative")
        if bool((state.soma_mV >= self.parameters.threshold_mV).any()):
            raise ValueError("initial soma voltage must be below threshold")

    def _input(self, value, name, nonnegative=False):
        ref = self.state.soma_mV
        result = torch.as_tensor(value, dtype=ref.dtype, device=ref.device)
        try:
            shape = torch.broadcast_shapes(result.shape, ref.shape)
        except RuntimeError as error:
            raise ValueError(f"{name} must broadcast to [B,N]") from error
        if shape != ref.shape:
            raise ValueError(f"{name} must broadcast to [B,N]")
        if self.validate_inputs and (not bool(torch.isfinite(result).all())
                or (nonnegative and bool((result < 0).any()))):
            raise ValueError(f"{name} must be finite" + (" and nonnegative" if nonnegative else ""))
        return result

    @torch.no_grad()
    def step(self, soma_current_pA=0., *, dendrite_current_pA=0.,
             excitatory_jump_nS=0., inhibitory_jump_nS=0.) -> ConductanceState:
        if (self.topology.weight_version != self._weight_version or
                (self.topology.weight._version, self.topology.in_weight._version) != self._weight_tensor_versions):
            raise ValueError("conductance topology is fixed; construct a new runtime after weight edits")
        current_s = self._input(soma_current_pA, "soma_current_pA")
        current_d = self._input(dendrite_current_pA, "dendrite_current_pA")
        jump_e = self._input(excitatory_jump_nS, "excitatory_jump_nS", True)
        jump_i = self._input(inhibitory_jump_nS, "inhibitory_jump_nS", True)
        state, p, dt = self.state, self.parameters, self.dt_ms
        sources = state.spikes.to(state.soma_mV.dtype).T
        ge = state.excitatory_nS + jump_e + torch.sparse.mm(self._excitatory, sources).T
        gi = state.inhibitory_nS + jump_i + torch.sparse.mm(self._inhibitory, sources).T
        mean_e, mean_i = ge * self._mean_e, gi * self._mean_i
        # Eliminate w_(t+dt) from the 3x3 implicit linear system.
        fraction = dt / (p.adaptation_tau_ms + dt)
        w_coefficient = fraction * p.adaptation_coupling_nS
        w_offset = (1 - fraction) * state.adaptation_pA - w_coefficient * p.soma_rest_mV
        diagonal_s = p.soma_capacitance_pF / dt + p.soma_leak_nS + p.coupling_nS + w_coefficient
        diagonal_d = p.dendrite_capacitance_pF / dt + p.dendrite_leak_nS + p.coupling_nS + mean_e + mean_i
        rhs_s = p.soma_capacitance_pF / dt * state.soma_mV + p.soma_leak_nS * p.soma_rest_mV + current_s - w_offset
        rhs_d = (p.dendrite_capacitance_pF / dt * state.dendrite_mV
                 + p.dendrite_leak_nS * p.dendrite_rest_mV + current_d
                 + mean_e * p.excitatory_reversal_mV + mean_i * p.inhibitory_reversal_mV)
        determinant = diagonal_s * diagonal_d - p.coupling_nS.square()
        soma = (rhs_s * diagonal_d + p.coupling_nS * rhs_d) / determinant
        dendrite = (rhs_d * diagonal_s + p.coupling_nS * rhs_s) / determinant
        adaptation = w_offset + w_coefficient * soma
        spikes = soma >= p.threshold_mV
        self.state = ConductanceState(
            torch.where(spikes, p.reset_mV, soma), dendrite,
            adaptation + spikes * p.adaptation_jump_pA, ge * self._re, gi * self._ri, spikes)
        self.tick += 1
        return self.state

    @property
    def time_ms(self):
        return self.tick * self.dt_ms
