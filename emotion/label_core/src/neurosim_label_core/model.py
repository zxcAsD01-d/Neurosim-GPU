"""Original electrode/readout equations with explicit inference session state."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from neurosim_gpu import DendriticDynamics, DendriticMatrixRuntime, Dynamics, SparseTopology


class LabelCore(nn.Module):
    def __init__(self, n_neurons: int, inner_steps: int, dual_readout: bool,
                 edge_src: torch.Tensor, edge_dst: torch.Tensor):
        super().__init__()
        self.n_total = n_neurons
        self.n_in, self.n_int = n_neurons // 4, n_neurons // 2
        self.n_out = n_neurons - self.n_in - self.n_int
        self.inner_steps, self.dual_readout = inner_steps, dual_readout
        self.register_buffer("edge_src", edge_src.clone())
        self.register_buffer("edge_dst", edge_dst.clone())
        self.syn_weights = nn.Parameter(torch.zeros(edge_src.numel()))
        for name in ("soma_alpha_logit", "soma_gain_raw", "tau_d_log", "tau_a_log",
                     "coupling_logit", "adapt_raw", "phys_log_tau"):
            self.register_parameter(name, nn.Parameter(torch.zeros(n_neurons)))
        self.in_electrode_soma = nn.Linear(119, self.n_in)
        self.in_electrode_dend = nn.Linear(119, self.n_in)
        self.probe_norm = nn.LayerNorm(self.n_int * 3)
        self.probe_emo = nn.Linear(self.n_int * 3, 16)
        self.probe_mot = nn.Linear(self.n_int * 3, 16)
        self.probe_pol = nn.Linear(self.n_int * 3, 3)
        out_dim = self.n_out * (2 if dual_readout else 1)
        self.out_norm = nn.LayerNorm(out_dim)
        self.out_mot = nn.Linear(out_dim, 16)
        self.out_emo = nn.Linear(out_dim, 16)
        self.out_beh = nn.Linear(out_dim, 64)
        self.out_speak = nn.Linear(out_dim, 1)
        self.resting_bias_mot = nn.Parameter(torch.zeros(16))
        self.resting_bias_emo = nn.Parameter(torch.zeros(16))

    def _build_dynamics(self) -> DendriticDynamics:
        soma = Dynamics(torch.sigmoid(self.soma_alpha_logit).clamp(0.05, 0.98),
                        F.softplus(self.soma_gain_raw).clamp(0.2, 4.0))
        return DendriticDynamics.from_time_constants(
            soma, dt=1.0,
            tau_dendrite=self.tau_d_log.clamp(math.log(0.5), math.log(40.0)).exp(),
            tau_adaptation=self.tau_a_log.clamp(math.log(2.0), math.log(200.0)).exp(),
            coupling=torch.sigmoid(self.coupling_logit).clamp(0.05, 0.95),
            adaptation_strength=F.softplus(self.adapt_raw).clamp(0.0, 1.5),
        )

    def _readout(self, electrode: torch.Tensor, internal: torch.Tensor) -> dict[str, torch.Tensor]:
        on, pn = self.out_norm(electrode), self.probe_norm(internal)
        return {
            "mot_logits": self.out_mot(on) + self.resting_bias_mot,
            "emo_logits": self.out_emo(on) + self.resting_bias_emo,
            "beh_logits": self.out_beh(on),
            "speak_logit": self.out_speak(on).squeeze(-1),
            "probe_emo_logits": self.probe_emo(pn) + self.resting_bias_emo,
            "probe_mot_logits": self.probe_mot(pn) + self.resting_bias_mot,
            "probe_pol_logits": self.probe_pol(pn),
        }

    @torch.inference_mode()
    def new_session(self, batch_size: int = 1) -> LabelSession:
        return LabelSession(self, batch_size)

    @torch.inference_mode()
    def forward(self, features: torch.Tensor, dt_seconds: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run an independent sequence, resetting state on every call."""
        batch = features.shape[0] if features.ndim else 0
        return self.new_session(batch).run(features, dt_seconds)

    def forward_sequence(self, features: torch.Tensor, dt_seconds: torch.Tensor) -> dict[str, torch.Tensor]:
        return self(features, dt_seconds)


class LabelSession:
    """One conversation/batch; all three states survive between run/step calls."""

    def __init__(self, model: LabelCore, batch_size: int):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model, self.batch_size = model, batch_size
        self.device = model.syn_weights.device
        if model.syn_weights.dtype != torch.float32:
            raise ValueError("Inference requires FP32 parameters and state")
        self.reset()

    @torch.inference_mode()
    def reset(self) -> None:
        model = self.model
        topology = SparseTopology.from_edges(
            model.n_total, model.edge_src, model.edge_dst, model.syn_weights)
        initial = torch.full((self.batch_size, model.n_total), 0.1, device=self.device)
        self.runtime = DendriticMatrixRuntime(topology, model._build_dynamics(), initial)
        self.phys_tau = model.phys_log_tau.clamp(math.log(30.0), math.log(1209600.0)).exp().view(1, -1)
        self.zeros_rest = torch.zeros(self.batch_size, model.n_int + model.n_out, device=self.device)

    def _validate(self, features: torch.Tensor, dt_seconds: torch.Tensor) -> None:
        if features.ndim != 3 or features.shape[0] != self.batch_size or features.shape[-1] != 119:
            raise ValueError("features must have shape [batch_size, nonempty_time, 119]")
        if features.shape[1] == 0 or dt_seconds.shape != features.shape[:2]:
            raise ValueError("dt_seconds must match [batch_size, nonempty_time]")
        if features.device != self.device or dt_seconds.device != self.device:
            raise ValueError("Input tensors must be on the model device")
        if features.dtype != torch.float32 or dt_seconds.dtype != torch.float32:
            raise ValueError("Input tensors must use torch.float32")
        if not bool(torch.isfinite(features).all() and torch.isfinite(dt_seconds).all()):
            raise ValueError("Inputs must be finite")
        if bool((dt_seconds < 0).any()):
            raise ValueError("dt_seconds must be nonnegative")

    def _advance(self, features: torch.Tensor, dt_seconds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        model, runtime = self.model, self.runtime
        decay = torch.exp(-math.log(2.0) * dt_seconds / self.phys_tau)
        runtime.state = runtime.state * decay
        runtime.dendritic_state = runtime.dendritic_state * decay
        runtime.adaptation_state = runtime.adaptation_state * decay
        soma = torch.cat([model.in_electrode_soma(features), self.zeros_rest], dim=-1)
        dendrite = torch.cat([model.in_electrode_dend(features), self.zeros_rest], dim=-1)
        for tick in range(model.inner_steps):
            runtime.step(drive=soma if tick == 0 else 0.0,
                         dendritic_drive=dendrite if tick == 0 else 0.0)
        start = model.n_in + model.n_int
        electrode = runtime.state[:, start:]
        if model.dual_readout:
            electrode = torch.cat([electrode, runtime.dendritic_state[:, start:]], dim=-1)
        internal = torch.cat([runtime.state[:, model.n_in:start],
                              runtime.dendritic_state[:, model.n_in:start],
                              runtime.adaptation_state[:, model.n_in:start]], dim=-1)
        return electrode, internal

    @torch.inference_mode()
    def run(self, features: torch.Tensor, dt_seconds: torch.Tensor) -> dict[str, torch.Tensor]:
        """Consume only newly arrived events; dt is relative to the previous event."""
        self._validate(features, dt_seconds)
        electrodes, internals = [], []
        for index in range(features.shape[1]):
            electrode, internal = self._advance(features[:, index], dt_seconds[:, index:index + 1])
            electrodes.append(electrode)
            internals.append(internal)
        output = self.model._readout(torch.stack(electrodes, dim=1), torch.stack(internals, dim=1))
        if not all(bool(torch.isfinite(value).all()) for value in output.values()):
            raise FloatingPointError("Nonfinite model output; discard or reset this session")
        return output

    @torch.inference_mode()
    def step(self, features: torch.Tensor, dt_seconds: torch.Tensor) -> dict[str, torch.Tensor]:
        """Consume one [batch, 119] event and [batch] time interval."""
        if features.ndim != 2 or dt_seconds.ndim != 1:
            raise ValueError("step expects features [batch, 119] and dt_seconds [batch]")
        return {name: value[:, 0] for name, value in
                self.run(features.unsqueeze(1), dt_seconds.unsqueeze(1)).items()}


def probabilities(logits: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert each categorical head independently; speak uses a sigmoid."""
    return {name.replace("_logits", "_probs").replace("speak_logit", "speak_probability"):
            value.sigmoid() if name == "speak_logit" else value.softmax(dim=-1)
            for name, value in logits.items()}
