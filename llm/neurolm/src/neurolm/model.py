"""NeuroLM recurrent cortex and hippocampal delta-rule memory.

Equations and state_dict keys follow the original experiments. Coordinates are
metadata: migration currently does not alter forward connections.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .kernels import TritonNMDADendriticScan

VOCAB_SIZE = 16384
D_BUS = 1024
INIT_BANDS = 4
BAND_WIDTH = 512

class SpatialCorticalBand(nn.Module):
    """A 3D-positioned population of `n_neurons` NMDA 3-state dendritic neurons at depth z in (0, 50)."""

    def __init__(self, d_bus: int, n_neurons: int, z_center: float, zero_init_out: bool = False, seed: int = 42):
        super().__init__()
        self.d_bus = d_bus
        self.n_neurons = n_neurons
        self.z_init = z_center

        # 3D physical coordinates (x, y in [-2.25, 2.25], z around z_center in (1, 49))
        g = torch.Generator().manual_seed(seed)
        xy = (torch.rand((n_neurons, 2), generator=g) - 0.5) * 4.5
        z = torch.full((n_neurons, 1), z_center) + (torch.rand((n_neurons, 1), generator=g) - 0.5) * 3.0
        self.register_buffer("pos_3d", torch.cat([xy, z.clamp(1.0, 49.0)], dim=-1))  # [N, 3]
        self.register_buffer("pos_3d_init", self.pos_3d.clone())

        # Per-region independent RMSNorm (prevents global RMS dilution during zero-shock neurogenesis!)
        self.in_norm = nn.RMSNorm(d_bus)
        # Incoming synapses: plate bus -> [u_g, u_d, u_s] for this band's neurons
        self.in_3proj = nn.Linear(d_bus, n_neurons * 3, bias=False)
        # Outgoing synapses: dual-potential [s, d] -> plate bus (STRICTLY ZERO when spawned for 0% forgetting!)
        self.out_proj = nn.Linear(n_neurons * 2, d_bus, bias=False)
        if zero_init_out:
            nn.init.zeros_(self.out_proj.weight)
        else:
            nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(INIT_BANDS))

        # Heterogeneous multi-timescale NMDA dendritic neuron parameters (FP32)
        self.lam_d_logit = nn.Parameter(torch.linspace(-1.2, 3.2, n_neurons, dtype=torch.float32))
        self.lam_s_logit = nn.Parameter(torch.linspace(-1.5, 2.6, n_neurons, dtype=torch.float32))
        self.lam_a_logit = nn.Parameter(torch.linspace(0.6, 4.0, n_neurons, dtype=torch.float32))
        self.w_gd = nn.Parameter(torch.zeros(n_neurons, dtype=torch.float32))
        self.w_ds = nn.Parameter(torch.zeros(n_neurons, dtype=torch.float32))
        self.coup_logit = nn.Parameter(torch.zeros(n_neurons, dtype=torch.float32))
        self.beta_raw = nn.Parameter(torch.full((n_neurons,), -1.6, dtype=torch.float32))

        # Local intra-band lateral E/I synaptic mixing (purely local within this 3D population)
        self.lat_norm = nn.RMSNorm(d_bus)
        self.lat_in = nn.Linear(d_bus, n_neurons * 2, bias=False)
        self.lat_out = nn.Linear(n_neurons, d_bus, bias=False)
        if zero_init_out:
            nn.init.zeros_(self.lat_out.weight)
        else:
            nn.init.normal_(self.lat_out.weight, std=0.02 / math.sqrt(INIT_BANDS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_norm(x)
        ug, ud, us = self.in_3proj(h).chunk(3, dim=-1)
        s_out, d_out = TritonNMDADendriticScan.apply(
            ug, ud, us,
            torch.sigmoid(self.lam_d_logit),
            torch.sigmoid(self.lam_s_logit),
            torch.sigmoid(self.lam_a_logit),
            self.w_gd, self.w_ds,
            torch.sigmoid(self.coup_logit),
            F.softplus(self.beta_raw),
        )
        x = x + self.out_proj(torch.cat([s_out.to(x.dtype), d_out.to(x.dtype)], dim=-1))
        hl = self.lat_norm(x)
        g, v = self.lat_in(hl).chunk(2, dim=-1)
        x = x + self.lat_out(F.silu(g) * v)
        return x

    @torch.inference_mode()
    def step_o1(self, x_t: torch.Tensor, st: tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        s, d, a = st
        h = self.in_norm(x_t)
        ug, ud, us = self.in_3proj(h).chunk(3, dim=-1)
        lam_d, lam_s, lam_a = torch.sigmoid(self.lam_d_logit), torch.sigmoid(self.lam_s_logit), torch.sigmoid(self.lam_a_logit)
        coup, beta = torch.sigmoid(self.coup_logit), F.softplus(self.beta_raw)
        g = torch.sigmoid(ug.float() + self.w_gd * d)
        zd = torch.tanh(ud.float() + self.w_ds * s)
        d_new = lam_d * d + (1.0 - lam_d) * (g * zd)
        s_new = lam_s * s + (1.0 - lam_s) * F.silu(us.float() + coup * d_new - beta * a)
        a_new = lam_a * a + (1.0 - lam_a) * torch.sigmoid(s_new)
        x_out = x_t + self.out_proj(torch.cat([s_new.to(x_t.dtype), d_new.to(x_t.dtype)], dim=-1))
        gl, vl = self.lat_in(self.lat_norm(x_out)).chunk(2, dim=-1)
        x_out = x_out + self.lat_out(F.silu(gl) * vl)
        return x_out, (s_new, d_new, a_new)

    @torch.no_grad()
    def migrate_3d(self, lr_pos: float = 0.25) -> float:
        """Spatial migration: neurons with stronger input vs output synaptic pull drift toward z=0 or z=50!"""
        in_pull = self.in_3proj.weight.detach().float().view(3, self.n_neurons, self.d_bus).norm(dim=(0, 2))   # [N]
        out_pull = self.out_proj.weight.detach().float().view(self.d_bus, 2, self.n_neurons).norm(dim=(0, 1)) # [N]
        # Net z-force: stronger output pull drags neuron toward back plate (z=50); stronger input pull toward front (z=0)
        total_p = (in_pull + out_pull).clamp(min=1e-6)
        z_target = 50.0 * (out_pull / total_p)
        dz = (z_target - self.pos_3d[:, 2]).clamp(-2.0, 2.0) * lr_pos
        self.pos_3d[:, 2] = (self.pos_3d[:, 2] + dz).clamp(1.0, 49.0)
        return float(dz.abs().mean().item())


class SpatialNeurogenesisLM(nn.Module):
    """Pure-Neuron 3D Spatial Cortical LM supporting Zero-Shock Threshold-Triggered Neurogenesis."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_bus: int = D_BUS, init_bands: int = INIT_BANDS, band_width: int = BAND_WIDTH):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_bus = d_bus
        self.band_width = band_width

        # Front input plate (z=0) & Back output plate (z=50)
        self.in_embed = nn.Embedding(vocab_size, d_bus)
        nn.init.normal_(self.in_embed.weight, std=0.04)
        self.norm_out = nn.RMSNorm(d_bus)
        self.emit_neuron = nn.Linear(d_bus, 1)

        z_centers = np.linspace(8.0, 42.0, init_bands).tolist()
        self.bands = nn.ModuleList([
            SpatialCorticalBand(d_bus, band_width, zc, zero_init_out=False, seed=100 + i)
            for i, zc in enumerate(z_centers)
        ])

    @property
    def total_neurons(self) -> int:
        return sum(b.n_neurons for b in self.bands)

    def spawn_band_at_hotspot(self, hot_idx: int, device: str, seed: int) -> tuple[int, float]:
        """Zero-Shock 3D Spatial Neurogenesis: insert +512 new neurons right after overloaded band `hot_idx`!"""
        z_a = float(self.bands[hot_idx].pos_3d[:, 2].mean().item())
        z_b = float(self.bands[hot_idx + 1].pos_3d[:, 2].mean().item()) if hot_idx + 1 < len(self.bands) else 48.0
        z_new = 0.5 * (z_a + z_b)

        new_band = SpatialCorticalBand(self.d_bus, self.band_width, z_new, zero_init_out=True, seed=seed).to(device=device, dtype=torch.bfloat16)
        for pn in ("lam_d_logit", "lam_s_logit", "lam_a_logit", "w_gd", "w_ds", "coup_logit", "beta_raw"):
            getattr(new_band, pn).data = getattr(new_band, pn).data.float()

        insert_pos = hot_idx + 1
        bands_list = list(self.bands)
        bands_list.insert(insert_pos, new_band)
        self.bands = nn.ModuleList(bands_list)
        return insert_pos, round(z_new, 2)

    def forward_loss(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.in_embed(input_ids[:, :-1])
        for band in self.bands:
            x = band(x)
        h = self.norm_out(x)
        logits = F.linear(h, self.in_embed.weight)
        return F.cross_entropy(logits.float().reshape(-1, self.vocab_size), input_ids[:, 1:].reshape(-1))


def ca3_chunkwise_ltp(q, p, v, eta, lam, C: int = 64, initial_state: torch.Tensor | None = None):
    """Exact chunkwise WY Tensor-Core CA3 Hebbian Delta-Rule LTP.
    Uses the same recurrence as step_o1; finite-precision paths require numerical validation."""
    B, H, T, D = q.shape
    pad = (C - (T % C)) % C
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        p = F.pad(p, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        eta = F.pad(eta, (0, pad))
    T_pad = q.shape[2]
    NC = T_pad // C

    q = q.float().view(B, H, NC, C, D)
    p = p.float().view(B, H, NC, C, D)
    v = v.float().view(B, H, NC, C, D)
    eta = eta.float().view(B, H, NC, C)

    idx = torch.arange(C, device=q.device, dtype=torch.float32)
    log_lam = torch.log(lam.float().clamp(1e-5, 0.99999))
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    gamma_inc = torch.exp(log_lam.view(1, H, 1, 1, 1) * diff.clamp(min=0).view(1, 1, 1, C, C)) * (diff >= 0).float().view(1, 1, 1, C, C)
    gamma_str = gamma_inc * (diff > 0).float().view(1, 1, 1, C, C)
    pow_start = torch.exp(log_lam.view(1, H, 1, 1) * (idx + 1).view(1, 1, 1, C))
    pow_to_end = torch.exp(log_lam.view(1, H, 1, 1) * (C - 1 - idx).view(1, 1, 1, C))
    chunk_decay = torch.exp(log_lam * C).view(1, H, 1, 1)

    A = (eta.unsqueeze(-1) * gamma_str) * torch.matmul(p, p.transpose(-1, -2))
    L_mat = torch.eye(C, device=q.device, dtype=torch.float32).view(1, 1, 1, C, C) + A
    U = torch.linalg.solve_triangular(L_mat, eta.unsqueeze(-1) * v, upper=False, unitriangular=True)
    W = torch.linalg.solve_triangular(L_mat, (eta * pow_start).unsqueeze(-1) * p, upper=False, unitriangular=True)
    QP = torch.matmul(q, p.transpose(-1, -2)) * gamma_inc

    if initial_state is not None and initial_state.shape != (B, H, D, D):
        raise ValueError("CA3 initial_state has an incompatible shape")
    M = (torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
         if initial_state is None else initial_state.float())
    outs = []
    for c in range(NC):
        U_eff = U[:, :, c] - torch.matmul(W[:, :, c], M.transpose(-1, -2))
        r_prev = pow_start[:, :, 0].unsqueeze(-1) * torch.matmul(q[:, :, c], M.transpose(-1, -2))
        outs.append(r_prev + torch.matmul(QP[:, :, c], U_eff))
        decay, to_end = chunk_decay, pow_to_end[:, :, 0]
        if pad and c == NC - 1:
            # Do not advance the memory clock through padding or divide by tiny powers.
            valid = C - pad
            decay = torch.exp(log_lam * valid).view(1, H, 1, 1)
            to_end = torch.exp(log_lam.view(1, H, 1) * (valid - 1 - idx).clamp_min(0))
        M = decay * M + torch.matmul((to_end.unsqueeze(-1) * U_eff).transpose(-1, -2), p[:, :, c])

    out = torch.stack(outs, dim=2).view(B, H, T_pad, D)
    return out[:, :, :T, :], M


class HippocampalUnit(nn.Module):
    """EC -> DG -> CA3 -> CA1 inspired recurrent memory (+512 neurons, zero-shock mountable)."""
    def __init__(self, d_bus: int = D_BUS, n_heads: int = 8, head_dim: int = 64, z_pos: float = 46.0, seed: int = 0):
        super().__init__()
        self.d_bus = d_bus
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_neurons = n_heads * head_dim  # 512 hippocampal neurons
        self.z_pos = z_pos

        g = torch.Generator().manual_seed(seed)
        # EC (Entorhinal Cortex) interface
        self.ec_norm = nn.RMSNorm(d_bus)
        self.ec_qkv = nn.Linear(d_bus, self.n_neurons * 3, bias=False)
        self.ec_ach_gate = nn.Linear(d_bus, n_heads, bias=True)      # ACh/novelty write gate η_t
        self.ec_ca1_gate = nn.Linear(d_bus, self.n_neurons, bias=False)

        # EC theta-phase short causal conv (k=4) to fuse multi-token Chinese entity cues cleanly
        self.theta_conv_q = nn.Conv1d(self.n_neurons, self.n_neurons, kernel_size=4, padding=3, groups=self.n_neurons, bias=False)
        self.theta_conv_k = nn.Conv1d(self.n_neurons, self.n_neurons, kernel_size=4, padding=3, groups=self.n_neurons, bias=False)
        nn.init.zeros_(self.theta_conv_q.weight)
        nn.init.zeros_(self.theta_conv_k.weight)
        self.theta_conv_q.weight.data[:, 0, -1] = 1.0  # identity init
        self.theta_conv_k.weight.data[:, 0, -1] = 1.0

        # DG (Dentate Gyrus) learnable lateral inhibition threshold for sparse pattern separation
        self.dg_inhib = nn.Parameter(torch.full((1, n_heads, 1, head_dim), 0.1, dtype=torch.float32))

        # CA3 slow synaptic retention λ_CA3: half-lives log-uniform from 512 to 8,192 tokens!
        hl = torch.exp(torch.linspace(math.log(512.0), math.log(8192.0), n_heads, dtype=torch.float32))
        lam_init = torch.pow(0.5, 1.0 / hl).clamp(0.99, 0.99992)
        self.ca3_lam_logit = nn.Parameter(torch.log(lam_init / (1.0 - lam_init)))

        # CA1 Comparator & STRICTLY ZERO-INIT cortical back-projection (0.00% forgetting shock!)
        self.ca1_norm = nn.RMSNorm(self.n_neurons)
        self.ca1_out = nn.Linear(self.n_neurons, d_bus, bias=False)
        nn.init.normal_(self.ec_qkv.weight, std=0.02, generator=g)
        nn.init.normal_(self.ec_ca1_gate.weight, std=0.02, generator=g)
        nn.init.constant_(self.ec_ach_gate.bias, -1.0)
        nn.init.zeros_(self.ca1_out.weight)  # Zero residual contribution at insertion; validate on the intended dtype.

    def _dg_sparse_code(self, z: torch.Tensor) -> torch.Tensor:
        # Sparse non-negative unit-norm granule-cell pattern separation
        s = F.relu(z.float() - self.dg_inhib)
        return F.normalize(s + 1e-4, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ec_norm(x)
        q, k, v = self.ec_qkv(h).chunk(3, dim=-1)

        # Causal theta-phase integration
        q = self.theta_conv_q(q.transpose(1, 2))[:, :, :T].transpose(1, 2)
        k = self.theta_conv_k(k.transpose(1, 2))[:, :, :T].transpose(1, 2)

        q = self._dg_sparse_code(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2))
        p = self._dg_sparse_code(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        eta = torch.sigmoid(self.ec_ach_gate(h).float()).transpose(1, 2)  # [B, H, T]
        lam = torch.sigmoid(self.ca3_lam_logit)                            # [H]

        r_ca3, _ = ca3_chunkwise_ltp(q, p, v, eta, lam, C=64)             # [B, H, T, d]
        r_flat = r_ca3.transpose(1, 2).contiguous().view(B, T, self.n_neurons).to(x.dtype)
        g_ca1 = F.silu(self.ec_ca1_gate(h))
        return x + self.ca1_out(self.ca1_norm(r_flat) * g_ca1)

    def init_o1_state(self, device: str):
        # Strictly O(1) state: CA3 synaptic matrix M [1, H, d, d] (128 KB!) + 3-token theta ring buffer
        M = torch.zeros(1, self.n_heads, self.head_dim, self.head_dim, device=device, dtype=torch.float32)
        q_buf = torch.zeros(1, self.n_neurons, 4, device=device, dtype=torch.bfloat16)
        k_buf = torch.zeros(1, self.n_neurons, 4, device=device, dtype=torch.bfloat16)
        return (M, q_buf, k_buf)

    def step_o1(self, x_t: torch.Tensor, st):
        # x_t: [1, D]
        M, q_buf, k_buf = st
        h = self.ec_norm(x_t)
        q_raw, k_raw, v_raw = self.ec_qkv(h).chunk(3, dim=-1)

        q_buf = torch.cat([q_buf[:, :, 1:], q_raw.unsqueeze(-1)], dim=-1)
        k_buf = torch.cat([k_buf[:, :, 1:], k_raw.unsqueeze(-1)], dim=-1)
        q_conv = (q_buf * self.theta_conv_q.weight[:, 0, :].unsqueeze(0)).sum(dim=-1)
        k_conv = (k_buf * self.theta_conv_k.weight[:, 0, :].unsqueeze(0)).sum(dim=-1)

        q = self._dg_sparse_code(q_conv.view(1, self.n_heads, 1, self.head_dim)).squeeze(2)  # [1, H, d]
        p = self._dg_sparse_code(k_conv.view(1, self.n_heads, 1, self.head_dim)).squeeze(2)
        v = v_raw.float().view(1, self.n_heads, self.head_dim)
        eta = torch.sigmoid(self.ec_ach_gate(h).float()).view(1, self.n_heads, 1)
        lam = torch.sigmoid(self.ca3_lam_logit).view(1, self.n_heads, 1, 1)

        M_dec = lam * M
        pred = torch.einsum("bhij,bhj->bhi", M_dec, p)
        M_new = M_dec + torch.einsum("bhi,bhj->bhij", eta * (v - pred), p)
        r_ca3 = torch.einsum("bhij,bhj->bhi", M_new, q).reshape(1, self.n_neurons).to(x_t.dtype)

        g_ca1 = F.silu(self.ec_ca1_gate(h))
        x_out = x_t + self.ca1_out(self.ca1_norm(r_ca3) * g_ca1)
        return x_out, (M_new, q_buf, k_buf)


class CorticoHippocampalLM(nn.Module):
    """Neocortex (SpatialNeurogenesisLM NMDA bands) + Expandable hippocampus-inspired memory (EC-DG-CA3-CA1 units)."""
    def __init__(self, neocortex: SpatialNeurogenesisLM):
        super().__init__()
        self.neocortex = neocortex
        self.hippocampus = nn.ModuleList()

    @property
    def total_neurons(self) -> int:
        return self.neocortex.total_neurons + sum(u.n_neurons for u in self.hippocampus)

    @property
    def hipp_neurons(self) -> int:
        return sum(u.n_neurons for u in self.hippocampus)

    def spawn_hippocampal_unit(self, device: str, seed: int = 0) -> int:
        idx = len(self.hippocampus)
        unit = HippocampalUnit(self.neocortex.d_bus, n_heads=8, head_dim=64, z_pos=46.0 + idx * 0.8, seed=seed).to(device=device, dtype=torch.bfloat16)
        unit.dg_inhib.data = unit.dg_inhib.data.float()
        unit.ca3_lam_logit.data = unit.ca3_lam_logit.data.float()
        self.hippocampus.append(unit)
        return idx

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.neocortex.in_embed(input_ids)
        # Interleave Hippocampus after neocortical processing (biological EC-DG-CA3-CA1 -> cortical readout loop)
        for b in self.neocortex.bands:
            x = b(x)
        for h_unit in self.hippocampus:
            x = h_unit(x)
        return self.neocortex.norm_out(x)

    def forward_loss(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.forward_hidden(input_ids[:, :-1])
        logits = F.linear(h, self.neocortex.in_embed.weight)
        return F.cross_entropy(logits.float().reshape(-1, self.neocortex.vocab_size), input_ids[:, 1:].reshape(-1))

    def forward_weighted_loss(self, input_ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        h = self.forward_hidden(input_ids[:, :-1])
        logits = F.linear(h, self.neocortex.in_embed.weight)
        per_tok = F.cross_entropy(
            logits.float().reshape(-1, self.neocortex.vocab_size),
            input_ids[:, 1:].reshape(-1),
            reduction="none",
        ).view_as(weights)
        return (per_tok * weights).sum() / weights.sum().clamp_min(1.0)
