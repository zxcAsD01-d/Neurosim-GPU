"""Batched streaming chunks with differentiable state across chunk boundaries."""
from __future__ import annotations

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import CorticoHippocampalLM, SpatialCorticalBand, HippocampalUnit, ca3_chunkwise_ltp
from .streaming import RecurrentState, TensorTriple, init_state


def reference_scan(ug, ud, us, ld, ls, la, wgd, wds, coupling, beta, s, d, a):
    somas, dendrites = [], []
    for index in range(ug.shape[1]):
        gate = torch.sigmoid(ug[:, index].float() + wgd * d)
        target = torch.tanh(ud[:, index].float() + wds * s)
        d = ld * d + (1 - ld) * gate * target
        s = ls * s + (1 - ls) * F.silu(us[:, index].float() + coupling * d - beta * a)
        a = la * a + (1 - la) * torch.sigmoid(s)
        somas.append(s)
        dendrites.append(d)
    return torch.stack(somas, 1), torch.stack(dendrites, 1), s, d, a


def cortical_chunk(band: SpatialCorticalBand, x: torch.Tensor,
                   state: TensorTriple) -> tuple[torch.Tensor, TensorTriple]:
    scan = reference_scan
    if x.is_cuda:
        from .kernels.stateful_nmda import StatefulNMDAScan
        scan = StatefulNMDAScan.apply
    inputs = band.in_3proj(band.in_norm(x)).chunk(3, dim=-1)
    s, d, sf, df, af = scan(
        *inputs, torch.sigmoid(band.lam_d_logit), torch.sigmoid(band.lam_s_logit),
        torch.sigmoid(band.lam_a_logit), band.w_gd, band.w_ds,
        torch.sigmoid(band.coup_logit), F.softplus(band.beta_raw), *state,
    )
    x = x + band.out_proj(torch.cat((s.to(x.dtype), d.to(x.dtype)), dim=-1))
    gate, value = band.lat_in(band.lat_norm(x)).chunk(2, dim=-1)
    return x + band.lat_out(F.silu(gate) * value), (sf, df, af)


def causal_chunk(conv: torch.nn.Conv1d, raw: torch.Tensor,
                 history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    joined = torch.cat((history, raw.transpose(1, 2)), dim=-1)
    output = F.conv1d(joined[:, :, 1:], conv.weight, groups=conv.groups)
    return output.transpose(1, 2), joined[:, :, -4:].contiguous()


def hippocampal_chunk(unit: HippocampalUnit, x: torch.Tensor,
                      state: TensorTriple) -> tuple[torch.Tensor, TensorTriple]:
    batch, length, _ = x.shape
    matrix, q_buffer, k_buffer = state
    hidden = unit.ec_norm(x)
    q, k, value = unit.ec_qkv(hidden).chunk(3, dim=-1)
    q, q_buffer = causal_chunk(unit.theta_conv_q, q, q_buffer)
    k, k_buffer = causal_chunk(unit.theta_conv_k, k, k_buffer)
    shape = (batch, length, unit.n_heads, unit.head_dim)
    query = unit._dg_sparse_code(q.reshape(shape).transpose(1, 2))
    key = unit._dg_sparse_code(k.reshape(shape).transpose(1, 2))
    value = value.reshape(shape).transpose(1, 2)
    write_gate = torch.sigmoid(unit.ec_ach_gate(hidden).float()).transpose(1, 2)
    read, matrix = ca3_chunkwise_ltp(query, key, value, write_gate,
                                   torch.sigmoid(unit.ca3_lam_logit), initial_state=matrix)
    read = read.transpose(1, 2).reshape(batch, length, unit.n_neurons).to(x.dtype)
    output = x + unit.ca1_out(unit.ca1_norm(read) * F.silu(unit.ec_ca1_gate(hidden)))
    return output, (matrix, q_buffer, k_buffer)


def forward_chunk(model: CorticoHippocampalLM, input_ids: torch.Tensor,
                  state: RecurrentState | None = None,
                  checkpoint_layers: bool = False) -> tuple[torch.Tensor, RecurrentState]:
    if input_ids.ndim != 2 or min(input_ids.shape) < 1:
        raise ValueError("input_ids must have nonempty shape [batch, length]")
    state = init_state(model, input_ids.shape[0]) if state is None else state
    if len(state.cortex) != len(model.neocortex.bands) or len(state.hippocampus) != len(model.hippocampus):
        raise ValueError("State architecture does not match model")
    if state.cortex and state.cortex[0][0].shape[0] != input_ids.shape[0]:
        raise ValueError("State batch does not match input_ids")
    cortex, hippocampus = [], []
    x = model.neocortex.in_embed(input_ids)
    for band, previous in zip(model.neocortex.bands, state.cortex):
        if checkpoint_layers and torch.is_grad_enabled():
            x, current = checkpoint(cortical_chunk, band, x, previous, use_reentrant=False)
        else:
            x, current = cortical_chunk(band, x, previous)
        cortex.append(current)
    for unit, previous in zip(model.hippocampus, state.hippocampus):
        if checkpoint_layers and torch.is_grad_enabled():
            x, current = checkpoint(hippocampal_chunk, unit, x, previous, use_reentrant=False)
        else:
            x, current = hippocampal_chunk(unit, x, previous)
        hippocampus.append(current)
    return model.neocortex.norm_out(x), RecurrentState(cortex, hippocampus)


def detach_state(state: RecurrentState) -> RecurrentState:
    return RecurrentState(
        [tuple(value.detach() for value in triple) for triple in state.cortex],
        [tuple(value.detach() for value in triple) for triple in state.hippocampus],
    )


def state_bytes(state: RecurrentState) -> int:
    return sum(value.numel() * value.element_size()
               for collection in (state.cortex, state.hippocampus)
               for triple in collection for value in triple)
