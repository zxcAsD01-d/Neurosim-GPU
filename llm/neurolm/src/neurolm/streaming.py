"""Incremental inference: recurrent state persists without replaying prior text."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .model import CorticoHippocampalLM, HippocampalUnit

TensorTriple = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class RecurrentState:
    cortex: list[TensorTriple]
    hippocampus: list[TensorTriple]

    def reset_hippocampus(self) -> None:
        self.hippocampus = [tuple(torch.zeros_like(t) for t in state) for state in self.hippocampus]


def init_state(model: CorticoHippocampalLM, batch_size: int = 1) -> RecurrentState:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    weight = model.neocortex.in_embed.weight
    cortex = [tuple(torch.zeros(batch_size, band.n_neurons, device=weight.device,
                                dtype=torch.float32) for _ in range(3))
              for band in model.neocortex.bands]
    hippocampus = []
    for unit in model.hippocampus:
        matrix = torch.zeros(batch_size, unit.n_heads, unit.head_dim, unit.head_dim,
                             device=weight.device, dtype=torch.float32)
        buffer = torch.zeros(batch_size, unit.n_neurons, 4, device=weight.device, dtype=weight.dtype)
        hippocampus.append((matrix, buffer, buffer.clone()))
    return RecurrentState(cortex, hippocampus)


def hippocampal_step(unit: HippocampalUnit, x: torch.Tensor,
                     state: TensorTriple) -> tuple[torch.Tensor, TensorTriple]:
    matrix, q_buffer, k_buffer = state
    batch = x.shape[0]
    h = unit.ec_norm(x)
    raw_q, raw_k, raw_v = unit.ec_qkv(h).chunk(3, dim=-1)
    q_buffer = torch.cat((q_buffer[:, :, 1:], raw_q.unsqueeze(-1)), dim=-1)
    k_buffer = torch.cat((k_buffer[:, :, 1:], raw_k.unsqueeze(-1)), dim=-1)
    q = (q_buffer * unit.theta_conv_q.weight[:, 0, :]).sum(dim=-1)
    p = (k_buffer * unit.theta_conv_k.weight[:, 0, :]).sum(dim=-1)
    q = unit._dg_sparse_code(q.view(batch, unit.n_heads, 1, unit.head_dim)).squeeze(2)
    p = unit._dg_sparse_code(p.view(batch, unit.n_heads, 1, unit.head_dim)).squeeze(2)
    value = raw_v.float().view(batch, unit.n_heads, unit.head_dim)
    eta = torch.sigmoid(unit.ec_ach_gate(h).float()).view(batch, unit.n_heads, 1)
    decay = torch.sigmoid(unit.ca3_lam_logit).view(1, unit.n_heads, 1, 1)
    matrix = decay * matrix
    prediction = torch.einsum("bhij,bhj->bhi", matrix, p)
    matrix = matrix + torch.einsum("bhi,bhj->bhij", eta * (value - prediction), p)
    read = torch.einsum("bhij,bhj->bhi", matrix, q).reshape(batch, unit.n_neurons).to(x.dtype)
    output = x + unit.ca1_out(unit.ca1_norm(read) * F.silu(unit.ec_ca1_gate(h)))
    return output, (matrix, q_buffer, k_buffer)


@torch.inference_mode()
def step(model: CorticoHippocampalLM, token_ids: torch.Tensor,
         state: RecurrentState) -> torch.Tensor:
    if token_ids.ndim != 1:
        raise ValueError("token_ids must have shape [batch]")
    if len(state.cortex) != len(model.neocortex.bands) or len(state.hippocampus) != len(model.hippocampus):
        raise ValueError("State does not match the model architecture")
    if state.cortex and state.cortex[0][0].shape[0] != token_ids.shape[0]:
        raise ValueError("State batch size does not match token_ids")
    x = model.neocortex.in_embed(token_ids)
    for index, band in enumerate(model.neocortex.bands):
        x, state.cortex[index] = band.step_o1(x, state.cortex[index])
    for index, unit in enumerate(model.hippocampus):
        x, state.hippocampus[index] = hippocampal_step(unit, x, state.hippocampus[index])
    return F.linear(model.neocortex.norm_out(x), model.neocortex.in_embed.weight).float()
