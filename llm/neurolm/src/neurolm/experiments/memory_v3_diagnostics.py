"""Measure memory write interference under a fixed future key sequence."""
from __future__ import annotations

import numpy as np
import torch

from ..stateful import cortical_chunk, hippocampal_chunk
from ..streaming import init_state


def perturbation_retention(keys: np.ndarray, gates: np.ndarray, decay: np.ndarray) -> dict:
    anchor = min(32, keys.shape[1] - 2)
    reference = keys[:, anchor].copy()
    row = reference.copy()
    curve = {}
    for index in range(anchor + 1, keys.shape[1]):
        key = keys[:, index]
        row = decay[:, None] * (row - gates[:, index, None] * (row * key).sum(-1, keepdims=True) * key)
        distance = index - anchor
        if distance in (16, 64, 256, 1024, 2048):
            curve[str(distance)] = {"read_direction_survival_per_head": (row * reference).sum(-1).tolist(),
                                    "row_norm_per_head": np.linalg.norm(row, axis=-1).tolist()}
    return curve


@torch.inference_mode()
def memory_diagnostics(model, tokens: torch.Tensor) -> dict:
    if tokens.shape[0] != 1:
        raise ValueError("Diagnostic uses one public-text sequence")
    state = init_state(model, 1)
    hidden = model.neocortex.in_embed(tokens)
    for band, previous in zip(model.neocortex.bands, state.cortex):
        hidden, _ = cortical_chunk(band, hidden, previous)
    report = {}
    for index, unit in enumerate(model.hippocampus):
        normalized = unit.ec_norm(hidden)
        _, key, _ = unit.ec_qkv(normalized).chunk(3, dim=-1)
        key = unit.theta_conv_k(key.transpose(1, 2))[:, :, :tokens.shape[1]].transpose(1, 2)
        keys = unit._dg_sparse_code(key.reshape(1, -1, unit.n_heads, unit.head_dim).transpose(1, 2))[0]
        sample = keys[:, ::max(1, keys.shape[1] // 128)]
        cosine = sample @ sample.transpose(-1, -2)
        mask = ~torch.eye(sample.shape[1], device=tokens.device, dtype=torch.bool)
        gates = torch.sigmoid(unit.ec_ach_gate(normalized).float())[0].transpose(0, 1)
        decay = torch.sigmoid(unit.ca3_lam_logit).float()
        report[str(index)] = {
            "nominal_decay_half_life_tokens": (np.log(0.5) / np.log(decay.cpu().numpy())).tolist(),
            "mean_write_gate_per_head": gates.mean(-1).cpu().tolist(),
            "mean_key_cosine_per_head": cosine[:, mask].mean(-1).cpu().tolist(),
            "fixed_future_key_perturbation": perturbation_retention(
                keys.float().cpu().numpy(), gates.cpu().numpy(), decay.cpu().numpy()),
        }
        hidden, _ = hippocampal_chunk(unit, hidden, state.hippocampus[index])
    return {"protocol": "Linear memory perturbation with future keys and gates held fixed; not full-model recall accuracy",
            "units": report}
