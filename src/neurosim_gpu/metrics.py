"""Drift of efficacy magnitudes on a fixed selection of synapses."""
import torch


def efficacy_drift(initial: torch.Tensor, snapshots: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean absolute magnitude change, reducing only the final edge dimension.

    ``initial`` and ``mask`` have shape [edges]. ``snapshots`` has shape
    [..., edges] with the same edge order. Membership is set before learning,
    so an edge with zero final efficacy still contributes. Opposite changes on
    different edges never cancel. Float16/bfloat16 reductions use float32.
    """
    if initial.ndim != 1 or snapshots.ndim < 1 or snapshots.shape[-1] != initial.numel():
        raise ValueError('Expected initial [edges] and snapshots [..., edges]')
    if mask.shape != initial.shape or mask.dtype != torch.bool:
        raise ValueError('Expected a boolean mask with shape [edges]')
    if initial.device != mask.device or initial.device != snapshots.device:
        raise ValueError('Inputs must share a device')
    if not initial.is_floating_point() or initial.dtype != snapshots.dtype:
        raise ValueError('Weights must share a floating-point dtype')
    if not mask.any():
        raise ValueError('Select at least one edge')
    base, current = initial[mask], snapshots[..., mask]
    if not torch.isfinite(base).all() or not torch.isfinite(current).all():
        raise ValueError('Selected efficacies must be finite')
    if base.dtype in (torch.float16, torch.bfloat16):
        base, current = base.float(), current.float()
    return (current.abs() - base.abs()).abs().mean(dim=-1)
