"""Lazy dispatch: CUDA uses Triton, CPU uses the slow PyTorch reference."""
from __future__ import annotations
import torch
from .reference import ref_nmda_dendritic_scan


class TritonNMDADendriticScan:
    """Compatibility facade for the original Function.apply call sites."""

    @staticmethod
    def apply(*inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not inputs[0].is_cuda:
            return ref_nmda_dendritic_scan(*inputs)
        from .triton_nmda import TritonNMDADendriticScan as Scan
        return Scan.apply(*inputs)
