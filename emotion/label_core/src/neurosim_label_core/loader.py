"""Load bundled, hash-checked tensor-only inference artifacts."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import LabelCore

ASSETS = Path(__file__).resolve().parent / "assets"


@dataclass(frozen=True)
class Variant:
    name: str
    n_neurons: int
    inner_steps: int
    dual_readout: bool


def available_variants() -> tuple[str, ...]:
    manifest = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    return tuple(manifest["variants"])


def label_names() -> dict[str, list[str]]:
    """Original index order of the three input/output label distributions."""
    taxonomy = json.loads((ASSETS / "taxonomy.json").read_text(encoding="utf-8"))
    return taxonomy["labels"]


def load_model(variant: str = "scale-1024", device: str = "cpu") -> LabelCore:
    """Expand stored FP16 parameters to FP32, load strictly, and freeze them."""
    destination = torch.device(device)
    if destination.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA devices are supported")
    if destination.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    manifest = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    if variant not in manifest["variants"]:
        raise ValueError(f"Unknown variant {variant!r}; choose {available_variants()}")
    entry = manifest["variants"][variant]
    path = ASSETS / entry["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"SHA256 mismatch: {path.name}")
    tensors = load_file(str(path), device="cpu")
    config = Variant(variant, entry["n_neurons"], entry["inner_steps"], entry["dual_readout"])
    model = LabelCore(config.n_neurons, config.inner_steps, config.dual_readout,
                      tensors["edge_src"], tensors["edge_dst"])
    model.load_state_dict(tensors, strict=True)
    if sum(p.numel() for p in model.parameters()) != entry["n_parameters"]:
        raise ValueError("Parameter count does not match manifest")
    if model.syn_weights.numel() != entry["n_synapses"]:
        raise ValueError("Synapse count does not match manifest")
    model.to(device=destination).eval().requires_grad_(False)
    return model
