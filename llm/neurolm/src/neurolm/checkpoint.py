"""Safetensors release I/O and restricted loading of historical local snapshots."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .model import CorticoHippocampalLM, SpatialNeurogenesisLM
from .paths import WEIGHTS_DIR

FP32_PARAMETERS = (
    "lam_d_logit", "lam_s_logit", "lam_a_logit", "w_gd", "w_ds",
    "coup_logit", "beta_raw", "dg_inhib", "ca3_lam_logit",
)


def keep_dynamics_fp32(model: torch.nn.Module) -> None:
    for name, parameter in model.named_parameters():
        if name.rsplit(".", 1)[-1] in FP32_PARAMETERS:
            parameter.data = parameter.data.float()


def read_config(directory: Path) -> dict:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config.get("format_version") != 1:
        raise ValueError("Unsupported NeuroLM checkpoint format")
    for key in ("vocab_size", "d_bus", "band_width", "n_neo_bands"):
        value = config.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Invalid checkpoint field: {key}")
    count = config.get("n_hipp_units")
    if type(count) is not int or count < 0:
        raise ValueError("Invalid n_hipp_units")
    if config.get("model_type") not in ("neurolm-cortex", "neurolm-cortico-hippocampal"):
        raise ValueError("Unsupported model_type")
    if config.get("hippocampus_dtype") not in (None, "float32"):
        raise ValueError("Unsupported hippocampus_dtype")
    return config


def load_model(directory: str | Path, device: str = "cpu") -> CorticoHippocampalLM:
    directory = Path(directory)
    config = read_config(directory)
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    neo = SpatialNeurogenesisLM(
        config["vocab_size"], config["d_bus"], config["n_neo_bands"], config["band_width"],
    ).to(device=device, dtype=dtype)
    model = CorticoHippocampalLM(neo)
    for index in range(config["n_hipp_units"]):
        model.spawn_hippocampal_unit(device, seed=index)
    model.to(device=device, dtype=dtype)
    keep_dynamics_fp32(model)
    if config.get("hippocampus_dtype") == "float32":
        model.hippocampus.float()
    tensors = load_file(str(directory / "model.safetensors"), device="cpu")
    target = neo if config["model_type"] == "neurolm-cortex" else model
    target.load_state_dict(tensors, strict=True)
    return model.eval()


def resolve_legacy(path: Path) -> Path:
    if path.exists():
        return path
    manifest_path = Path(__file__).parent / "assets/weights.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for variant, entry in manifest["variants"].items():
            source = entry["source_checkpoint"]
            if path.as_posix().endswith("/" + source) or path.as_posix() == source:
                candidate = WEIGHTS_DIR / variant
                if candidate.is_dir():
                    return candidate
    raise FileNotFoundError(f"Checkpoint not found: {path}. Download the matching variant first.")


def load_payload(path: str | Path, map_location="cpu", weights_only: bool = True):
    """Compatibility for recipes; never allow unrestricted pickle loading."""
    if not weights_only:
        raise ValueError("Unrestricted pickle loading is disabled")
    path = resolve_legacy(Path(path))
    if path.is_file():
        return torch.load(path, map_location=map_location, weights_only=True)
    config = read_config(path)
    payload = dict(config.get("training_metadata", {}))
    payload.update({
        "n_bands": config["n_neo_bands"], "n_neo_bands": config["n_neo_bands"],
        "n_hipp_units": config["n_hipp_units"], "total_neurons": config["total_neurons"],
        "state_dict_fp16": load_file(str(path / "model.safetensors"), device=str(map_location)),
    })
    return payload


def checkpoint_tensors(payload: dict) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a state dictionary")
    tensors = payload.get("state_dict_fp16", payload.get("model", payload))
    if not isinstance(tensors, dict) or not tensors or not all(
        isinstance(name, str) and isinstance(value, torch.Tensor) for name, value in tensors.items()
    ):
        raise ValueError("Checkpoint has no valid tensor state dictionary")
    return tensors


def layer_count(tensors: dict[str, torch.Tensor], prefix: str) -> int:
    indices = sorted({int(name[len(prefix):].split(".", 1)[0]) for name in tensors if name.startswith(prefix)})
    if indices != list(range(len(indices))):
        raise ValueError(f"Non-contiguous checkpoint layers: {prefix}")
    return len(indices)


def export_config(payload: dict, tensors: dict[str, torch.Tensor], variant: str) -> dict:
    cortex_only = "in_embed.weight" in tensors
    embed = tensors["in_embed.weight" if cortex_only else "neocortex.in_embed.weight"]
    prefix = "bands.0." if cortex_only else "neocortex.bands.0."
    width = tensors[prefix + "lam_d_logit"].numel()
    n_bands = layer_count(tensors, "bands." if cortex_only else "neocortex.bands.")
    n_hipp = layer_count(tensors, "hippocampus.")
    dtypes = sorted({str(t.dtype).removeprefix("torch.") for t in tensors.values() if t.is_floating_point()})
    config = {
        "format_version": 1, "variant": variant,
        "model_type": "neurolm-cortex" if cortex_only else "neurolm-cortico-hippocampal",
        "vocab_size": embed.shape[0], "d_bus": embed.shape[1], "band_width": width,
        "n_neo_bands": n_bands, "n_hipp_units": n_hipp,
        "total_neurons": n_bands * width + n_hipp * 512,
        "storage_dtype": dtypes[0] if len(dtypes) == 1 else "mixed",
        "tensor_dtypes": dtypes, "license": "mit", "has_optimizer_state": False,
        "training_metadata": {k: v for k, v in payload.items()
                              if isinstance(v, (str, int, float, bool)) and k != "source_checkpoint"},
    }
    hippocampus = [value for name, value in tensors.items() if name.startswith("hippocampus.")]
    if hippocampus and all(value.dtype == torch.float32 for value in hippocampus):
        config["hippocampus_dtype"] = "float32"
    return config


def export_checkpoint(source: Path, destination: Path, variant: str) -> dict:
    """Export legacy, training or state-only snapshots without converting tensor dtypes."""
    payload = torch.load(source, map_location="cpu", weights_only=True)
    tensors = checkpoint_tensors(payload)
    config = export_config(payload, tensors, variant)
    destination.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in tensors.items()},
              str(destination / "model.safetensors"), metadata={"format": "pt"})
    (destination / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return config
