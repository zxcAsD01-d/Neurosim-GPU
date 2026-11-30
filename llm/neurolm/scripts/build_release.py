#!/usr/bin/env python3
"""Build a data-free Safetensors release from the local research directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from neurolm.checkpoint import export_checkpoint
from safetensors import safe_open
from neurolm.download import sha256_file

SNAPSHOTS = (
    ("cortex-initial", "spatial_neurogenesis_lm_fp16.pt", "archived", "早期 4 带皮层基线"),
    ("cortex-continued", "spatial_neurogenesis_cont_fp16.pt", "archived", "8 带皮层续训"),
    ("cortex-pretrained", "spatial_neurogenesis_ep3_best_fp16.pt", "archived", "10 带皮层预训练基线"),
    ("sft-mode1", "spatial_neurogenesis_sft_mode1_fp16.pt", "archived", "历史 SFT 模式一"),
    ("sft-mode2", "spatial_neurogenesis_sft_mode2_fp16.pt", "archived", "历史 SFT 模式二"),
    ("cortex-longmem", "spatial_neurogenesis_longmem_qq_best_fp16.pt", "archived", "未挂载海马的长文本阶段"),
    ("cortico-hippocampal", "cortico_hippocampal_best_fp16.pt", "archived", "13 带皮层与 4 海马单元"),
    ("language-base", "cortico_hipp_fullhuman_best_fp16.pt", "baseline", "12 带皮层与 4 海马单元，回复对齐前"),
    ("qq-aligned", "cortico_hipp_qq80k_aligned_best_fp16.pt", "archived", "历史回复对齐阶段"),
    ("chat-hq", "cortico_hipp_qq_hq_3ep_best_fp16.pt", "default", "原 HQ 主权重；不代表成熟助手"),
    ("memory-v1-latest", "hippocampal_incremental_continuation_20261130/latest.pt", "experimental", "记忆 v1，第 3600 步；存在回放采样缺陷"),
    ("memory-v2-best", "hippocampal_incremental_continuation_v2_20261130/best.pt", "experimental", "记忆 v2，第 600 步，历史小样本指标选出"),
    ("memory-v2-latest", "hippocampal_incremental_continuation_v2_20261130/latest.pt", "experimental", "记忆 v2，第 3600 步；未替换主权重"),
)


def file_record(root: Path, path: Path, local_path: str) -> dict:
    return {"path": path.relative_to(root).as_posix(), "local_path": local_path,
            "sha256": sha256_file(path), "size_bytes": path.stat().st_size}


def build_variant(source: Path, output: Path, snapshot: tuple[str, str, str, str]) -> tuple[str, dict]:
    variant, filename, status, description = snapshot
    original = source / filename
    target = output / "variants" / variant
    config = export_checkpoint(original, target, variant)
    config["source_sha256"] = sha256_file(original)
    (target / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = [file_record(output, target / name, name) for name in ("model.safetensors", "config.json")]
    files += [file_record(output, output / name, name) for name in ("tokenizer.json", "LICENSE")]
    with safe_open(str(target / "model.safetensors"), framework="pt") as tensors:
        parameters = sum(tensors.get_tensor(key).numel() for key in tensors.keys()
                         if not key.endswith((".pos_3d", ".pos_3d_init")))
    return variant, {"parameter_count": parameters, "source_checkpoint": filename, "source_sha256": config["source_sha256"],
                     "status": status, "description": description, "files": files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    missing = [name for _, name, _, _ in SNAPSHOTS if not (args.source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing snapshots: " + ", ".join(missing))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    shutil.copyfile(root / "LICENSE", args.output_dir / "LICENSE")
    shutil.copyfile(args.source_dir / "tokenizer_16k.json", args.output_dir / "tokenizer.json")
    manifest = {"format_version": 1, "repo_id": "zxcAsD01/NeuroLM", "revision": "main", "default_variant": "chat-hq", "variants": {}}
    for snapshot in SNAPSHOTS:
        name, entry = build_variant(args.source_dir, args.output_dir, snapshot)
        manifest["variants"][name] = entry
        print(f"EXPORTED {name}", flush=True)
    (args.output_dir / "weights.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
