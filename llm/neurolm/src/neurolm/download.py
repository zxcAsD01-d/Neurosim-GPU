"""Download pinned Hugging Face snapshots and verify SHA256 before use."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path.name}: expected {expected}, got {actual}")


def read_manifest() -> dict:
    path = Path(__file__).parent / "assets/weights.json"
    return json.loads(path.read_text(encoding="utf-8"))


def checked_relative_path(value: str) -> Path:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError(f"Unsafe release path: {value}")
    return Path(*path.parts)


def download_variant(variant: str, output_dir: Path, manifest: dict | None = None) -> Path:
    from huggingface_hub import hf_hub_download
    manifest = read_manifest() if manifest is None else manifest
    if variant not in manifest["variants"]:
        raise ValueError(f"Unknown variant: {variant}")
    destination = output_dir / checked_relative_path(variant)
    destination.mkdir(parents=True, exist_ok=True)
    for entry in manifest["variants"][variant]["files"]:
        local_path = destination / checked_relative_path(entry["local_path"])
        if local_path.exists() and sha256_file(local_path) == entry["sha256"]:
            continue
        filename = checked_relative_path(entry["path"]).as_posix()
        cached = Path(hf_hub_download(
            repo_id=manifest["repo_id"], filename=filename, revision=manifest["revision"],
            headers={"Accept-Encoding": "identity"},
        ))
        verify_file(cached, entry["sha256"])
        local_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = local_path.with_name(local_path.name + ".part")
        shutil.copyfile(cached, temporary)
        verify_file(temporary, entry["sha256"])
        temporary.replace(local_path)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--variant", default="chat-hq")
    group.add_argument("--all", action="store_true", help="Download all research snapshots")
    group.add_argument("--list", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("weights"))
    args = parser.parse_args()
    manifest = read_manifest()
    if args.list:
        for name, entry in manifest["variants"].items():
            print(f"{name:24} {entry['status']:14} {entry['description']}")
        return
    variants = list(manifest["variants"]) if args.all else [args.variant]
    if not all(name in manifest["variants"] for name in variants):
        parser.error("Invalid variant; use --list to see available snapshots")
    for name in variants:
        print(download_variant(name, args.output_dir, manifest))


if __name__ == "__main__":
    main()
