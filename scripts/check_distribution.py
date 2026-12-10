"""Check version and optional CUDA source completeness of release archives."""
from pathlib import Path
import tarfile
import zipfile
import re


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    version = re.search(r'(?m)^version = "([^"]+)"', (root / "pyproject.toml").read_text())[1]
    wheels = sorted((root / "dist").glob(f"neurosim_gpu-{version}-*.whl"))
    sdists = sorted((root / "dist").glob(f"neurosim_gpu-{version}.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit(f"expected one {version} wheel and one source distribution")
    with zipfile.ZipFile(wheels[0]) as archive:
        names = archive.namelist()
        for name in ("bindings.cpp", "runtime.cu", "compartmental.cu"):
            packaged = archive.read("neurosim_gpu/csrc/" + name)
            if packaged != (root / "csrc" / name).read_bytes():
                raise SystemExit("wheel source mismatch: " + name)
        metadata = archive.read(f"neurosim_gpu-{version}.dist-info/METADATA").decode()
        if f"Version: {version}" not in metadata.splitlines():
            raise SystemExit("wheel version mismatch")
        for name in ("compartmental.py", "native_compartmental.py", "dendritic_plasticity.py", "centered_plasticity.py", "homeostatic_plasticity.py", "typed_plasticity.py", "conductance.py"):
            if "neurosim_gpu/" + name not in names:
                raise SystemExit("wheel module missing: " + name)
    with tarfile.open(sdists[0]) as archive:
        names = archive.getnames()
        sources = ("csrc/bindings.cpp", "csrc/runtime.cu", "csrc/compartmental.cu",
                   "setup.py", "tests/test_native_compartmental.py",
                   "results/compartmental_performance.json",
                   "results/compartmental_probe_cpu.json",
                   "results/compartmental_probe_cuda.json", "results/compartmental_probe.png")
        for suffix in sources:
            matches = [name for name in names if name.endswith("/" + suffix)]
            if len(matches) != 1:
                raise SystemExit("sdist missing or duplicated: " + suffix)
            if archive.extractfile(matches[0]).read() != (root / suffix).read_bytes():
                raise SystemExit("sdist source/data mismatch: " + suffix)
    print(f"{version} wheel and sdist versions/sources: PASS")


if __name__ == "__main__":
    main()
