"""Optional NVIDIA telemetry. Failures are visible and are not training failures."""
from __future__ import annotations

import os
import shutil
import subprocess
import warnings

import torch


def gpu_status() -> tuple[float, float, float, float]:
    executable = os.environ.get("NVIDIA_SMI") or shutil.which("nvidia-smi")
    if executable:
        try:
            result = subprocess.run(
                [executable, "--id=0", "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw",
                 "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True, timeout=10,
            )
            used, total, util, power = map(float, result.stdout.strip().split(","))
            return used, total, util, power
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            warnings.warn(f"NVIDIA telemetry unavailable: {exc}", RuntimeWarning, stacklevel=2)
    if not torch.cuda.is_available():
        return 0.0, 0.0, 0.0, 0.0
    free, total = torch.cuda.mem_get_info(0)
    warnings.warn("Using CUDA memory info; utilization/power unavailable.", RuntimeWarning, stacklevel=2)
    return (total - free) / 2**20, total / 2**20, 0.0, 0.0


def query_gpu() -> tuple[int, int, float]:
    used, _, utilization, power = gpu_status()
    return int(utilization), int(used), power
