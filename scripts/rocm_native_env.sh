#!/usr/bin/env bash
# Initialise a native build environment for the optional CUDA/HIP extension on
# AMD GPUs. Nothing here is machine-specific: the HIP toolkit is taken from
# ROCM_HOME, from the usual /opt/rocm* locations, or from the hipcc on PATH.
#
#   scripts/rocm_native_env.sh python benchmarks/validate_native.py
#   scripts/rocm_native_env.sh python benchmarks/benchmark.py --native
#
# The Python environment must use a ROCm build of PyTorch (torch.version.hip is
# not None). See docs/native-build.md for the prerequisites.
set -euo pipefail

if [ -z "${ROCM_HOME:-}" ]; then
  for candidate in /opt/rocm /opt/rocm-*; do
    if [ -x "$candidate/bin/hipcc" ]; then
      ROCM_HOME="$candidate"
      break
    fi
  done
fi

if [ -z "${ROCM_HOME:-}" ] && command -v hipcc >/dev/null 2>&1; then
  # /usr/bin/hipcc -> /usr, /opt/rocm-7.1.1/bin/hipcc -> /opt/rocm-7.1.1
  ROCM_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v hipcc)")")")"
fi

if [ -z "${ROCM_HOME:-}" ]; then
  echo "[rocm_env] hipcc not found; the native extension will not compile." >&2
else
  export ROCM_HOME
  export PATH="$ROCM_HOME/bin:$PATH"
fi

# hipcc takes clang-style fast math, and the warp-sync builtin has to stay off:
# the kernels rebuild 32-lane shuffles inside a 64-wide wave with explicit
# masks instead of relying on the builtin's CUDA-sized assumptions.
#
# The CUDA flags start from the host flags so that extra include directories
# (a Python installation without a -devel package, for instance) apply to both
# compilers; anything already present in NEUROSIM_CUDA_FLAGS wins.
: "${NEUROSIM_CUDA_FLAGS:=${NEUROSIM_HOST_FLAGS:--O3}}"
case " $NEUROSIM_CUDA_FLAGS " in
  *" -ffast-math "*) ;;
  *) NEUROSIM_CUDA_FLAGS="$NEUROSIM_CUDA_FLAGS -ffast-math" ;;
esac
case " $NEUROSIM_CUDA_FLAGS " in
  *" -UHIP_ENABLE_WARP_SYNC_BUILTINS "*) ;;
  *) NEUROSIM_CUDA_FLAGS="$NEUROSIM_CUDA_FLAGS -UHIP_ENABLE_WARP_SYNC_BUILTINS" ;;
esac
export NEUROSIM_CUDA_FLAGS

exec "$@"
