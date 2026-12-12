# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-13

- Add `neurosim_gpu.metrics.efficacy_drift` for batched endpoint comparisons.
- Publish the 32-wiring factorial, receptor analysis and exploratory shared-schedule replay, including saved arrays and a separate NumPy verification path.
- Add a portable, read-only audit with source digests and protocol consistency checks. Preserve the v0.3.0 reference archive and distinguish its results from the new study.
- Link bilingual study documentation, maintenance conventions and experiment standards.

## [0.3.0] - 2026-12-10

### Local plasticity and reproducible research

- Publish dendritic three-factor, centered, homeostatic and typed/soft-bound
  runtimes with checkpoint and regression coverage, plus a separate conductance
  reference module. No calibrated biological mechanism or CUDA plasticity-training
  acceleration is claimed.
- Add optional observed dendritic/adaptation training losses and fix empty-edge
  regularization NaNs.
- Archive a reviewed 19-page manuscript and compact/full reproduction assets.
- Record fixed-topology, dose/scaling and exploratory-decoder limitations;
  retain AI-assistance disclosures and existing license boundaries.
- Update package, lock and citation metadata to 0.3.0.

### Earlier mainline changes since 0.2.0


### Label Core inference publication — 2026-11-30

- Publish the archived, maintained NeuroSim Label Core route under emotion/label_core:
  inference-only API/CLI, batched and incremental state, a synthetic example and
  three SHA256-checked Safetensors weights with explicit fixed topology in GitHub.
- Preserve original parameters/readout equations and historical aggregate reports;
  no training scripts, private conversations or optimizer state are distributed.
- Update Chinese/English landing READMEs, repository navigation, documentation
  ownership and license boundaries. Label Core retains CC BY-NC 4.0; NeuroLM's
  independent MIT scope and Hugging Face weights are unchanged.

### Added

- AMD ROCm support for the native kernels. `warp_sum` and the compartmental
  reduction re-create 32-lane shuffle groups inside a 64-wide AMD wave, the
  compartmental e4m3 weights are decoded by hand because HIP's fp8 type is the
  FNUZ variant, `scripts/rocm_native_env.sh` selects the HIP toolkit and compile
  flags, and `docs/native-build.md` documents the build. Validated on gfx1201
  (Radeon RX 9070 series) with PyTorch 2.10.0+rocm7.0.

### Changed

- Promote the verified soma/dendrite/adaptation core to the recommended project
  mainline in both READMEs, onboarding and documentation navigation. Keep older
  point-neuron APIs and measurements as explicitly labeled baselines.
- Separate integrated core capabilities from chemistry/development extensions
  and Cortex-LM; remove stale test counts and completed wheel-packaging roadmap work.

### Added

- Optional NeuroBody servo experiment using public soma/dendrite/adaptation
  equations, persistent three-state TBPTT, source-sign constraints, reproducible
  runner seeds, legacy CSR checkpoint restoration and regression tests.
- Archived offline control comparisons and a failure review; the new model has
  not demonstrated an advantage over PD, and viewer integration remains open.

- `python -m neurosim_gpu.simulate`: an explicit reference/native, matrix/PELS
  inference runner with complete runtime checkpoints and JSON diagnostics.
- Runner tests for three-state execution, zero-threshold parity, matrix/PELS
  checkpoint continuation, output records and invalid-option rejection.
- Six-panel native CUDA activity comparison for continued versus withdrawn
  input, with a reproduction script and measured traces.
- FP16 CSR propagation and FP8/NVFP4 quantization-aware training for the three-state
  reference runtimes, plus compressed-weight inference in the fused CUDA matrix
  runtime. The CLI selects the mode with `--precision` and reports the execution path.
- Reproducible precision benchmarks with synchronized timings, payload sizes,
  GPU allocator measurements, trajectory errors and gradient probes.
- Long-horizon precision drift probe with same-backend FP32 controls, three
  input/dynamics scenarios, sampled three-state errors and seed-range figures.

### Fixed

- NeuroBody's error-to-motor flag now gates both explicit graph edges and the
  direct error readout. Checkpoints preserve the independent Dale constraint.

- Preserve whether a PELS current needs refreshing when resuming a checkpoint
  taken immediately after a sparse weight update.
- Cache the immutable NVFP4 format tables on device, avoiding per-tick constant
  copies and allowing warmed quantization to participate in CUDA graph replay.

## [0.2.0] - 2026-11-17

### Added

- Optional dendritic compartment and slow activity-adaptation dynamics, separate
  somatic/dendritic drives, heterogeneous time constants, matrix/PELS runtimes,
  complete state checkpointing and a dated 2025–2026 research review.
- `NativeDendriticMatrixRuntime`: one fused CUDA launch for CSR propagation and
  all three neuron states; 8/16/32-lane row reductions, strided/broadcast drives.
- `NativeDendriticPELSRuntime`: two CUDA launches for local state advance and
  event scatter, with no per-tick host count. Both native paths use the
  differentiable reference whenever gradients are requested.
- Reproducible same-model FP32 performance measurements through approximately
  25M edges, profiler kernel counts and transient allocation measurements.
- Regression coverage for long rollouts, input layouts, state retention,
  parameter/drive/synaptic gradients, non-default streams and checkpoint resume.

### Changed

- Wheels now include CUDA sources for optional local JIT compilation.
- Package and citation version are 0.2.0. Existing point-neuron equations and
  their published performance measurements retain their original meaning.

### Limits

- Accelerated compartment kernels are CUDA FP32 inference paths. Training
  falls back to PyTorch; this release does not claim training acceleration.
- Nonzero PELS thresholds can produce different emission schedules under FP32
  rounding. Reported empirical errors are not formal trajectory-error bounds.
- The neuron model remains an uncalibrated rate surrogate, not a biological fit.

## Changes already present before 0.2.0

### Added

- Cortex-LM pipeline: Qwen3-0.6B keeps its first 3 and last 2 blocks, the middle
  23 blocks are replaced by a 1024-neuron dense recurrent core initialised from
  the removed blocks' linearised residual maps. Includes JSON configs, streaming
  JSONL corpus loading, checkpoints, dry-run/training/evaluation CLIs and
  regression tests. A short training run on a MiniMind subset is included as an
  artifact, not as a language-capability claim.

### Changed

- Minimum Python is now **3.10**; CI covers 3.10 and 3.12.
- Updated `filelock` to 4.2.4 and `setuptools` to 84.2.1 (security advisories), and
  updated the CI actions to `actions/checkout@v4` and `actions/setup-python@v5`.

## [0.1.0] - 2026-10-26

Initial public prototype.

### Added

- Fixed-topology sparse core: canonical source-major edges, destination CSR
  view, weight versioning and duplicate-edge coalescing.
- Runtimes: `MatrixRuntime`, `HybridPELSRuntime` (persistent current),
  `DenseOracle`, plus native fused matrix and event runtimes.
- CUDA/C++ extension: fused advance, canonical SpMM and step, PELS event step,
  eligibility and dopamine-gated weight updates, pointwise training adjoint.
- Regional dopamine model: tonic/burst/dip chemistry, volume-weighted diffusion,
  uptake, transport delay, D1/D2 occupancy, TD-RPE and multirate boundaries.
- Three-factor plasticity: neuron traces, per-edge eligibility, sign-preserving
  dopamine-gated updates (exact for batch 1, `[B, M]` offline variant).
- Delayed multi-channel communication, bounded 3-D migration and
  candidate-only structural formation/pruning primitives.
- Multi-rate scheduler with a topology-boundary transaction, runtime and
  communication checkpoints, and a deterministic replay/continual-learning
  controller.
- Gomoku environment and a CNN versus sparse-brain supervised probe.
- Task-level experiment suite: MNIST digit recognition and inverted-pendulum
  stabilisation (105 grid runs), with a written report and aggregate tables.
- Documentation system under `docs/` (scope, contracts, measurements,
  validation, status, release verification) and a link checker in CI.

### Known limitations

- The 125M-edge prebuilt topology point has not been executed end to end.
- Automatic matrix/event switching has no device-side selector; the native paths
  are fixed choices.
- The native training adjoint is pointwise (analytic local backward), not a
  whole-rollout custom adjoint.
- Eligibility scanning keeps the event path from being end-to-end sparse.
- Structural change is a tested primitive, not a live developmental runtime.
- No biological validation; parameters are not calibrated to recordings.
