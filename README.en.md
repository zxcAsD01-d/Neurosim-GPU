# NeuroSim GPU

[![CI](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/ci.yml/badge.svg)](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/ci.yml)
[![NeuroLM CI](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/neurolm.yml/badge.svg)](https://github.com/zxcAsD01-d/Neurosim-GPU/actions/workflows/neurolm.yml)
[![Engine: CC BY-NC 4.0](https://img.shields.io/badge/engine-CC--BY--NC--4.0-blue.svg)](LICENSE)
[![NeuroLM: MIT](https://img.shields.io/badge/NeuroLM-MIT-green.svg)](llm/neurolm/LICENSE)
[![NeuroLM weights](https://img.shields.io/badge/NeuroLM-Hugging%20Face-yellow.svg)](https://huggingface.co/zxcAsD01/NeuroLM)

**English** | [中文](README.md)

**GPU-first neural computing research: a sparse neural simulation engine, the NeuroLM recurrent language model, and the Label Core emotion-state model.**

The engine uses soma–dendrite–adaptation dynamics, matrix/PELS propagation, fused CUDA/ROCm inference and complete runtime-state checkpoints.
The independent `llm/neurolm/` package provides three-state cortex units, hippocampus-inspired memory, incremental inference, training code and public weights.
The separate `emotion/label_core/` package provides inference-only code and three weights directly in this repository.
Install each route separately. The engine, Label Core and historical Cortex-LM retain their CC BY-NC 4.0 scope; NeuroLM code, documentation and its published weights use MIT.

Stable engine release: [v0.3.0](https://github.com/zxcAsD01-d/Neurosim-GPU/releases/tag/v0.3.0), including the unified CLI, reduced-precision inference and local-plasticity research components.
The [reviewed manuscript source and reproduction guide](paper/local_plasticity_v030/README.md) accompany this release; full observations and Python distributions are Release assets.

> The simulation engine is an uncalibrated rate surrogate, not a whole-brain, spiking or ion-channel model.
> “Best mainline” means the current verified complete neural core and optimized implementations,
> not a universal speed winner. Use reference matrix as the numerical baseline and native matrix
> as the starting point for CUDA FP32 inference. Select PELS using measured activity and error.

## Repository map

- **NeuroSim-GPU engine:** the quick start below and [mainline guide](docs/mainline.md).
- **NeuroLM / MiniMind (MIT):** [Chinese documentation and code](llm/neurolm/README.md), [Hugging Face weights](https://huggingface.co/zxcAsD01/NeuroLM).
- **NeuroSim Label Core:** [Inference-only code and three GitHub weights](emotion/label_core/README.md), [results and limits](emotion/label_core/docs/RESULTS.md).
- **Other and historical routes:** [LM index](llm/README.md), [repository map](PROJECTS.md).

## NeuroSim Label Core: emotion-state inference

This archived research route remains maintained. It consumes 96D motivation/emotion/behavior labels and 23 event features,
using the actual NeuroSim-GPU soma/dendrite/adaptation core to predict the next SELF labels and a speaking probability.
It needs an upstream labeler for raw text and does not generate replies. Its inputs and weights are independent of NeuroLM.

~~~bash
python -m pip install -e . -e emotion/label_core
python -m neurosim_label_core --input emotion/label_core/examples/synthetic_events.json
~~~

The default `scale-1024` has 1,024 neurons, 24,070 synapses and 200,362 parameters; `v2-512` and historical `v1-512` are also included.
**All three tensor-only weights, including fixed topology, ship directly in GitHub (about 1.04 MiB total), with SHA256 checks.**
The package contains inference code, synthetic examples and aggregate reports; no training entrypoints or raw conversations.
CPU/CUDA FP32, batched sequences and incremental sessions are supported. Historical held-out-group results were 58.03% mean top-1 and 0.7563 speaking AUROC;
these measure teacher-label prediction, not human emotion or text QA ability.

[Chinese guide and input contract](emotion/label_core/README.md) · [Results and limitations](emotion/label_core/docs/RESULTS.md) ·
[Publication validation](emotion/label_core/reports/release_validation.json)

## NeuroLM / MiniMind: recurrent language model

The current Chinese language-model route processes tokens using fixed-size internal state, without Transformer self-attention or a historical KV cache.
Interactive inference consumes only new input each turn; cortical states, hippocampal matrices and causal convolution buffers carry information from earlier tokens.

| Component | HQ / memory-v2 architecture |
|---|---|
| Parameters and tokenizer | 77,721,665 parameters (about 77.72M); 16,384-token ByteLevel BPE vocabulary |
| Input and output | 1,024-dimensional shared bus; tied input embedding and vocabulary output weights |
| Cortex | 12 × 512 = 6,144 three-state units maintaining `soma / dendrite / adaptation` |
| Hippocampus-inspired memory | 4 × 512 = 2,048 functional units; decayed Delta Rule CA3 matrices and causal q/k convolution buffers |

### Download weights and run inference

Linux / NVIDIA CUDA and Python ≥3.10 are recommended. From the repository root, after installing PyTorch for your hardware:

```bash
python -m pip install -e './llm/neurolm[cuda]'
python llm/neurolm/scripts/download_weights.py --variant chat-hq --output-dir weights
python -m neurolm.chat --model weights/chat-hq --device cuda --prompt '你好'
```

Omit `--prompt` for an incremental conversation; `/reset` clears internal state and `/quit` exits.
For the slower CPU path, omit `[cuda]` during installation and use `--device cpu` for inference.
Engine ROCm support does not establish ROCm validation for NeuroLM's Triton training path.

The [Hugging Face model repository](https://huggingface.co/zxcAsD01/NeuroLM) contains **14 stage snapshots**.
Use `chat-hq` by default; the new `memory-v3.1-best` and earlier v1/v2 releases are experimental memory checkpoints and have not replaced it.
The downloader pins the weights commit and verifies SHA256. Use `--list` to see variants; see the [weight manifest](llm/neurolm/src/neurolm/assets/weights.json).

### Current evidence and limits

Earlier memory-v1/v2 continuation training improved some memory diagnostics but worsened general-language and HQ-response perplexity, so it is not an overall capability improvement.
The original HQ and v1/v2 weights were trained with state reset between independent 1,024-token samples. The new [Memory v3 research route](llm/neurolm/docs/MEMORY_V3.md) carries states and gradients across chunks within a long sample; v3.1 is now available as a separate experimental variant.
A new 1,200-step v3.1 experiment preserved language perplexity under its fixed protocol and showed partial item recall dependent on hippocampal state. Exact numerical QA and reliable 16K/32K memory remain unsolved.
The cortex and hippocampus names describe biological inspiration. Current evidence does not establish brain equivalence, spontaneous thought or reliable exact long-term recall.
The model does not yet integrate the engine's arbitrary structural rewiring; 3D migration currently updates coordinate metadata only.

[Chinese documentation](llm/neurolm/README.md) · [Architecture and incremental state](llm/neurolm/docs/ARCHITECTURE.md) ·
[Training](llm/neurolm/docs/TRAINING.md) · [Evaluation](llm/neurolm/docs/RESULTS.md) ·
[Release validation](llm/neurolm/reports/release_validation.json) · [Independent MIT license](llm/neurolm/LICENSE)

## Recommended stack

| Layer | Implementation | Contract |
|---|---|---|
| Neuron | `DendriticDynamics` | Soma `s`, signed dendrite `d`, slow adaptation `a`; separate external drives |
| Correctness/training | `DendriticMatrixRuntime` | Differentiable CPU/CUDA reference, no thresholded propagation |
| GPU inference starting point | `NativeDendriticMatrixRuntime` | One CUDA/HIP kernel for propagation and all three states, with four weight formats |
| Event optimization | `NativeDendriticPELSRuntime` | Two kernels; explicit threshold, approximate when nonzero |
| Event reference | `DendriticPELSRuntime` | Emission/current semantics; portable propagation is not a speed guarantee |
| Recovery | Checkpoints, JSON config, fixed seed | Three states, plus PELS emitted state/current/threshold |

Point-neuron APIs (`Dynamics`, `MatrixRuntime`, etc.) remain compatible baseline and historical
experiment paths. Promoting the new model does not silently change equations or checkpoint types.

## Quick start: the complete neural core

From the current checkout, with Python ≥3.10 and PyTorch ≥2.7:

```powershell
python -m pip install -e .
python -m neurosim_gpu.simulate --steps 100 --output runs/mainline/cpu.json
```

Defaults: CPU FP32, non-thresholded matrix reference, all three compartment states.
The summary is a functional diagnostic, not a latency benchmark. CPU needs no compiler.

**CUDA inference starting point**, with CUDA PyTorch and a local build toolchain:

```powershell
scripts\native_env.bat python -m neurosim_gpu.simulate --device cuda --backend native --steps 1000 --output runs/mainline/cuda-matrix.json
scripts\native_env.bat python -m neurosim_gpu.simulate --device cuda --backend native --propagation pels --theta 0.02 --steps 1000 --output runs/mainline/cuda-pels.json
```

Use the helper on Windows/NVIDIA; on Linux/NVIDIA configure CUDA/C++ and run `python -m …` directly.
First use compiles the extension. Build failures are reported, not silently relabeled as native success.
Use `theta=0` for matrix parity; a nonzero threshold is not a trajectory-error bound.

### AMD ROCm quick start (Linux)

With ROCm PyTorch installed and a HIP toolkit at least as new as the one used by PyTorch, run through the build helper:

```bash
scripts/rocm_native_env.sh .venv-rocm/bin/python -m neurosim_gpu.simulate --device cuda --backend native --steps 1000 --output runs/mainline/rocm-matrix.json
```

ROCm PyTorch uses `cuda` as the device argument. The first call compiles the HIP extension. See the [AMD ROCm build guide](docs/native-build.md#amd-rocm-linux) for installation, toolkit setup and validation.

**Save and resume all states**, with the same graph, model, runtime type, precision and parameters:

```powershell
python -m neurosim_gpu.simulate --steps 50 --checkpoint runs/mainline/state.pt
python -m neurosim_gpu.simulate --steps 50 --resume runs/mainline/state.pt --checkpoint runs/mainline/state.pt --output runs/mainline/resumed.json
```

With the same constant inputs this equals 100 continuous ticks. `--steps` counts this invocation's ticks.
Arbitrary external input generators, optimizers and autograd graphs are not saved.

### Python API

```python
import torch
from neurosim_gpu import Dynamics, DendriticDynamics, DendriticMatrixRuntime, random_topology

graph = random_topology(1000, 20_000, device="cpu", seed=0)
soma = Dynamics(torch.full((1000,), 0.72), torch.full((1000,), 0.8))
model = DendriticDynamics.from_time_constants(
    soma, dt=1.0, tau_dendrite=4.0, tau_adaptation=25.0,
    coupling=0.5, adaptation_strength=0.2,
)
runtime = DendriticMatrixRuntime(graph, model, torch.zeros(1, 1000))
for _ in range(100):
    state = runtime.step(drive=0.2, dendritic_drive=0.1)
print(state.shape, runtime.dendritic_state.mean().item(), runtime.adaptation_state.mean().item())
```

Use the reference API for training with `precision="fp16"`, `"fp8"`, or `"nvfp4"`. FP32 native
runtimes fall back to the reference when gradients are needed. Inspect `last_backend` to see the route.
The native compressed-weight path is for inference only.

### FP16, FP8 and NVFP4

```powershell
scripts\native_env.bat python -m neurosim_gpu.simulate --device cuda --backend native --precision nvfp4 --steps 1000
```

FP32 is the default. Native matrix inference decodes compressed weights inside the CUDA/HIP kernel
and uses FP32 multiply-adds. Reference FP16 runs CUDA Half CSR in the forward pass; this reference path
is limited by hipsparse on ROCm, while native FP16 weights are supported. FP8 and NVFP4 use
quantization-aware training with dequantized FP32 sparse multiplication. All reduced-precision
paths update the three compartment states in FP32. Native PELS remains FP32.
See [execution paths, training API and benchmarks](docs/mainline.md#precision-and-benchmarks).

The [long-horizon drift probe](docs/mainline.md#long-horizon-drift) covers stable drive,
slow adaptation with input withdrawal, and sustained recurrent activity. It compares soma,
dendrite and adaptation errors against FP32 within each backend. The default protocol uses
100,000 ticks and three graph seeds; ticks are not biological milliseconds, and sampled
peaks do not bound errors between checkpoints.

## Mainline activity comparison

![Six-panel comparison of continued and withdrawn inputs in the mainline neuron model](results/compartmental_brainwaves.png)

The v0.2.0 native CUDA matrix core warms both conditions for 512 ticks on the same graph
of 1,024 neurons and 20,295 edges. From matching three-state snapshots, it records 4,096 ticks
per condition while continuing the synthetic input or withdrawing both the soma and dendrite inputs.
Mean soma activity in the final 512 ticks was 0.16593 and 0, respectively. The frequency axis uses
a 100 Hz display convention. See the [measurements](results/compartmental_brainwaves.json)
and [reproduction steps](docs/mainline.md#activity-comparison).

## Dynamics

```text
j_t       = W @ s_t                          # W @ s_emit for PELS
d_(t+1)   = rho_d*d_t + (1-rho_d)*tanh(j_t + dendritic_drive_t)
u_t       = (1-c)*j_t + c*d_(t+1) - k*a_t
s_(t+1)   = clip(alpha*s_t + (1-alpha)*gain*tanh(u_t + drive_t), 0, 1)
a_(t+1)   = rho_a*a_t + (1-rho_a)*s_(t+1)
rho       = exp(-dt/tau)
```

All states advance every tick; only soma activity propagates. No emission means persistent current
is retained, not an automatic matrix fallback. Matrix cost is `O(BM+BN)`, storage `O(M+BN)`.
Native PELS scans `B*N` sources and traverses emitting sources' outgoing edges. Example time constants
use arbitrary consistent units, not fitted milliseconds. [Research and equations](docs/neuron-research-2026.md).

## Verified mainline performance: v0.2.0

Same dendritic model, topology, parameters and input, RTX 5070 Laptop, FP32; ms/tick:

| N | Actual M | B | Reference → native matrix | Speedup | Reference → native PELS | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 65,416 | 1 | 0.284 → 0.012 | 23.84× | 0.355 → 0.021 | 17.27× |
| 50,000 | 999,787 | 1 | 0.327 → 0.063 | 5.19× | 0.423 → 0.041 | 10.20× |
| 50,000 | 999,787 | 8 | 0.671 → 0.397 | 1.69× | 0.747 → 0.184 | 4.06× |
| 166,000 | 9,998,214 | 1 | 0.769 → 0.489 | 1.57× | 0.848 → 0.347 | 2.44× |
| 166,000 | 24,988,704 | 1 | 1.444 → 1.094 | 1.32× | 1.541 → 0.964 | 1.60× |

- First profile: **29→1** matrix and **36→2** PELS kernels/tick; extra transient allocation down about **57% / 17%**.
- Matrix max absolute error: `4.47e-7–5.96e-7`. Native PELS versus same-threshold reference: `5.27e-4–5.59e-4`; versus exact matrix: about `0.00386–0.00438`. Observations, not general guarantees.
- PELS denominator is the same-model matrix-delta reference, not the older point-neuron native event kernel. No training, cross-GPU or biological-fit extrapolation.

[Protocol and report](docs/performance-0.2.0.md) · [Raw samples and source hashes](results/compartmental_performance.json).
Older point-neuron SpMM/training/50M-edge numbers stay in [historical performance](docs/performance.md),
not evidence for the new three-state model.

## Validation and reproduction

```powershell
python -m unittest discover -s tests -q
python scripts/check_links.py
$env:NEUROSIM_TEST_NATIVE="1"
scripts\native_env.bat python -m unittest discover -s tests -p test_native_compartmental.py -v
scripts\native_env.bat python benchmarks/compartmental.py --large --profile --output runs/mainline/performance.json
```

v0.2.0 release evidence: **204 CUDA/native tests passed**; memcheck and synccheck each passed
10 tests with zero errors; all PR/main CI jobs passed on Linux/Windows × Python 3.10/3.12 plus docs.
Installed-wheel native smoke, archive contents and six public asset downloads were verified.
Current mainline adds runner tests; use actual discovery counts, not retroactive release claims.
[Verification log](docs/verification.md).

## Mainline versus extensions

| Scope | Status |
|---|---|
| **Mainline core** | Three-state neurons + sparse topology + matrix/PELS + reference/native + checkpoints; [guide](docs/mainline.md) |
| Dopamine/plasticity | Chemistry, D1/D2, eligibility, weight updates, scheduler/replay exist with point-neuron runtimes; not yet unified with the dendritic native-GPU mainline; [API](docs/api.md) |
| Delays/development | Communication, migration, formation/pruning have separate modules/tests; not automatically included in the CLI; [architecture](docs/architecture.md) |
| MNIST/cart-pole/Gomoku | Independent task probes; historical accuracy/control results do not validate the new model; [experiments](docs/experiments.md), [results](results/REPORT.md) |
| NeuroBody | Offline servo adapter uses the public dendritic/adaptation update; viewer not migrated, no PD-beating claim; [source and review](demo/README.md) |
| NeuroLM / MiniMind | Independent MIT recurrent language model with three-state cortex units and hippocampus-inspired memory; [code and weights](llm/neurolm/README.md) |
| NeuroSim Label Core | Independent label-state model, inference only; [GitHub weights and evidence limits](emotion/label_core/README.md) |
| Cortex-LM | Historical LM research, not the core default and not automatically migrated; [subproject](llm/README.md), [report](llm/REPORT.md) |

“Complete” describes the connected core workflow, not a fusion of every experimental module. Next:
jointly validate chemistry/plasticity with compartments, activity sweeps and device-side routing,
training optimization, 125M edges end to end, and task comparisons. CUDA sources already ship in
v0.2.0 wheels; that is no longer open work.

## Navigation and contributing

- [Getting started](docs/getting-started.md) · [Mainline configuration](docs/mainline.md) · [Documentation](docs/index.md)
- [Research](docs/neuron-research-2026.md) · [Native build](docs/native-build.md) · [Scope](docs/scope.md)
- `src/neurosim_gpu/`: core; `csrc/`: kernels; `benchmarks/`: measurements; `experiments/`: tasks; `llm/`: independent LM; `tests/`: regressions.
- [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Citation](CITATION.cff) · [Security](SECURITY.md)

Except for explicitly licensed components such as the [MIT NeuroLM subproject](llm/neurolm/LICENSE), original software that the project rights holders are entitled to license is offered under [CC BY-NC 4.0](LICENSE): attribution and noncommercial use, subject to the full license terms. Indicate modifications when sharing adapted material. Commercial uses outside the license permissions require separate written authorization. See [scope and history](LICENSING.md), [commercial licensing](COMMERCIAL.md) and [third-party notices](THIRD_PARTY_NOTICES.md). Prior grants and third-party rights remain unchanged. This is source-available software under a noncommercial license.

Unrelated to [grasp-lyrl/neurosim](https://github.com/grasp-lyrl/neurosim)
and [neurosim/neurosim](https://github.com/neurosim/neurosim); no performance ranking against them is claimed.
