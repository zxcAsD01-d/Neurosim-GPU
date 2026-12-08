# Training the biological mainline

The primary training path is the differentiable three-state simulator, not the
NeuroLM or another recurrent-language-model objective. The entry point is
`neurosim_gpu.DendriticTrainer`. It trains a fixed sparse topology with soma
activity, dendritic activity and slow adaptation updated on every tick.

## What is optimized

`DendriticTrainer` keeps one optimizer-owned source-major synapse vector. The
destination-major CSR values are created by a fixed index permutation, so the
forward pass and gradient refer to the same canonical synapses. Optional
dynamic parameters are optimized through constrained transforms:

- soma leak `alpha` and dendritic/adaptation decay remain in `[0, 1)`;
- dendritic coupling remains in `[0, 1]`;
- gain and adaptation strength remain non-negative;
- synapses are projected to configured bounds after every optimizer step;
- sign preservation can keep excitatory/inhibitory edge identity fixed.

The objective combines a target state-trace loss with explicit regularizers:
homeostatic mean activity, dendritic smoothness, adaptation smoothness, and
optional synaptic L1/L2 penalties. These are numerical priors for a stable
simulator, not claims of calibration to a biological cell type.

## Reproducible protocol

`benchmarks/dendritic_training.py` generates a teacher trajectory from the same
soma--dendrite--adaptation model family and compares `synapse_only` with
`joint_synapse_and_dynamics`. It records the seed, graph size, target summary,
optimizer configuration, source SHA256 values, loss history and state ranges.

```powershell
python benchmarks/dendritic_training.py --device cpu --epochs 20 `
  --output runs/mainline/dendritic-training.json
```

For CUDA, use the same command with `--device cuda`. This is a training-method
study, not a language-model or task-accuracy result.

## Boundaries

- Native fused kernels are inference paths; differentiable training uses the
  reference matrix runtime.
- Dopamine, eligibility and structural plasticity remain separate mechanisms.
  Their integration with the dendritic native core is a later experiment.
- The model is a rate-based compartmental surrogate. It does not implement
  conductance-based membrane equations, ion channels, calcium dynamics or
  experimentally fitted morphology.
- Teacher-trace fitting validates optimization plumbing and stability only; it
  is not biological validation.
