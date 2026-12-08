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

`benchmarks/dendritic_training.py` generates teacher trajectories from the same
soma--dendrite--adaptation model family and compares `synapse_only` with
`joint_synapse_and_dynamics`. `synapse_only` is the fixed-dynamics baseline:
the soma, dendrite and adaptation parameters remain at their initial values,
while canonical sparse synapses are trainable. The joint variant additionally
trains the constrained compartment parameters. Each replicate uses a distinct
graph/training seed; evaluation changes the deterministic input phase while
holding that replicate's graph and teacher parameters fixed. This is a
phase-shifted teacher-trace test, not independent biological data. The JSON
records per-seed and aggregate losses, source SHA256 values, loss histories and
state ranges.

~~~powershell
python benchmarks/dendritic_training.py --device cpu --epochs 20 --seeds 17,23,31 --output runs/mainline/dendritic-training-heldout.json
~~~

The default protocol uses three CPU seeds. For the CUDA replication, use a
separate output path:

~~~powershell
python benchmarks/dendritic_training.py --device cuda --epochs 20 --seeds 17,23,31 --output runs/mainline/dendritic-training-heldout-cuda.json
~~~

The three-seed CUDA run lowered phase-shifted test task MSE in all seeds versus
the fixed-dynamics baseline (mean paired reduction 70.6%, population SD 1.8
percentage points). Its tracked raw output and source hashes are in
[the CUDA JSON](../results/raw/mainline/dendritic_training_heldout_cuda.json).
CPU and CUDA use different dtypes (float64 vs. float32) and learning rates
(0.02 vs. 0.01), so report the two device results separately rather than
pooling them. A prior four-epoch CUDA smoke did not improve loss; the longer
protocol is the relevant multi-seed result. This is a training-method study,
not a language-model, biological-fit or task-accuracy result.

In the recorded three-seed CPU run, joint training lowered the phase-shifted
test task MSE in all seeds versus the fixed-dynamics baseline (mean paired
reduction 66.9%, population SD 2.2 percentage points). The [raw per-seed output
and source hashes](../results/raw/mainline/dendritic_training_heldout_cpu.json)
are tracked. The independent CUDA result is documented above. Treat both as
small synthetic-method results, not evidence of biological generalization.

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
