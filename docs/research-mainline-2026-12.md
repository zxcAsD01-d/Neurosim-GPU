# Research mainline — 2026-12-08

This branch implements the current project direction: neural simulation first,
with a more biologically structured soma--dendrite--adaptation core and GPU
systems work supporting that core. NeuroLM, Cortex-LM and Label Core remain
independent routes and are not used as evidence for the mainline simulator.

## Completed in this pass

1. Read and adopted the paper-boundary proposal: the core paper should measure
   sparse compartmental simulation, fused GPU execution, event propagation,
   numerical fidelity and long-horizon stability.
2. Added `DendriticTrainer`, which optimizes canonical sparse synapses and can
   jointly optimize constrained leak, gain, dendritic decay, adaptation decay,
   dendritic coupling and adaptation strength.
3. Added homeostatic activity, dendritic/adaptation smoothness and synaptic
   regularizers. These are explicit numerical priors, not biological fitting.
4. Added `benchmarks/dendritic_training.py` for synapse-only versus joint
   synapse/dynamics training with seed, protocol and source hashes.
5. Added `benchmarks/activity_rate_sweep.py`, which calibrates thresholds by
   running the full reference PELS state machine, records sampled activity vs.
   threshold to audit the search assumption, and reports native latency and
   trajectory error. Timing order is balanced across matrix-first and
   PELS-first repeats.
6. Added regression tests for differentiability, bounded parameters, sign
   preservation, horizon handling and finite training.

## Verified on 2026-12-08

- Core suite (`tests/`): `226` passed, `12` skipped, `52` subtests passed.
- Native compartment suite: `12` tests passed on the RTX 5070 Laptop GPU.
- Paper structural/link checks passed.
- Repository-wide `pytest` collection still fails when it reaches the separate
  Label Core and NeuroLM tests because those optional packages are not installed;
  this is distinct from the passing mainline `tests/` suite above.
- Initial single-seed CPU training smoke: 64 neurons, 512 candidate edges, batch 4, 32 ticks,
  20 epochs. Joint training reduced total loss from `3.82e-5` to `7.34e-6`;
  synapse-only reduced it to `2.42e-5`. This is a controlled method check,
  not biological validation.
- Earlier CUDA training smoke: 128 neurons, 2,048 candidate edges, batch 2,
  16 ticks and 4 epochs. That short run did not improve total loss; it remains a
  negative short-run result, separate from the longer protocol below.
- Three-seed CUDA training protocol: N=64, M=512 candidate edges, batch 4,
  32 ticks and 20 epochs. Joint training lowered phase-shifted test MSE in all
  three seeds versus synapse-only training; mean paired reduction was 70.6%
  (population SD 1.8 percentage points). CUDA uses float32 and learning rate
  0.01; CPU uses float64 and 0.02, so device results are not pooled.
- Repeated CUDA activity-rate scans use seed 23, batch 1, the same graph and
  input protocol per comparison, balanced timing order, and exact matrix-path
  trajectory references. On N=512/M=4,068 and N=4,096/M=65,416, median PELS
  speedups were below 1 at all tested rates (about 0.63–0.69×). On
  N=50,000/M=999,787, PELS reached 1.57–1.69× at observed edge activity
  0.8–20.6%, was near parity at 51.9% (1.01×), and fell to 0.62× at 100%.
  This supports a scale- and activity-dependent operating region, not a general
  PELS advantage. The exploratory crossover is near 50% for this graph/device;
  it is not a universal threshold.
- At N=50,000, the measured 64-tick state RMSE rose as activity was reduced:
  about 7.2e-3 at a 1% target (observed 0.79%), 2.3e-3 near 5%, and 6.1e-4
  near 20%. These are finite-horizon observations, not formal error bounds.
- A short 32-tick calibration probe showed a small local non-monotonic change
  near the 5% target; the 64-tick probe's sampled points were monotone. The
  script reports sampled monotonicity but does not claim a globally monotone
  threshold/activity relation. The short-probe raw JSON is
  [archived here](../results/raw/mainline/activity_rate_n512_short_calibration.json).
- The raw JSON, with source hashes and per-repeat timings, is preserved under
  `results/raw/mainline/`. These pilot runs use one RTX 5070 Laptop GPU and
  random fixed-topology graphs; other graph families and devices remain open.

## Next experiments

1. Extend the activity crossover study to N=166,000 and 500,000, multiple
   degree distributions, batch sizes, and at least three repeats on an idle
   GPU. Treat the current crossover as exploratory until then.
2. Expand training-method tests beyond the initial CPU/CUDA three-seed result:
   optimizer and regularizer ablations, longer horizons and more seeds under a
   locked synthetic protocol. Follow with an explicit external/recording-derived
   target before making any biological-fit claim.
3. Keep the dendritic trainer separate from the historical point-neuron
   training ratio. Add it to a precision/training comparison only after
   multi-configuration CUDA replication.
4. Integrate dopamine/eligibility with the dendritic state contract only as a
   separate ablation, preserving causal update order and reporting the cost of
   full-edge eligibility scans.
5. Keep the paper unchanged until these new experiments are regenerated and
   independently checked; no new result is silently inserted into the existing
   PDF.

## Held-out training result

The three-seed CPU protocol used N=64, M=512 candidate edges, batch 4,
32 training ticks, 32 phase-shifted test ticks and 20 epochs. Within each seed,
the test schedule changes input phase while holding graph and teacher parameters
fixed; this is a synthetic teacher-trace transfer test, not biological data.

| Variant | Train task MSE | Held-out task MSE | Held-out task MSE std |
|---|---:|---:|---:|
| Synapse only | 2.115e-5 | 1.790e-5 | 3.984e-7 |
| Joint synapse + dynamics | 3.765e-6 | 5.935e-6 | 4.546e-7 |

The joint variant reduced phase-shifted test task MSE relative to the
fixed-dynamics baseline in all three seeds; mean paired relative reduction was
66.9% (population SD 2.2 percentage points). This supports the training method
only within this controlled synthetic teacher-trace protocol: the teacher is
synthetic, the topology is fixed, and no experimental recordings were used.

The CUDA protocol used the same N/M, batch, tick count and epoch count, but
float32 and learning rate 0.01 rather than CPU float64 and 0.02. Its mean
phase-shifted test task MSE was 1.821e-5 for synapse-only and 5.345e-6 for joint
training; relative reduction was positive in all three seeds, averaging 70.6%
(population SD 1.8 percentage points). Raw CPU and CUDA artifacts are
[here](../results/raw/mainline/dendritic_training_heldout_cpu.json) and
[here](../results/raw/mainline/dendritic_training_heldout_cuda.json).

## Activity crossover pilot results

Measurements below compare native PELS with the fused native matrix path on the
same GPU. Speedup is matrix latency divided by PELS latency; values above 1
favor PELS. Each row is a single fixed random graph and seed, not a population
estimate. Errors are maxima over 64 measured ticks against the exact reference
matrix trajectory.

| N / edges | Target activity | Observed activity | Median speedup | State RMSE | Max abs error | Repeats |
|---|---:|---:|---:|---:|---:|---:|
| 4,096 / 65,416 | 5% | 4.98% | 0.644× | 2.28e-3 | 1.13e-2 | 5 |
| 4,096 / 65,416 | 20% | 19.98% | 0.636× | 6.39e-4 | 3.40e-3 | 5 |
| 4,096 / 65,416 | 50% | 49.12% | 0.689× | 1.87e-4 | 1.01e-3 | 5 |
| 50,000 / 999,787 | 20% | 20.62% | 1.586× | 6.12e-4 | 3.27e-3 | 5 |
| 50,000 / 999,787 | 35% | 35.96% | 1.286× | 2.83e-4 | 1.43e-3 | 5 |
| 50,000 / 999,787 | 50% | 51.95% | 1.007× | 1.68e-4 | 9.37e-4 | 5 |
| 50,000 / 999,787 | 65% | 67.09% | 0.843× | 8.9e-5 | 5.31e-4 | 5 |
| 50,000 / 999,787 | 80% | 81.26% | 0.745× | 3.4e-5 | 2.25e-4 | 5 |
| 50,000 / 999,787 | 100% | 100% | 0.622× | <1e-8 | <1e-7 | 5 |

The five-repeat crossover command is:

~~~powershell
python benchmarks/activity_rate_sweep.py --neurons 50000 --edges 1000000 --batch 1 --calibration-steps 32 --steps 64 --warmup 16 --repeats 5 --rates 0.2,0.35,0.5,0.65,0.8,1.0 --output runs/mainline/activity-rate-sweep-n50000-crossover-v9.json
~~~

The N=50,000 low-activity 3-repeat pilot additionally measured 0.79% actual
activity and 1.686× speedup for the 1% target, with state RMSE 7.20e-3 and max
absolute error 3.90e-2; the 5% target measured 5.08%, 1.569×, 2.25e-3 RMSE and
1.17e-2 max error. See the raw [N=512](../results/raw/mainline/activity_rate_n512_m4096.json),
[N=4,096](../results/raw/mainline/activity_rate_n4096_m65536.json),
[N=50,000 low-activity](../results/raw/mainline/activity_rate_n50000_m1m_low_activity.json),
and [N=50,000 crossover](../results/raw/mainline/activity_rate_n50000_m1m_crossover.json)
artifacts. The difference in repeat counts is stated rather than pooled away.
