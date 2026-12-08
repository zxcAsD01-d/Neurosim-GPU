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
5. Added `benchmarks/activity_rate_sweep.py`, which calibrates thresholds from
   exact matrix deltas and reports actual activity, native latency and error for
   target rates.
6. Added regression tests for differentiability, bounded parameters, sign
   preservation, horizon handling and finite training.

## Verified on 2026-12-08

- Full Python suite: `238` tests passed, `12` skipped.
- Native compartment suite: `12` tests passed on the RTX 5070 Laptop GPU.
- Paper structural/link checks passed.
- CPU training smoke: 64 neurons, 512 candidate edges, batch 4, 32 ticks,
  20 epochs. Joint training reduced total loss from `3.82e-5` to `7.34e-6`;
  synapse-only reduced it to `2.42e-5`. This is a controlled method check,
  not biological validation.
- CUDA training smoke: 128 neurons, 2,048 candidate edges, batch 2, 16 ticks,
  4 epochs. The short run did not improve the total loss; it is retained as a
  negative smoke result rather than being presented as a success.
- Calibrated activity smoke: 512 neurons, 4,096 candidate edges, batch 1. The
  direct state-machine calibration measured `4.1%` actual activity for a `5%`
  target and `17.1%` for a `20%` target. At the 5% point native PELS reached
  `1.11x` matrix speedup; at 20% it was approximately parity. The same
  protocol on this small graph therefore does not support a universal event
  advantage: graph scale, activity and scatter overhead must be reported
  together.

## Next experiments

1. Run the calibrated activity sweep at `N={4096,50000,166000}`, multiple
   degree distributions and three repeats on an otherwise idle GPU.
2. Run three-seed training with held-out input schedules and compare
   synapse-only, joint dynamics and fixed-dynamics baselines.
3. Add the dendritic trainer to the precision/training protocol only after the
   baseline is stable; do not mix its numbers with the historical point-neuron
   training ratio.
4. Integrate dopamine/eligibility with the dendritic state contract only as a
   separate ablation, preserving causal update order and reporting the cost of
   full-edge eligibility scans.
5. Keep the paper unchanged until these new experiments are regenerated and
   independently checked; no new result is silently inserted into the existing
   PDF.
