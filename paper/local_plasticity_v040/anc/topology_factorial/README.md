# Topology factorial evidence

All 1,536 trajectories belong to the new fixed-sign factorial. Each of the 32 NPZ files contains four paired weight/input fixtures, initial and five phase weight snapshots, three D1 probe means at five stages, and update/scaling clipping counts. The three probes are no cue, cue A, and cue B. The JSON sidecars record cell order and neural-state hashes. The first two wirings in each family include full state/probe replay checks for one fixture each. `evidence/protocol.json` records the design and frozen source hashes.

## Recompute the manuscript's topology results

From this directory with Python 3.12, NumPy 2.2.6 and SciPy 1.16.3:

```text
python analyze_topology.py evidence --output topology_recomputed.json
```

With Matplotlib 3.9.3, pass `--figure topology_recomputed.pdf` to regenerate the figure. Compare `topology_recomputed.json` with `topology_statistics.json`. The endpoint observations are phase weights and D1 probe means. The latter are averaged over ticks 16–79 and recipient units 8–15. All five signed cue contrasts and clipping totals are retained in the computed summary.

## Regenerate learning trajectories

Use a fresh extraction of the `v0.3.0` [reproducibility archive](https://github.com/zxcAsD01-d/Neurosim-GPU/releases/download/v0.3.0/neurosim-gpu-v0.3.0-reproducibility.zip). In addition to the analysis dependencies, generation used Numba 0.65.0 and PyTorch 2.12.0; generation runs on the CPU. Copy only `evidence/protocol.json` into a fresh results directory before running:

```text
python topology_factorial.py run --release PATH_TO_EXTRACTED_RELEASE --out PATH_TO_FRESH_RESULTS --workers 4
python analyze_topology.py PATH_TO_FRESH_RESULTS --output topology_regenerated.json
```

The run checks the recorded source hashes and first reproduces six archived reference cases. The new experiment sampled 16 dense and 16 balanced sparse 32-unit wirings. The four Holm-adjusted sign tests use the wiring as the independent unit, averaging over the four paired fixtures. The designation of the primary endpoint follows the local protocol recorded before generation.

## Receptor-stratified descriptive analysis

Run `python receptor_analysis.py evidence receptor_recomputed.json` and compare with `receptor_summary.json`. The analysis groups the positive uncued projections by recipient receptor class. Cap fractions are measured at the final phase snapshot using an absolute tolerance of 1e-12 against the efficacy limit of 0.2. The subgroup analysis was added after the primary factorial results.

## Shared-schedule replay (exploratory)

`yoked_design.json` describes the comparison at κ=0.02. Reconstruct the published endpoint differences with `python yoked_scaling.py --output check.json`. Regenerate all 512 donor recordings, 512 self-replays and 512 cross-rule trajectories with `python yoked_scaling.py --regenerate NEW_DIRECTORY --output regenerated.json` using Numba 0.65.0. The destination directory must not already exist. `python verify_yoked.py` provides an independent 64-trajectory NumPy validation. Donors are reused observations, not new statistical units.

Each `yoked/*.npz` stores `cross_weights` in fixture × rate × donor × phase × edge order, and 16 schedule hashes in fixture × rate × donor order. A donor index of 0 means additive multipliers applied to soft updates; index 1 means soft multipliers applied to additive updates. The columns of `yoked_summary.json` are closed-loop drift difference, shared additive schedule and shared soft schedule. Summary values may exhibit floating-point roundoff on other machines. Compare the arrays numerically; container hashes also depend on serialization.
