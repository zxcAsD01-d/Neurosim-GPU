# Activity Scaling Reverses the Effect of Soft Efficacy Bounds on Pooled Drift at Uncued Synapses

**NeuroSim-GPU v0.4.0** · 32 wirings · 1,536 factorial trajectories · 512 exploratory cross-replays.

### Audit this study

Run from this directory with Python 3.12. Use an isolated environment. The first command uses the standard library. The numerical audit reads the archived arrays and writes only into a temporary directory.

```text
python audit.py --hashes-only
python -m pip install numpy==2.2.6 scipy==1.16.3
python audit.py
python audit.py --replay
```

`--replay` also recomputes the closed-loop and cross-rule states for 64 trajectories on two wirings with the vectorized NumPy implementation. Signs refer to soft minus additive. Tests use wiring averages, not individual input draws. The D1/D2 labels describe the signs of the model gate. The four held-out contrasts and the later exploratory analyses are stored separately.

### Regenerate trajectories

See [topology_factorial](anc/topology_factorial/README.md) for the paired observations, command line and dependencies. The [reference archive](https://github.com/zxcAsD01-d/Neurosim-GPU/releases/tag/v0.3.0) contains the earlier circuit simulations, decoder features and replay code. The reference protocol in the topology data preserves the inherited `study` configuration. The top-level `topologies`, `rates` and `scaling` fields override its seed list, wiring and factorial levels for this extension.

### Compile the article

```text
mkdir out
tectonic -X compile --keep-logs --keep-intermediates --outdir out main.tex
```

Use the root `main.tex` with the supplied bibliography and seven vector PDFs. The v0.4.0 source archive includes the manuscript, analysis scripts and supporting data. The project license and author disclosures travel with the evidence.
