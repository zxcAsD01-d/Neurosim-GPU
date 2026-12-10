# Compact ancillary summaries for the arXiv preprint

Extract the entire submission source, then change into anc/ before running:
    python -m pip install numpy==2.2.6
    python audit_summary.py

The script verifies ANCILLARY_MANIFEST.json and recomputes 12 exact paired
signed-rank/sign comparisons, two Holm families and 12 bootstrap intervals
from seed-level archived endpoint values. There are 1,920 trajectory records.
No raw primary probe NPZs or noisy-readout feature NPZs are included here.
This compact audit is not an independent recomputation of endpoint values
from raw observations, a decoder refit, or a fresh simulation run.

Frozen simulation/diagnostic source and protocol hashes are provided for
inspection. Full simulation and raw-observation reproduction require the
separate full archive attached to GitHub release v0.3.0. The ancillary
summaries alone are insufficient for those runs. The release archive contains
the raw observations and decoder features; no persistent DOI is claimed.
Archived full replay evidence is historical, not freshly rerun here.

Code licensing and third-party notices are retained without changes. These
files do not select the manuscript's arXiv distribution license. Codex assisted
with code, analysis, figures, translation, and manuscript preparation.

Project licensing/third-party documents are preserved verbatim in licensing-notices.zip. Root-relative cross-references in those historical notices point to the full repository, not additional payload in this compact subset. LICENSE, NOTICE and historical license texts are also directly retained.
