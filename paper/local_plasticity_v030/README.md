# Local plasticity preprint - NeuroSim GPU v0.3.0

Reviewed manuscript: 19 pages, 6 vector figures, 6 tables, 37 references. Full observation and code archive: https://github.com/zxcAsD01-d/Neurosim-GPU/releases/tag/v0.3.0.

Main file: main.tex. Local tested compiler: Tectonic.

    mkdir build
    tectonic -X compile --keep-logs --keep-intermediates --reruns 2 --outdir build main.tex

The ancillary audit in anc/ recomputes compact summary statistics only. Raw observation and noisy-readout arrays are separate Release assets. Extract the reproducibility asset into a new directory and follow the attached guide for raw endpoint, SVD decoder, figure and PDF checks. The preprint has not been submitted to arXiv; its platform license is not selected. Existing code license notices are retained unchanged.
