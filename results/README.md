# Compact thesis results

These files are small, final tables retained to connect the repository to the numerical claims in the thesis.

## Computational

- `figure1_data_used.csv`: Dense–Scan attention output/gradient errors and timings at `N=512,1024,2048,4096`.
- `figure2_data_used.csv`: sampled process memory and JAX peak memory for whole-model Dense/Scan runs at `N=1024,2048,4096`.
- `three_model_summary_used.csv`: fixed-field standard, dense-GP, and same-parameter scan-GP control at `N=4096`.

## London

- `map_heldout_summary_FINAL5000.csv`: held-out metrics for the constant-risk baseline and the 5,000-step Dense/Scan approximate-MAP solutions.
- `DENSE_SCAN_MAP_COMPARISON_FINAL5000.json`: same experiment with backend agreement metrics and explicit interpretation boundaries.

Full checkpoints and MCMC chain arrays are excluded from the code repository. This directory should be treated as a compact audit trail, not as a replacement for the raw run archives.
