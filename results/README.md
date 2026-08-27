# Compact thesis results

These files are the final rendered thesis figures and compact tables retained to connect the public repository to the numerical claims in the thesis. `FIGURE_DATA_INDEX.csv` maps every figure referenced by the final thesis source to its public data and records where exact reconstruction would require an intentionally excluded large artefact.

## Computational

- `figure1_data_used.csv`: Dense–Scan attention output/gradient errors and timings at `N=512,1024,2048,4096`.
- `figure2_data_used.csv`: sampled process memory and JAX peak memory for whole-model Dense/Scan runs at `N=1024,2048,4096`.
- `figure4_data_used.csv`: final London-coordinate Dense/Scan chunk confirmation at `N=4994`.
- `figure6_data_used.csv`: final runtime component profile at `N=4994`.
- `three_model_summary_used.csv`: fixed-field standard, dense-GP, and same-parameter scan-GP control at `N=4096`.

## Synthetic posterior experiments

- `synthetic/N512/`, `synthetic/N1024/`, and `synthetic/N2048/` contain compact convergence, parameter-recovery, posterior-predictive, and Dense–Scan discrepancy summaries.
- The `N1024` and `N2048` folders also contain location-level posterior means and intervals used by the latent-field figures.
- Full posterior chain arrays are not committed. Consequently, the exact kernel-density curves in the rendered posterior-density figure cannot be regenerated from these summaries alone.

## London

- `map_heldout_summary_FINAL5000.csv`: held-out metrics for the constant-risk baseline and the 5,000-step Dense/Scan approximate-MAP solutions.
- `DENSE_SCAN_MAP_COMPARISON_FINAL5000.json`: same experiment with backend agreement metrics and explicit interpretation boundaries.
- `per_location_map_predictions_FINAL5000.csv`: final split flags, observed counts and denominators, baseline risk, and Dense/Scan approximate-MAP predictions for all 4,994 locations.

## Final rendered figures

`figures/` contains exactly the 16 figure files referenced by the final thesis source. They are retained to prevent later plotting-library or environment changes from altering the submitted visual evidence.

Full checkpoints, MCMC chain arrays, raw training data, and private run archives are excluded. This directory is a compact public audit trail, not a replacement for the private raw run archives.
