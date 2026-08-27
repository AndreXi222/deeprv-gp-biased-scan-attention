# Provenance

## Audited source origin

`vendor/dl4bi-study-snapshot/` was extracted from the corrected source archive used by the executed London three-seed workflow on 23 August 2026.

- The private working copy recorded SHA-256 identities for the corrected source archive, London inference inputs, and the N=512 source archive. Those private storage identifiers are intentionally replaced by `REPLACE_WITH_...` values in the public launchers.

The public repository intentionally contains a focused subset of that working tree: the DeepRV/attention implementation, executed benchmark scripts, path-sanitised final Colab launchers, and compact result tables. Private data links and storage paths, checkpoint/archive identifiers, checkpoints, chain arrays, preliminary launchers, and superseded plotting utilities are excluded. Sanitisation changes only external file locations and integrity identifiers; model definitions, seeds, training settings, Dense/Scan logic, and evaluation calculations are retained.

## Upstream

The study started from the public `MLGlobalHealth/dl4bi` DeepRV codebase. The retained package files preserve the imports required by the published experiment scripts. The principal study-specific additions are the GP-biased blockwise scan backend, the DeepRV backend switch, custom-backward experiments, controlled memory/runtime benchmarks, and the final synthetic/London workflows.

## Large artefacts not committed

Full model checkpoints and all posterior chain arrays are intentionally not committed to this code repository. The final Colab launchers record their expected filenames, directory layout, and integrity checks. Compact numerical summaries used in the thesis are committed under `results/`.
