# Memory-Efficient GP-Biased Attention for DeepRV

Code and compact result tables for the MSc thesis:

> **Memory-Efficient GP-Biased Attention for DeepRV: Exact Blockwise Scan Computation and a Full-Scale London Spatial Case Study**

The project replaces dense GP-biased attention in DeepRV with an exact blockwise online-softmax calculation. The scan backend still evaluates every query–key pair, but constructs the spatial kernel bias only for the active query/key blocks. This reduces working memory while retaining the dense mathematical operator up to floating-point roundoff.

## What is in this repository

- `vendor/dl4bi-study-snapshot/dl4bi/`: the DeepRV and attention implementation used by the retained experiments.
- `vendor/dl4bi-study-snapshot/benchmarks/vae/`: only the executed benchmark scripts and the helper modules required by those scripts. Superseded launchers are not published here.
- `paper_runs/synthetic/`: public, path-sanitised versions of the executed final synthetic posterior launchers at `N=512`, `N=1024`, and `N=2048`.
- `paper_runs/london/`: public, path-sanitised versions of the executed final `N=4994` London held-out 5,000-step approximate-MAP launcher and post-processing script.
- `paper_runs/`: numerical settings and experiment logic are retained, while private storage paths, archive names, checkpoint identities, and private integrity hashes are represented by `REPLACE_WITH_...` placeholders. Because of that sanitisation, these public files are not byte-for-byte or hash-identical to the private executed launchers.
- `results/figures/`: the 16 final figure files referenced by the thesis source.
- `results/computational/`, `results/synthetic/`, and `results/london/`: compact CSV/JSON evidence retained for the final thesis figures and tables.
- `results/FIGURE_DATA_INDEX.csv`: an explicit mapping from each thesis figure to its public compact data and any reproducibility boundary.
- `docs/RUN_STATUS.md`: a clear distinction between code that was executed for the thesis and work that was only exploratory or superseded.

## Main implementation files

The principal implementation is in:

- `vendor/dl4bi-study-snapshot/dl4bi/core/attention.py`: dense and blockwise scan attention.
- `vendor/dl4bi-study-snapshot/dl4bi/vae/deep_rv.py`: DeepRV decoder/backend integration.
- `vendor/dl4bi-study-snapshot/dl4bi/vae/custom_backward_attention.py`: experimental custom-backward scan module.

The custom-backward module was validated for selected output and gradient checks, but it was **not** used for posterior inference with an unknown GP lengthscale. The final synthetic NUTS experiments used standard automatic differentiation through the scan because the lengthscale was inferred.

## Reproducing the computational checks

Install the retained study package from the repository root:

```bash
cd vendor/dl4bi-study-snapshot
python -m pip install -e .
```

Create the pinned A100/Colab environment used for the final statistical experiments:

```bash
python -m pip install -r ../../requirements-a100.txt
```

Representative commands for the controlled backend experiments are:

```bash
python benchmarks/vae/attention_backend_benchmark.py \
  --locations 512 1024 2048 4096 \
  --qs-chunk-size 256 --ks-chunk-size 256

python benchmarks/vae/model_dense_vs_scan_memory_benchmark.py \
  --backends dense scan \
  --locations 1024 2048 4096 \
  --qs-chunk-size 256 --ks-chunk-size 256 \
  --require-gpu

python benchmarks/vae/scan_chunk_sweep.py \
  --locations 4096 --chunk-sizes 128 256 512 1024
```

The final posterior and London scripts were run in Google Colab. The public sanitised versions retain their numerical settings and workflow logic but replace private Drive locations, archive filenames, checkpoint identities, and private hashes with `REPLACE_WITH_...` values. Fill those values before rerunning. The synthetic workflow is phase-based (`verify`, `pretrain`, `generate`, `preflight`, `formal`, `evaluate`, and `package`); formal chains were launched separately so completed outputs could be resumed safely.

## Environment used for the final A100 runs

The critical versions were:

- JAX `0.8.3`
- NumPyro `0.21.0`
- Flax `0.12.6`
- Optax `0.2.8`
- Orbax Checkpoint `0.11.40`
- NumPy `2.4.6`

See `requirements-a100.txt` for the full pinned list recorded by the executed launchers.

## Interpretation boundaries

- Dense and Scan agreement at attention/model level is a same-input or same-checkpoint comparison.
- Controlled runtime and memory claims come from the benchmark scripts; end-to-end NUTS wall times used different A100 memory configurations and are not treated as a controlled speed comparison.
- The London application is a fixed 5,000-step approximate-MAP comparison on 2,497 observed and 2,497 held-out LSOAs. It is not evidence of converged London posterior uncertainty.
- The fixed-field standard/dense-GP/scan-GP visual experiment trained the standard and dense-GP models independently. Only dense-GP versus scan-GP is a same-parameter backend comparison.
- Full posterior chains and model checkpoints are intentionally excluded. The final posterior-density figure is retained, while its exact kernel-density curves cannot be reconstructed from the compact summary tables alone.

## Upstream code and citation

This repository contains a focused study snapshot derived from the public [MLGlobalHealth/dl4bi](https://github.com/MLGlobalHealth/dl4bi) codebase and the DeepRV implementation. Please cite the original DeepRV work as well as the thesis when using this code. Upstream authorship is retained; study-specific modifications and experiment scripts are documented in `docs/PROVENANCE.md`.
