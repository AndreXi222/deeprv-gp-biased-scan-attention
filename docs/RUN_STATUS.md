# Executed experiment inventory

This inventory separates thesis evidence from exploratory or superseded code.

| Thesis component | Final code | Executed status | Evidence retained here |
| --- | --- | --- | --- |
| Dense–Scan attention equivalence at `N=512,1024,2048,4096` | `vendor/dl4bi-study-snapshot/benchmarks/vae/attention_backend_benchmark.py` | Executed and used in thesis | `results/computational/figure1_data_used.csv`, `results/figures/attention_equivalence.png` |
| Attention process-memory benchmark and chunk sweep | `vendor/dl4bi-study-snapshot/benchmarks/vae/backend_memory_benchmark.py`, `vendor/dl4bi-study-snapshot/benchmarks/vae/scan_chunk_sweep.py` | Executed and used in thesis | Retained benchmark scripts and thesis tables |
| Whole-model Dense–Scan memory at `N=1024,2048,4096` | `vendor/dl4bi-study-snapshot/benchmarks/vae/model_dense_vs_scan_memory_benchmark.py` | Executed on GPU and used in thesis | `results/computational/figure2_data_used.csv`, `results/figures/whole_model_gpu_memory.png` |
| DeepRV smoke/training checks | `vendor/dl4bi-study-snapshot/benchmarks/vae/deep_rv_backend_smoke.py`, `vendor/dl4bi-study-snapshot/benchmarks/vae/deep_rv_training_curve.py`, `vendor/dl4bi-study-snapshot/benchmarks/vae/deep_rv_streaming_train.py` | Executed and used as implementation validation | Retained benchmark scripts and thesis-reported losses |
| Custom-backward output/gradient checks | `vendor/dl4bi-study-snapshot/benchmarks/vae/custom_backward_gp_attention.py`, `vendor/dl4bi-study-snapshot/benchmarks/vae/custom_backward_module_benchmark.py`, `vendor/dl4bi-study-snapshot/tests/test_custom_backward_attention.py` | Executed for selected sizes and used as implementation validation | Retained code; lengthscale-gradient equivalence was not claimed |
| Fixed synthetic field at `N=4096` | `vendor/dl4bi-study-snapshot/benchmarks/vae/standard_vs_gpbiased_visual_comparison.py` | Executed and used in thesis | `results/computational/three_model_summary_used.csv`, `results/figures/three_model_visual_comparison.png` |
| Same-checkpoint London-coordinate backend check (`N=1002`) | `vendor/dl4bi-study-snapshot/benchmarks/vae/minimal_scan_consistency_diagnostic.py` | Executed and used as backend validation | Recorded in the thesis; its preliminary HMC helper tree is not republished |
| London-coordinate capacity/memory check (`N=4994`) | `vendor/dl4bi-study-snapshot/benchmarks/vae/london_lsoa_scan_memory_benchmark.py` | Executed and used in thesis | Retained benchmark script, `results/computational/figure4_data_used.csv`, and final figure |
| Runtime component profile (`N=4994`) | `vendor/dl4bi-study-snapshot/benchmarks/vae/runtime_component_profiler.py` | Executed and used in thesis | `results/computational/figure6_data_used.csv`, `results/figures/runtime_component_profile.png` |
| Synthetic posterior comparison, `N=512` | `paper_runs/synthetic/n512_synthetic_validation_colab.py` | Executed and used in thesis: pretraining/data generation, two Dense chains, two Scan chains, evaluation | Sanitised public launcher, compact summaries, and final figures; private chain arrays excluded |
| Synthetic posterior comparison, `N=1024` | `paper_runs/synthetic/n1024_synthetic_validation_colab.py`, `paper_runs/synthetic/n1024_final_evaluation_colab.py` | Executed and used in thesis: two Dense chains, two Scan chains, final evaluation | Sanitised public launchers, compact summaries, per-location posterior summary, and final figures |
| Synthetic posterior comparison, `N=2048` | `paper_runs/synthetic/n2048_direct_formal_colab.py`, `paper_runs/synthetic/n2048_final_evaluation_colab.py` | Executed and used in thesis: two Dense chains, two Scan chains, final evaluation | Sanitised public launchers, compact summaries, per-location posterior summary, and final figures |
| London real-outcome held-out comparison (`N=4994`) | `paper_runs/london/n4994_dense_scan_map_heldout_5000_colab.py` | Executed and used in thesis: Dense and Scan, 5,000 optimisation steps each | `results/london/` and final London figures |
| London final figures and baseline | `paper_runs/london/final5000_postprocess_figures_colab.py` | Executed and used in thesis without rerunning optimisation | `results/london/`, `results/figures/` |

## Executed but preliminary

Preliminary London HMC/NUTS and seed-screening runs were executed, but they did not establish posterior convergence and were not used as final thesis evidence. Their scripts, checkpoints, chain arrays, and intermediate outputs are not published here because they are unnecessary for understanding the final limitation.

## Suggested or not executed

INLA/Vecchia experiments, inducing-point work, proposed larger downstream applications, unexecuted launchers, debug utilities, and superseded plotting helpers are not included. The existence of an old script was not treated as evidence that an experiment ran.

In particular, preliminary London HMC/NUTS runs did not establish convergence and were replaced in the final application by the explicitly labelled 5,000-step approximate-MAP held-out protocol.
