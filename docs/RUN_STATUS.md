# Executed experiment inventory

This inventory separates thesis evidence from exploratory or superseded code.

| Thesis component | Final code | Executed status | Evidence retained here |
| --- | --- | --- | --- |
| Dense–Scan attention equivalence at `N=512,1024,2048,4096` | `vendor/dl4bi-study-snapshot/benchmarks/vae/attention_backend_benchmark.py` | Executed | `results/computational/figure1_data_used.csv` |
| Attention process-memory benchmark and chunk sweep | `backend_memory_benchmark.py`, `scan_chunk_sweep.py` | Executed | Retained benchmark scripts and thesis tables |
| Whole-model Dense–Scan memory at `N=1024,2048,4096` | `model_dense_vs_scan_memory_benchmark.py` | Executed on GPU | `results/computational/figure2_data_used.csv` |
| DeepRV smoke/training checks | `deep_rv_backend_smoke.py`, `deep_rv_training_curve.py`, `deep_rv_streaming_train.py` | Executed | Retained benchmark scripts and thesis-reported losses |
| Custom-backward output/gradient checks | `custom_backward_gp_attention.py`, `custom_backward_module_benchmark.py`, `tests/test_custom_backward_attention.py` | Executed for selected sizes | Retained code; lengthscale-gradient equivalence was not claimed |
| Fixed synthetic field at `N=4096` | `standard_vs_gpbiased_visual_comparison.py` | Executed | `results/computational/three_model_summary_used.csv` |
| Same-checkpoint London-coordinate backend check (`N=1002`) | `minimal_scan_consistency_diagnostic.py` | Executed | Recorded in the thesis; its preliminary HMC helper tree is not republished |
| London-coordinate capacity/memory check (`N=4994`) | `london_lsoa_scan_memory_benchmark.py` | Executed | Retained benchmark script and thesis figure/table |
| Synthetic posterior comparison, `N=512` | `paper_runs/synthetic/n512_synthetic_validation_colab.py` | Executed: pretraining/data generation, two Dense chains, two Scan chains, evaluation | Exact launcher hash retained |
| Synthetic posterior comparison, `N=1024` | `n1024_synthetic_validation_colab.py`, `n1024_final_evaluation_colab.py` | Executed: two Dense chains, two Scan chains, final evaluation | Exact launcher hashes retained |
| Synthetic posterior comparison, `N=2048` | `n2048_direct_formal_colab.py`, `n2048_final_evaluation_colab.py` | Executed: two Dense chains, two Scan chains, final evaluation | Exact launcher hashes retained |
| London real-outcome held-out comparison (`N=4994`) | `paper_runs/london/n4994_dense_scan_map_heldout_5000_colab.py` | Executed: Dense and Scan, 5,000 optimisation steps each | `results/london/` |
| London final figures and baseline | `paper_runs/london/final5000_postprocess_figures_colab.py` | Executed without rerunning optimisation | `results/london/` |

## Not published as completed evidence

Preliminary London NUTS scripts, seed-screening utilities, INLA/Vecchia experiments, inducing-point work, old launchers, and superseded plotting helpers are not included in this public repository. They were not final completed thesis experiments.

In particular, preliminary London HMC/NUTS runs did not establish convergence and were replaced in the final application by the explicitly labelled 5,000-step approximate-MAP held-out protocol.
