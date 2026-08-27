
# ============================================================
# London N=4994 FINAL Dense-vs-Scan DeepRV MAP + held-out evaluation + baseline
#
# Purpose:
#   * freeze the selected 196k DeepRV decoder checkpoint
#   * use the SAME London LSOA data and 50/50 observation mask
#   * use the SAME MAP-centred priors
#   * optimize the downstream posterior mode separately under
#       Dense GP-biased attention
#       Standard Scan GP-biased attention
#   * held-out outcomes NEVER enter the optimization objective
#   * compare held-out predictions and Dense-vs-Scan agreement
#
# This is NOT NUTS. It does NOT modify old NUTS outputs.
# ============================================================

# ---------------- USER SETTINGS ----------------
MAP_STEPS = 5000
MAP_LR_START = 2.0e-3
MAP_LR_END_FRACTION = 0.05
LOG_EVERY = 50
SEED = 81

# Existing, already-verified London experiment root.
DRIVE_ROOT = (
    "/content/REPLACE_WITH_YOUR_LONDON_STORAGE_ROOT"
)

# New result directory. Existing NUTS directories are untouched.
NEW_RESULTS_NAME = "MAP_Heldout_Dense_vs_Scan_FINAL5000_20260826"

# Strict input/source archive identities from the completed London workflow.
EXPECTED_SOURCE_ZIP_SHA256 = (
    "REPLACE_WITH_SOURCE_ARCHIVE_SHA256"
)
EXPECTED_INPUT_ZIP_SHA256 = (
    "REPLACE_WITH_INPUT_ARCHIVE_SHA256"
)

# Exact 196k selected decoder identity.
EXPECTED_DECODER_SHA256 = (
    "REPLACE_WITH_DECODER_CHECKPOINT_SHA256"
)

# ------------------------------------------------------------

import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import sys
import json
import time
import pickle
import shutil
import hashlib
import subprocess
import importlib.metadata
from pathlib import Path
from types import SimpleNamespace


# ============================================================
# 1. Environment
# ============================================================

REQUIRED = {
    "jax": "0.8.3",
    "numpyro": "0.21.0",
    "flax": "0.12.6",
    "optax": "0.2.8",
    "orbax-checkpoint": "0.11.40",
    "numpy": "2.4.6",
}

def pkg_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

current = {k: pkg_version(k) for k in REQUIRED}
print("Required environment:", REQUIRED)
print("Current environment: ", current)

if current != REQUIRED:
    print("\nPinned core environment mismatch.")
    print("Installing the exact London/synthetic environment, then restarting runtime.")
    cmd = [
        sys.executable, "-m", "pip", "install", "-q", "--upgrade",
        "jax[cuda12]==0.8.3",
        "numpyro==0.21.0",
        "flax==0.12.6",
        "optax==0.2.8",
        "orbax-checkpoint==0.11.40",
        "numpy==2.4.6",
        "scipy==1.17.1",
        "pandas==2.3.3",
        "matplotlib==3.10.9",
        "scikit-learn==1.8.0",
        "dl4bi-sps==0.1.2",
        "einops==0.8.2",
        "hydra-core==1.3.2",
        "jraph==0.0.6.dev0",
        "scoringrules==0.10.0",
        "tqdm==4.67.3",
        "wandb==0.27.0",
        "geopandas==1.1.3",
        "shapely==2.1.2",
    ]
    subprocess.run(cmd, check=True)
    print("Install complete. Restarting Colab runtime.")
    os.kill(os.getpid(), 9)

# Ensure benchmark-only imports are present even when core versions already matched.
optional = {
    "geopandas": "geopandas==1.1.3",
    "wandb": "wandb==0.27.0",
    "dl4bi-sps": "dl4bi-sps==0.1.2",
    "arviz": "arviz==0.23.4",
    "seaborn": "seaborn==0.13.2",
}
missing_specs = [spec for pkg, spec in optional.items() if pkg_version(pkg) is None]
if missing_specs:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *missing_specs],
        check=True,
    )


# ============================================================
# 2. Mount Drive and inspect GPU
# ============================================================

from google.colab import drive
drive.mount("/content/drive")

print(subprocess.check_output(["nvidia-smi"], text=True))

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import optax
import pandas as pd
import matplotlib.pyplot as plt
from jax import random
from numpyro.infer.util import log_density
from jax.nn import sigmoid, log_sigmoid
from jax.scipy.special import gammaln

print("JAX:", jax.__version__)
print("NumPyro:", numpyro.__version__)
print("Backend:", jax.default_backend())
print("Devices:", jax.devices())

if jax.default_backend() not in {"gpu", "cuda"}:
    raise RuntimeError("GPU not detected. Please switch Colab to an A100 GPU runtime.")


# ============================================================
# 3. Paths and strict archive verification
# ============================================================

DRIVE_ROOT = Path(DRIVE_ROOT)
INPUTS_DIR = DRIVE_ROOT / "inputs"
OUT_ROOT = DRIVE_ROOT / "results" / NEW_RESULTS_NAME
OUT_ROOT.mkdir(parents=True, exist_ok=True)

SOURCE_ZIP = INPUTS_DIR / "REPLACE_WITH_LONDON_SOURCE_ARCHIVE.zip"
INPUT_ZIP = INPUTS_DIR / "REPLACE_WITH_LONDON_INPUT_ARCHIVE.zip"

PROJECT = Path("/content/deeprv_london_map_project")
CHECKPOINT_EXTRACT = Path("/content/deeprv_london_map_checkpoint")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

for path, expected in [
    (SOURCE_ZIP, EXPECTED_SOURCE_ZIP_SHA256),
    (INPUT_ZIP, EXPECTED_INPUT_ZIP_SHA256),
]:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256(path)
    print(f"{path.name}: {actual}")
    if actual != expected:
        raise RuntimeError(
            f"Archive identity mismatch for {path.name}\n"
            f"expected={expected}\nactual={actual}"
        )

for p in (PROJECT, CHECKPOINT_EXTRACT):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True)

subprocess.run(["unzip", "-q", str(SOURCE_ZIP), "-d", str(PROJECT)], check=True)
subprocess.run(["unzip", "-q", str(INPUT_ZIP), "-d", str(CHECKPOINT_EXTRACT)], check=True)

sys.path.insert(0, str(PROJECT))

# Legacy benchmark scripts import `utils.*` as a top-level package.
# In this source archive the package lives at benchmarks/vae/utils,
# so expose benchmarks/vae directly on sys.path before importing
# the London benchmark modules.
VAE_ROOT = PROJECT / "benchmarks" / "vae"
UTILS_INIT = VAE_ROOT / "utils" / "__init__.py"

if not UTILS_INIT.is_file():
    raise FileNotFoundError(
        f"Expected legacy utils package was not extracted: {UTILS_INIT}"
    )

sys.path.insert(0, str(VAE_ROOT))

import importlib
importlib.invalidate_caches()

# Fail early with a clear diagnostic instead of failing deep inside london_lsoa.py.
import utils
print("Legacy utils import check: PASS")
print("utils package:", getattr(utils, "__file__", None))

print("Source extracted:", PROJECT)
print("Checkpoint inputs extracted:", CHECKPOINT_EXTRACT)
print("New results:", OUT_ROOT)


# ============================================================
# 4. Reuse the audited London implementation
# ============================================================

from benchmarks.vae.london_checkpoint_196k import (
    resolve_selected_checkpoint_root,
    load_selected_checkpoint,
)
from benchmarks.vae.london_lsoa_resume_hmc import (
    build_priors,
    load_prior_centres,
)
from benchmarks.vae.london_lsoa_scan_real_data import (
    build_inference_model,
    build_model,
    initialise_state,
)
from benchmarks.vae.london_posterior_geometry_preflight_196k import (
    transfer_scan_checkpoint,
    make_initial_batch,
    make_decoder,
)
from dl4bi_sps.kernels import matern_1_2

checkpoint = resolve_selected_checkpoint_root(CHECKPOINT_EXTRACT)

with np.load(checkpoint / "experiment_inputs.npz") as d:
    s_np = np.asarray(d["spatial_locations"], dtype=np.float32)
    y_np = np.asarray(d["observed_counts"], dtype=np.float32)
    population_np = np.asarray(d["population"], dtype=np.int32)
    obs_mask_np = np.asarray(d["observation_mask"], dtype=bool)

with open(checkpoint / "hmc_initial_values.pkl", "rb") as f:
    init_vals = pickle.load(f)

trained_scan_params, checkpoint_identity = load_selected_checkpoint(
    checkpoint / "best_validation_checkpoint.pkl",
    expected_sha256=EXPECTED_DECODER_SHA256,
)

prior_centres, prior_source = load_prior_centres(checkpoint, init_vals)
priors = build_priors(prior_centres)

N = int(s_np.shape[0])
observed_N = int(obs_mask_np.sum())
heldout_N = int((~obs_mask_np).sum())

print("\nLONDON INPUT CHECK")
print("N =", N)
print("observed =", observed_N)
print("heldout =", heldout_N)
print("prior centres =", prior_centres)
print("prior source =", prior_source)
print("checkpoint SHA =", checkpoint_identity["sha256"])
print("checkpoint step =", checkpoint_identity["total_step"])

if N != 4994:
    raise RuntimeError(f"Expected N=4994, got {N}")
if observed_N != 2497 or heldout_N != 2497:
    raise RuntimeError(
        f"Expected 2497 observed / 2497 heldout, got {observed_N}/{heldout_N}"
    )

s = jnp.asarray(s_np, dtype=jnp.float32)
y = jnp.asarray(y_np, dtype=jnp.float32)
population = jnp.asarray(population_np, dtype=jnp.int32)
obs_mask = jnp.asarray(obs_mask_np, dtype=bool)

model_args = SimpleNamespace(
    dim=64,
    num_blks=2,
    num_heads=4,
    qs_chunk_size=256,
    ks_chunk_size=256,
    scan_custom_backward=False,  # ordinary autodiff only
)

# Same starting point for Dense and Scan.
init0 = {
    "var": jnp.asarray(init_vals[0]["var"], dtype=jnp.float32),
    "ls": jnp.asarray(init_vals[0]["ls"], dtype=jnp.float32),
    "beta": jnp.asarray(init_vals[0]["beta"], dtype=jnp.float32),
    "z": jnp.asarray(init_vals[0]["z"], dtype=jnp.float32),
}

print(
    "Shared start:",
    {
        "var": float(init0["var"]),
        "ls": float(init0["ls"]),
        "beta": float(init0["beta"]),
        "z_norm": float(jnp.linalg.norm(init0["z"])),
    },
)


# ============================================================
# 5. Helpers
# ============================================================

def json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return float(x)

def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, default=json_default, allow_nan=False),
        encoding="utf-8",
    )

def binomial_log_prob_np(yv, nv, logits):
    # Numerically stable binomial log-PMF.
    yj = jnp.asarray(yv, dtype=jnp.float32)
    nj = jnp.asarray(nv, dtype=jnp.float32)
    lj = jnp.asarray(logits, dtype=jnp.float32)
    lp = (
        gammaln(nj + 1.0)
        - gammaln(yj + 1.0)
        - gammaln(nj - yj + 1.0)
        + yj * log_sigmoid(lj)
        + (nj - yj) * log_sigmoid(-lj)
    )
    return np.asarray(lp)

def metrics_for_mask(p_hat, logits, mask):
    prevalence = y_np / population_np
    p = p_hat[mask]
    obs = prevalence[mask]

    rmse = float(np.sqrt(np.mean((p - obs) ** 2)))
    mae = float(np.mean(np.abs(p - obs)))
    if np.std(p) < 1e-12 or np.std(obs) < 1e-12:
        corr = None
    else:
        corr = float(np.corrcoef(p, obs)[0, 1])

    logp = binomial_log_prob_np(
        y_np[mask],
        population_np[mask],
        logits[mask],
    )

    weighted_rmse = float(
        np.sqrt(
            np.sum(population_np[mask] * (p - obs) ** 2)
            / np.sum(population_np[mask])
        )
    )

    return {
        "n": int(mask.sum()),
        "rmse_prevalence": rmse,
        "population_weighted_rmse": weighted_rmse,
        "mae_prevalence": mae,
        "correlation": corr,
        "mean_binomial_log_score": float(np.mean(logp)),
        "total_binomial_log_score": float(np.sum(logp)),
    }

def backend_prediction(backend, decoder, values):
    var = jnp.asarray(values["var"], dtype=jnp.float32)
    ls = jnp.asarray(values["ls"], dtype=jnp.float32)
    beta = jnp.asarray(values["beta"], dtype=jnp.float32)
    z = jnp.asarray(values["z"], dtype=jnp.float32)

    kwargs = {"s": s}
    if backend == "dense_gp_biased":
        kwargs["K"] = (
            matern_1_2(s, s, 1.0, ls)
            + 5.0e-4 * jnp.eye(N, dtype=jnp.float32)
        )

    mu = decoder(
        z[None, :],
        jnp.asarray([ls], dtype=jnp.float32),
        **kwargs,
    ).squeeze()

    logits = jnp.sqrt(var) * mu + beta
    p = sigmoid(logits)

    mu.block_until_ready()
    p.block_until_ready()

    return np.asarray(mu), np.asarray(logits), np.asarray(p)


# ============================================================
# 6. MAP optimizer
# ============================================================

def run_backend_map(backend):
    print("\n" + "=" * 80)
    print("MAP BACKEND:", backend)
    print("=" * 80)

    backend_dir = OUT_ROOT / backend
    backend_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(model_args, backend, N)

    initial_batch = make_initial_batch(backend, s, init0)
    state = initialise_state(
        random.key(SEED + 1),
        model,
        optax.set_to_zero(),
        initial_batch,
    )

    params, mapping_audit, transfer_report = transfer_scan_checkpoint(
        trained_scan_params,
        state.params,
        backend,
        model_args.num_blks,
    )
    decoder = make_decoder(model, params)
    infer_model = build_inference_model(s, priors, population, backend)

    # Optimize the posterior density defined on constrained var/ls.
    # log_var/log_ls are merely numerical coordinates; no Jacobian is added.
    opt_params = {
        "log_var": jnp.log(jnp.maximum(init0["var"], 1e-8)),
        "log_ls": jnp.log(jnp.maximum(init0["ls"], 1e-8)),
        "beta": init0["beta"],
        "z": init0["z"],
    }

    def to_constrained(q):
        return {
            "var": jnp.exp(q["log_var"]),
            "ls": jnp.exp(q["log_ls"]),
            "beta": q["beta"],
            "z": q["z"],
        }

    def objective(q):
        values = to_constrained(q)
        log_joint, _ = log_density(
            infer_model,
            (),
            {
                "surrogate_decoder": decoder,
                "y": y,
                "obs_mask": obs_mask,  # held-out outcomes masked from objective
            },
            values,
        )
        return -log_joint

    schedule = optax.cosine_decay_schedule(
        init_value=MAP_LR_START,
        decay_steps=MAP_STEPS,
        alpha=MAP_LR_END_FRACTION,
    )
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(opt_params)

    @jax.jit
    def step(q, st):
        loss, grads = jax.value_and_grad(objective)(q)
        updates, st = optimizer.update(grads, st, q)
        q = optax.apply_updates(q, updates)
        return q, st, loss

    # Compile.
    print("Compiling first optimization step...")
    compile_start = time.time()
    opt_params, opt_state, loss = step(opt_params, opt_state)
    loss.block_until_ready()
    compile_seconds = time.time() - compile_start

    history = [{
        "step": 1,
        "neg_log_posterior": float(loss),
        "var": float(jnp.exp(opt_params["log_var"])),
        "ls": float(jnp.exp(opt_params["log_ls"])),
        "beta": float(opt_params["beta"]),
    }]

    print(
        f"step 1/{MAP_STEPS}  loss={float(loss):.3f}  "
        f"var={history[-1]['var']:.4f}  "
        f"ls={history[-1]['ls']:.4f}  "
        f"beta={history[-1]['beta']:.4f}  "
        f"compile={compile_seconds:.1f}s"
    )

    run_start = time.time()

    for i in range(2, MAP_STEPS + 1):
        opt_params, opt_state, loss = step(opt_params, opt_state)

        if i % LOG_EVERY == 0 or i == MAP_STEPS:
            loss.block_until_ready()
            row = {
                "step": i,
                "neg_log_posterior": float(loss),
                "var": float(jnp.exp(opt_params["log_var"])),
                "ls": float(jnp.exp(opt_params["log_ls"])),
                "beta": float(opt_params["beta"]),
            }
            history.append(row)
            elapsed = time.time() - run_start
            print(
                f"step {i}/{MAP_STEPS}  "
                f"loss={row['neg_log_posterior']:.3f}  "
                f"var={row['var']:.4f}  "
                f"ls={row['ls']:.4f}  "
                f"beta={row['beta']:.4f}  "
                f"elapsed={elapsed/60:.1f} min"
            )

    loss.block_until_ready()
    optimization_seconds = time.time() - run_start

    map_values_jax = to_constrained(opt_params)
    final_loss = float(objective(opt_params))
    map_values = {
        k: np.asarray(v)
        for k, v in map_values_jax.items()
    }

    mu, logits, p_hat = backend_prediction(
        backend,
        decoder,
        map_values_jax,
    )

    observed_metrics = metrics_for_mask(p_hat, logits, obs_mask_np)
    heldout_metrics = metrics_for_mask(p_hat, logits, ~obs_mask_np)
    all_metrics = metrics_for_mask(
        p_hat,
        logits,
        np.ones_like(obs_mask_np, dtype=bool),
    )

    np.savez_compressed(
        backend_dir / "map_results.npz",
        var=map_values["var"],
        ls=map_values["ls"],
        beta=map_values["beta"],
        z=map_values["z"],
        mu=mu,
        logits=logits,
        p_hat=p_hat,
        observation_mask=obs_mask_np,
    )

    pd.DataFrame(history).to_csv(
        backend_dir / "optimization_history.csv",
        index=False,
    )

    summary = {
        "backend": backend,
        "status": "success",
        "N": N,
        "observed_N": observed_N,
        "heldout_N": heldout_N,
        "map_steps": MAP_STEPS,
        "map_lr_start": MAP_LR_START,
        "map_lr_end_fraction": MAP_LR_END_FRACTION,
        "seed": SEED,
        "checkpoint": checkpoint_identity,
        "prior_centres": prior_centres,
        "prior_source": prior_source,
        "parameter_mapping": {
            "renamed": mapping_audit,
            "report": transfer_report,
        },
        "same_start": {
            "var": float(init0["var"]),
            "ls": float(init0["ls"]),
            "beta": float(init0["beta"]),
            "z_norm": float(jnp.linalg.norm(init0["z"])),
        },
        "map": {
            "var": float(map_values["var"]),
            "ls": float(map_values["ls"]),
            "beta": float(map_values["beta"]),
            "z_norm": float(np.linalg.norm(map_values["z"])),
            "negative_log_posterior": final_loss,
        },
        "observed_metrics": observed_metrics,
        "heldout_metrics": heldout_metrics,
        "all_location_metrics_for_evaluation_only": all_metrics,
        "timing": {
            "compile_first_step_seconds": compile_seconds,
            "optimization_seconds_excluding_first_compile_step": optimization_seconds,
        },
        "claim_boundary": (
            "MAP point estimate only. Held-out outcomes were excluded from the "
            "optimization objective. No posterior uncertainty is claimed."
        ),
    }

    write_json(
        backend_dir / "summary.json",
        summary,
    )

    print("\nMAP RESULT:", backend)
    print(json.dumps(summary["map"], indent=2))
    print("HELD-OUT METRICS:")
    print(json.dumps(heldout_metrics, indent=2))

    # Return only host-side data before clearing JAX caches.
    return {
        "summary": summary,
        "mu": mu,
        "logits": logits,
        "p_hat": p_hat,
        "map_values": map_values,
    }


# ============================================================
# 7. Run Dense then Scan with the same data/start/checkpoint
# ============================================================

dense = run_backend_map("dense_gp_biased")
jax.clear_caches()

scan = run_backend_map("scan_gp_biased")
jax.clear_caches()


# ============================================================
# 8. Constant-risk baseline + Dense-vs-Scan comparison
# ============================================================

dense_p = dense["p_hat"]
scan_p = scan["p_hat"]

difference = scan_p - dense_p
held = ~obs_mask_np

# Intercept-only Binomial MLE fitted ONLY on the observed 2497 LSOAs:
#     p0 = sum(y_obs) / sum(n_obs)
# It provides a simple reference for whether the spatial DeepRV fit
# improves on predicting one common London-wide risk everywhere.
baseline_p0 = float(
    np.sum(y_np[obs_mask_np]) / np.sum(population_np[obs_mask_np])
)
baseline_p = np.full(N, baseline_p0, dtype=np.float32)
baseline_logits = np.full(
    N,
    np.log(baseline_p0 / (1.0 - baseline_p0)),
    dtype=np.float32,
)
baseline_heldout_metrics = metrics_for_mask(
    baseline_p,
    baseline_logits,
    held,
)

print("\nCONSTANT-RISK BASELINE")
print("Observed-only pooled risk =", baseline_p0)
print("Held-out baseline metrics:")
print(json.dumps(baseline_heldout_metrics, indent=2))

comparison = {
    "status": "success",
    "N": N,
    "observed_N": observed_N,
    "heldout_N": heldout_N,
    "checkpoint_sha256": checkpoint_identity["sha256"],
    "same_observation_mask": True,
    "same_start": True,
    "same_priors": True,
    "dense_vs_scan_all_locations": {
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "mae": float(np.mean(np.abs(difference))),
        "max_abs": float(np.max(np.abs(difference))),
        "relative_l2": float(
            np.linalg.norm(difference)
            / max(np.linalg.norm(dense_p), 1e-12)
        ),
        "correlation": float(np.corrcoef(dense_p, scan_p)[0, 1]),
    },
    "dense_vs_scan_heldout": {
        "rmse": float(np.sqrt(np.mean(difference[held] ** 2))),
        "mae": float(np.mean(np.abs(difference[held]))),
        "max_abs": float(np.max(np.abs(difference[held]))),
        "relative_l2": float(
            np.linalg.norm(difference[held])
            / max(np.linalg.norm(dense_p[held]), 1e-12)
        ),
        "correlation": float(
            np.corrcoef(dense_p[held], scan_p[held])[0, 1]
        ),
    },
    "scalar_map_difference": {
        "var_abs": abs(
            dense["summary"]["map"]["var"]
            - scan["summary"]["map"]["var"]
        ),
        "ls_abs": abs(
            dense["summary"]["map"]["ls"]
            - scan["summary"]["map"]["ls"]
        ),
        "beta_abs": abs(
            dense["summary"]["map"]["beta"]
            - scan["summary"]["map"]["beta"]
        ),
    },
    "constant_risk_baseline": {
        "p0_observed_only": baseline_p0,
        "heldout_metrics": baseline_heldout_metrics,
    },
    "relative_improvement_vs_baseline": {
        "dense_rmse_reduction_fraction": float(
            1.0
            - dense["summary"]["heldout_metrics"]["rmse_prevalence"]
            / baseline_heldout_metrics["rmse_prevalence"]
        ),
        "scan_rmse_reduction_fraction": float(
            1.0
            - scan["summary"]["heldout_metrics"]["rmse_prevalence"]
            / baseline_heldout_metrics["rmse_prevalence"]
        ),
        "dense_mae_reduction_fraction": float(
            1.0
            - dense["summary"]["heldout_metrics"]["mae_prevalence"]
            / baseline_heldout_metrics["mae_prevalence"]
        ),
        "scan_mae_reduction_fraction": float(
            1.0
            - scan["summary"]["heldout_metrics"]["mae_prevalence"]
            / baseline_heldout_metrics["mae_prevalence"]
        ),
    },
    "dense_heldout_metrics": dense["summary"]["heldout_metrics"],
    "scan_heldout_metrics": scan["summary"]["heldout_metrics"],
    "interpretation_boundary": (
        "This comparison evaluates MAP point estimates and held-out predictive "
        "fit. It does not establish London posterior convergence or uncertainty."
    ),
}

write_json(
    OUT_ROOT / "DENSE_SCAN_MAP_COMPARISON.json",
    comparison,
)

prevalence = y_np / population_np

prediction_table = pd.DataFrame({
    "index": np.arange(N),
    "x": s_np[:, 0],
    "y": s_np[:, 1],
    "observed_for_inference": obs_mask_np.astype(int),
    "heldout": (~obs_mask_np).astype(int),
    "observed_count": y_np,
    "population": population_np,
    "observed_prevalence": prevalence,
    "constant_risk_baseline_p": baseline_p,
    "dense_map_p": dense_p,
    "scan_map_p": scan_p,
    "scan_minus_dense": difference,
})
prediction_table.to_csv(
    OUT_ROOT / "per_location_map_predictions.csv",
    index=False,
)

summary_table = pd.DataFrame([
    {
        "model": "Constant-risk baseline",
        "var_map": np.nan,
        "ls_map": np.nan,
        "beta_map": float(np.log(baseline_p0 / (1.0 - baseline_p0))),
        "heldout_n": baseline_heldout_metrics["n"],
        "heldout_rmse_prevalence": baseline_heldout_metrics["rmse_prevalence"],
        "heldout_population_weighted_rmse": baseline_heldout_metrics["population_weighted_rmse"],
        "heldout_mae_prevalence": baseline_heldout_metrics["mae_prevalence"],
        "heldout_correlation": np.nan,
        "heldout_mean_binomial_log_score": baseline_heldout_metrics["mean_binomial_log_score"],
        "heldout_total_binomial_log_score": baseline_heldout_metrics["total_binomial_log_score"],
    },
    {
        "model": "Dense DeepRV MAP",
        "var_map": dense["summary"]["map"]["var"],
        "ls_map": dense["summary"]["map"]["ls"],
        "beta_map": dense["summary"]["map"]["beta"],
        **{
            f"heldout_{k}": v
            for k, v in dense["summary"]["heldout_metrics"].items()
        },
    },
    {
        "model": "Scan DeepRV MAP",
        "var_map": scan["summary"]["map"]["var"],
        "ls_map": scan["summary"]["map"]["ls"],
        "beta_map": scan["summary"]["map"]["beta"],
        **{
            f"heldout_{k}": v
            for k, v in scan["summary"]["heldout_metrics"].items()
        },
    },
])
summary_table.to_csv(
    OUT_ROOT / "map_heldout_summary.csv",
    index=False,
)


# ============================================================
# 9. Two preliminary thesis figures using stored coordinates
#    (proper London polygon maps can be made later if geometry is loaded)
# ============================================================

# Figure A: spatial coordinate plots
fig, axes = plt.subplots(
    1, 4,
    figsize=(17, 4.5),
    constrained_layout=True,
)

common_min = min(
    prevalence.min(),
    dense_p.min(),
    scan_p.min(),
)
common_max = max(
    prevalence.max(),
    dense_p.max(),
    scan_p.max(),
)

titles = [
    "Observed prevalence",
    "Dense MAP risk",
    "Scan MAP risk",
    "Scan − Dense",
]
fields = [
    prevalence,
    dense_p,
    scan_p,
    difference,
]

for i, (ax, field, title) in enumerate(zip(axes, fields, titles)):
    if i < 3:
        sc = ax.scatter(
            s_np[:, 0], s_np[:, 1],
            c=field, s=8,
            vmin=common_min, vmax=common_max,
            cmap="viridis",
        )
    else:
        lim = max(float(np.max(np.abs(field))), 1e-12)
        sc = ax.scatter(
            s_np[:, 0], s_np[:, 1],
            c=field, s=8,
            vmin=-lim, vmax=lim,
            cmap="coolwarm",
        )
    ax.set_title(title)
    ax.set_xlabel("Spatial coordinate 1")
    if i == 0:
        ax.set_ylabel("Spatial coordinate 2")

fig.colorbar(
    axes[0].collections[0],
    ax=axes[:3],
    location="bottom",
    shrink=0.8,
    label="Prevalence / fitted risk",
)
fig.colorbar(
    axes[3].collections[0],
    ax=axes[3],
    location="bottom",
    shrink=0.8,
    label="Scan − Dense",
)
fig.suptitle(
    "London LSOA MAP spatial fit at N=4994",
    fontsize=14,
)

for ext in ("png", "pdf"):
    fig.savefig(
        OUT_ROOT / f"london_map_spatial_fit.{ext}",
        dpi=300 if ext == "png" else None,
        bbox_inches="tight",
    )
plt.show()
plt.close(fig)


# Figure B: held-out agreement and predictive accuracy
fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 5),
    constrained_layout=True,
)

# Dense vs Scan held-out
lo = min(dense_p[held].min(), scan_p[held].min())
hi = max(dense_p[held].max(), scan_p[held].max())

axes[0].scatter(
    dense_p[held],
    scan_p[held],
    s=10,
    alpha=0.5,
)
axes[0].plot(
    [lo, hi], [lo, hi],
    linestyle="--",
)
axes[0].set_xlabel("Dense MAP predicted risk")
axes[0].set_ylabel("Scan MAP predicted risk")
axes[0].set_title(
    "Held-out Dense vs Scan\n"
    f"corr={comparison['dense_vs_scan_heldout']['correlation']:.6f}, "
    f"RMSE={comparison['dense_vs_scan_heldout']['rmse']:.5f}"
)

# Observed vs predicted held-out
axes[1].scatter(
    prevalence[held],
    dense_p[held],
    s=10,
    alpha=0.45,
    label="Dense",
)
axes[1].scatter(
    prevalence[held],
    scan_p[held],
    s=10,
    alpha=0.45,
    label="Scan",
)
axes[1].axhline(
    baseline_p0,
    linestyle=":",
    linewidth=1.5,
    label="Constant-risk baseline",
)
lo2 = min(
    prevalence[held].min(),
    dense_p[held].min(),
    scan_p[held].min(),
)
hi2 = max(
    prevalence[held].max(),
    dense_p[held].max(),
    scan_p[held].max(),
)
axes[1].plot(
    [lo2, hi2], [lo2, hi2],
    linestyle="--",
)
axes[1].set_xlabel("Observed held-out prevalence")
axes[1].set_ylabel("MAP predicted risk")
axes[1].set_title("Held-out predictive fit")
axes[1].legend()

for ext in ("png", "pdf"):
    fig.savefig(
        OUT_ROOT / f"london_map_heldout_agreement.{ext}",
        dpi=300 if ext == "png" else None,
        bbox_inches="tight",
    )
plt.show()
plt.close(fig)


# ============================================================
# 10. Final summary
# ============================================================

print("\n" + "=" * 80)
print("LONDON N=4994 FINAL DENSE-vs-SCAN MAP + BASELINE EXPERIMENT COMPLETE")
print("=" * 80)

print("\nDENSE MAP")
print(json.dumps(dense["summary"]["map"], indent=2))
print("Dense held-out:")
print(json.dumps(dense["summary"]["heldout_metrics"], indent=2))

print("\nSCAN MAP")
print(json.dumps(scan["summary"]["map"], indent=2))
print("Scan held-out:")
print(json.dumps(scan["summary"]["heldout_metrics"], indent=2))

print("\nCONSTANT-RISK BASELINE")
print("p0 =", baseline_p0)
print(json.dumps(baseline_heldout_metrics, indent=2))

print("\nDENSE vs SCAN")
print(json.dumps(comparison["dense_vs_scan_heldout"], indent=2))

print("\nRELATIVE IMPROVEMENT vs BASELINE")
print(json.dumps(comparison["relative_improvement_vs_baseline"], indent=2))

print("\nResults saved under:")
print(OUT_ROOT)

print("\nImportant claim boundary:")
print(
    "This is a MAP + held-out point-prediction experiment. "
    "It does NOT claim converged London posterior uncertainty."
)
