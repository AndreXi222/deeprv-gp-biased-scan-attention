
# ============================================================
# London N=4994 FINAL5000 post-processing only
#
# IMPORTANT:
#   * DOES NOT rerun Dense or Scan MAP.
#   * Reuses the already-saved 5000-step map_results.npz files.
#   * Fixes the constant-baseline correlation NaN issue.
#   * Produces final comparison JSON, table, and two figures.
# ============================================================

import os
import json
import shutil
import subprocess
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from google.colab import drive
drive.mount("/content/drive")

# ---------------- PATHS ----------------

DRIVE_ROOT = Path(
    "/content/REPLACE_WITH_YOUR_LONDON_STORAGE_ROOT"
)

OUT_ROOT = (
    DRIVE_ROOT
    / "results"
    / "MAP_Heldout_Dense_vs_Scan_FINAL5000_20260826"
)

DENSE_NPZ = OUT_ROOT / "dense_gp_biased" / "map_results.npz"
SCAN_NPZ = OUT_ROOT / "scan_gp_biased" / "map_results.npz"

INPUT_ZIP = (
    DRIVE_ROOT
    / "inputs"
    / "REPLACE_WITH_LONDON_INPUT_ARCHIVE.zip"
)

EXPECTED_INPUT_ZIP_SHA256 = (
    "REPLACE_WITH_INPUT_ARCHIVE_SHA256"
)

TMP_INPUT = Path("/content/london_final5000_postprocess_input")

# ---------------- HELPERS ----------------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def sanitize_json(obj):
    """Recursively replace NaN/inf with None so JSON is standards-compliant."""
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, np.generic):
        return sanitize_json(obj.item())
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    return obj

def write_json(path, value):
    value = sanitize_json(value)
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False),
        encoding="utf-8",
    )

def binomial_log_prob(y, n, p):
    # Stable enough here because p is clipped away from 0 and 1.
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    y = np.asarray(y, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)

    from scipy.special import gammaln
    return (
        gammaln(n + 1.0)
        - gammaln(y + 1.0)
        - gammaln(n - y + 1.0)
        + y * np.log(p)
        + (n - y) * np.log1p(-p)
    )

def metrics_for_mask(p_hat, mask, y, population):
    prevalence = y / population
    p = np.asarray(p_hat)[mask]
    obs = prevalence[mask]

    rmse = float(np.sqrt(np.mean((p - obs) ** 2)))
    mae = float(np.mean(np.abs(p - obs)))
    weighted_rmse = float(
        np.sqrt(
            np.sum(population[mask] * (p - obs) ** 2)
            / np.sum(population[mask])
        )
    )

    # A constant predictor has zero variance, so Pearson correlation
    # is mathematically undefined. Report None rather than NaN.
    if np.std(p) < 1e-12 or np.std(obs) < 1e-12:
        corr = None
    else:
        corr = float(np.corrcoef(p, obs)[0, 1])

    logp = binomial_log_prob(
        y[mask],
        population[mask],
        p,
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

# ---------------- VERIFY SAVED MAP OUTPUTS ----------------

for path in [DENSE_NPZ, SCAN_NPZ, INPUT_ZIP]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required saved file is missing:\n{path}"
        )

actual_sha = sha256(INPUT_ZIP)
print("Input ZIP SHA256:", actual_sha)
if actual_sha != EXPECTED_INPUT_ZIP_SHA256:
    raise RuntimeError(
        "Input ZIP identity mismatch.\n"
        f"expected={EXPECTED_INPUT_ZIP_SHA256}\n"
        f"actual={actual_sha}"
    )

print("Dense saved MAP:", DENSE_NPZ)
print("Scan saved MAP: ", SCAN_NPZ)
print("No MAP optimization will be rerun.")

# ---------------- LOAD ORIGINAL LONDON DATA ----------------

if TMP_INPUT.exists():
    shutil.rmtree(TMP_INPUT)
TMP_INPUT.mkdir(parents=True)

subprocess.run(
    ["unzip", "-q", str(INPUT_ZIP), "-d", str(TMP_INPUT)],
    check=True,
)

with np.load(TMP_INPUT / "experiment_inputs.npz") as d:
    s = np.asarray(d["spatial_locations"], dtype=np.float32)
    y = np.asarray(d["observed_counts"], dtype=np.float64)
    population = np.asarray(d["population"], dtype=np.float64)
    obs_mask = np.asarray(d["observation_mask"], dtype=bool)

held = ~obs_mask
prevalence = y / population

N = len(y)
print("\nLONDON DATA")
print("N =", N)
print("observed =", int(obs_mask.sum()))
print("heldout =", int(held.sum()))

if N != 4994 or int(obs_mask.sum()) != 2497 or int(held.sum()) != 2497:
    raise RuntimeError("Unexpected London split.")

# ---------------- LOAD FINAL 5000-STEP PREDICTIONS ----------------

with np.load(DENSE_NPZ) as d:
    dense_p = np.asarray(d["p_hat"], dtype=np.float64)
    dense_mu = np.asarray(d["mu"], dtype=np.float64)
    dense_var = float(np.asarray(d["var"]))
    dense_ls = float(np.asarray(d["ls"]))
    dense_beta = float(np.asarray(d["beta"]))

with np.load(SCAN_NPZ) as d:
    scan_p = np.asarray(d["p_hat"], dtype=np.float64)
    scan_mu = np.asarray(d["mu"], dtype=np.float64)
    scan_var = float(np.asarray(d["var"]))
    scan_ls = float(np.asarray(d["ls"]))
    scan_beta = float(np.asarray(d["beta"]))

if dense_p.shape != (N,) or scan_p.shape != (N,):
    raise RuntimeError(
        f"Unexpected prediction shapes: dense={dense_p.shape}, scan={scan_p.shape}"
    )

# ---------------- CONSTANT-RISK BASELINE ----------------

# Intercept-only Binomial MLE using ONLY observed/training LSOAs.
baseline_p0 = float(
    np.sum(y[obs_mask]) / np.sum(population[obs_mask])
)
baseline_p = np.full(N, baseline_p0, dtype=np.float64)

baseline_metrics = metrics_for_mask(
    baseline_p, held, y, population
)
dense_metrics = metrics_for_mask(
    dense_p, held, y, population
)
scan_metrics = metrics_for_mask(
    scan_p, held, y, population
)

# ---------------- DENSE-vs-SCAN FIDELITY ----------------

difference = scan_p - dense_p

dense_scan = {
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
}

comparison = {
    "status": "success_postprocess_only",
    "N": N,
    "observed_N": int(obs_mask.sum()),
    "heldout_N": int(held.sum()),
    "map_steps": 5000,
    "constant_risk_baseline": {
        "definition": (
            "Observed-only intercept-only Binomial MLE: "
            "sum(y_obs)/sum(n_obs)."
        ),
        "p0_observed_only": baseline_p0,
        "heldout_metrics": baseline_metrics,
    },
    "dense_map": {
        "var": dense_var,
        "ls": dense_ls,
        "beta": dense_beta,
        "heldout_metrics": dense_metrics,
    },
    "scan_map": {
        "var": scan_var,
        "ls": scan_ls,
        "beta": scan_beta,
        "heldout_metrics": scan_metrics,
    },
    "dense_vs_scan_heldout": dense_scan,
    "relative_change_vs_baseline": {
        # Positive means DeepRV reduces error versus baseline.
        "dense_rmse_reduction_fraction": float(
            1.0 - dense_metrics["rmse_prevalence"]
            / baseline_metrics["rmse_prevalence"]
        ),
        "scan_rmse_reduction_fraction": float(
            1.0 - scan_metrics["rmse_prevalence"]
            / baseline_metrics["rmse_prevalence"]
        ),
        "dense_mae_reduction_fraction": float(
            1.0 - dense_metrics["mae_prevalence"]
            / baseline_metrics["mae_prevalence"]
        ),
        "scan_mae_reduction_fraction": float(
            1.0 - scan_metrics["mae_prevalence"]
            / baseline_metrics["mae_prevalence"]
        ),
        "dense_mean_log_score_improvement": float(
            dense_metrics["mean_binomial_log_score"]
            - baseline_metrics["mean_binomial_log_score"]
        ),
        "scan_mean_log_score_improvement": float(
            scan_metrics["mean_binomial_log_score"]
            - baseline_metrics["mean_binomial_log_score"]
        ),
    },
    "interpretation_boundary": (
        "MAP point estimates only. Held-out outcomes were excluded from fitting. "
        "This does not establish converged London posterior uncertainty."
    ),
}

write_json(
    OUT_ROOT / "DENSE_SCAN_MAP_COMPARISON_FINAL5000.json",
    comparison,
)

# ---------------- FINAL TABLE ----------------

summary_table = pd.DataFrame([
    {
        "model": "Constant-risk baseline",
        "var_map": np.nan,
        "ls_map": np.nan,
        "beta_map": float(np.log(baseline_p0 / (1.0 - baseline_p0))),
        "heldout_n": baseline_metrics["n"],
        "heldout_rmse_prevalence": baseline_metrics["rmse_prevalence"],
        "heldout_population_weighted_rmse": baseline_metrics["population_weighted_rmse"],
        "heldout_mae_prevalence": baseline_metrics["mae_prevalence"],
        "heldout_correlation": np.nan,
        "heldout_mean_binomial_log_score": baseline_metrics["mean_binomial_log_score"],
        "heldout_total_binomial_log_score": baseline_metrics["total_binomial_log_score"],
    },
    {
        "model": "Dense DeepRV MAP (5000)",
        "var_map": dense_var,
        "ls_map": dense_ls,
        "beta_map": dense_beta,
        "heldout_n": dense_metrics["n"],
        "heldout_rmse_prevalence": dense_metrics["rmse_prevalence"],
        "heldout_population_weighted_rmse": dense_metrics["population_weighted_rmse"],
        "heldout_mae_prevalence": dense_metrics["mae_prevalence"],
        "heldout_correlation": dense_metrics["correlation"],
        "heldout_mean_binomial_log_score": dense_metrics["mean_binomial_log_score"],
        "heldout_total_binomial_log_score": dense_metrics["total_binomial_log_score"],
    },
    {
        "model": "Scan DeepRV MAP (5000)",
        "var_map": scan_var,
        "ls_map": scan_ls,
        "beta_map": scan_beta,
        "heldout_n": scan_metrics["n"],
        "heldout_rmse_prevalence": scan_metrics["rmse_prevalence"],
        "heldout_population_weighted_rmse": scan_metrics["population_weighted_rmse"],
        "heldout_mae_prevalence": scan_metrics["mae_prevalence"],
        "heldout_correlation": scan_metrics["correlation"],
        "heldout_mean_binomial_log_score": scan_metrics["mean_binomial_log_score"],
        "heldout_total_binomial_log_score": scan_metrics["total_binomial_log_score"],
    },
])

summary_table.to_csv(
    OUT_ROOT / "map_heldout_summary_FINAL5000.csv",
    index=False,
)

prediction_table = pd.DataFrame({
    "index": np.arange(N),
    "x": s[:, 0],
    "y": s[:, 1],
    "observed_for_inference": obs_mask.astype(int),
    "heldout": held.astype(int),
    "observed_count": y,
    "population": population,
    "observed_prevalence": prevalence,
    "constant_risk_baseline_p": baseline_p,
    "dense_map_p": dense_p,
    "scan_map_p": scan_p,
    "scan_minus_dense": difference,
})

prediction_table.to_csv(
    OUT_ROOT / "per_location_map_predictions_FINAL5000.csv",
    index=False,
)

# ---------------- FIGURE 1: SPATIAL FIT ----------------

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
            s[:, 0], s[:, 1],
            c=field, s=8,
            vmin=common_min, vmax=common_max,
            cmap="viridis",
        )
    else:
        lim = max(float(np.max(np.abs(field))), 1e-12)
        sc = ax.scatter(
            s[:, 0], s[:, 1],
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
    "London LSOA final 5000-step MAP spatial fit at N=4994",
    fontsize=14,
)

fig.savefig(
    OUT_ROOT / "london_map_spatial_fit_FINAL5000.png",
    dpi=300,
    bbox_inches="tight",
)
fig.savefig(
    OUT_ROOT / "london_map_spatial_fit_FINAL5000.pdf",
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

# ---------------- FIGURE 2: HELD-OUT ----------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 5),
    constrained_layout=True,
)

# Dense vs Scan held-out fidelity.
lo = min(dense_p[held].min(), scan_p[held].min())
hi = max(dense_p[held].max(), scan_p[held].max())

axes[0].scatter(
    dense_p[held],
    scan_p[held],
    s=10,
    alpha=0.5,
)
axes[0].plot(
    [lo, hi],
    [lo, hi],
    linestyle="--",
)
axes[0].set_xlabel("Dense MAP predicted risk")
axes[0].set_ylabel("Scan MAP predicted risk")
axes[0].set_title(
    "Held-out Dense vs Scan\n"
    f"corr={dense_scan['correlation']:.6f}, "
    f"RMSE={dense_scan['rmse']:.5f}"
)

# Held-out observed vs fitted, with baseline horizontal line.
axes[1].scatter(
    prevalence[held],
    dense_p[held],
    s=10,
    alpha=0.42,
    label="Dense",
)
axes[1].scatter(
    prevalence[held],
    scan_p[held],
    s=10,
    alpha=0.42,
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
    [lo2, hi2],
    [lo2, hi2],
    linestyle="--",
)
axes[1].set_xlabel("Observed held-out prevalence")
axes[1].set_ylabel("Predicted risk")
axes[1].set_title("Held-out predictive fit")
axes[1].legend()

fig.savefig(
    OUT_ROOT / "london_map_heldout_agreement_FINAL5000.png",
    dpi=300,
    bbox_inches="tight",
)
fig.savefig(
    OUT_ROOT / "london_map_heldout_agreement_FINAL5000.pdf",
    bbox_inches="tight",
)
plt.show()
plt.close(fig)

# ---------------- PRINT FINAL RESULTS ----------------

print("\n" + "=" * 80)
print("FINAL5000 POST-PROCESSING COMPLETE")
print("=" * 80)

print("\nCONSTANT-RISK BASELINE")
print("p0 =", baseline_p0)
print(json.dumps(sanitize_json(baseline_metrics), indent=2))

print("\nDENSE 5000 held-out")
print(json.dumps(sanitize_json(dense_metrics), indent=2))

print("\nSCAN 5000 held-out")
print(json.dumps(sanitize_json(scan_metrics), indent=2))

print("\nDENSE vs SCAN held-out")
print(json.dumps(sanitize_json(dense_scan), indent=2))

print("\nCHANGE vs BASELINE")
print(json.dumps(
    sanitize_json(comparison["relative_change_vs_baseline"]),
    indent=2,
))

print("\nSaved final files under:")
print(OUT_ROOT)

print("\nNo Dense/Scan MAP optimization was rerun.")
