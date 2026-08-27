# ============================================================
# N=1024 Dense-vs-Scan FINAL EVALUATION (single Colab cell)
# Read-only: does NOT run NUTS and does NOT modify posterior chains.
# ============================================================

from __future__ import annotations

import json
import math
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance
import arviz as az

# ------------------------------------------------------------
# 0. Mount Google Drive
# ------------------------------------------------------------
try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception as exc:
    print('Drive mount note:', exc)

ROOT = Path('/content/REPLACE_WITH_YOUR_N1024_RESULTS_ROOT')
FORMAL_ROOT = ROOT / 'formal'
DATASET_PATH = ROOT / 'inference_dataset' / 'synthetic_n1024_dataset.npz'
REPORT_DIR = ROOT / 'reports_dense_scan_only'
REPORT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_N = 1024
TRUE_LS = 20.0
TRUE_BETA = 1.0
TRUE_VARIANCE = 1.0
JITTER = 5e-4
EXPECTED_CHAINS = 2
EXPECTED_DRAWS = 2000
METHODS = ('dense', 'scan')
CHAIN_SLOTS = (1, 2)

print('ROOT:', ROOT)
print('REPORT_DIR:', REPORT_DIR)

# ------------------------------------------------------------
# 1. Utilities
# ------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding='utf-8'))


def npz_keys(path: Path) -> list[str]:
    with np.load(path, allow_pickle=False) as d:
        return list(d.files)


def first_key(mapping, aliases: list[str], required: bool = True):
    keys = set(mapping.files if hasattr(mapping, 'files') else mapping.keys())
    for key in aliases:
        if key in keys:
            return key
    if required:
        raise KeyError(f'None of aliases found: {aliases}; available={sorted(keys)}')
    return None


def normalize_single_chain_array(x: np.ndarray, expected_draws: int = EXPECTED_DRAWS) -> np.ndarray:
    """Return one chain as [draw, ...]. Handles saved [1, draw, ...] or [draw, ...]."""
    x = np.asarray(x)
    if x.ndim >= 2 and x.shape[0] == 1 and x.shape[1] == expected_draws:
        x = x[0]
    if x.shape[0] != expected_draws:
        raise ValueError(f'Expected first dimension {expected_draws}, got {x.shape}')
    return x


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError((a.shape, b.shape))
    if np.std(a) == 0 or np.std(b) == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.mean(np.abs(a - b)))


def coverage(truth: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    truth = np.asarray(truth)
    lo = np.asarray(lo)
    hi = np.asarray(hi)
    return float(np.mean((truth >= lo) & (truth <= hi)))


def safe_float(x):
    if x is None:
        return None
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return float(x)


def json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj

# ------------------------------------------------------------
# 2. Validate/load dataset
# ------------------------------------------------------------
if not DATASET_PATH.is_file():
    raise FileNotFoundError(DATASET_PATH)

print('\nDATASET SHA256:', sha256(DATASET_PATH))
print('DATASET KEYS:', npz_keys(DATASET_PATH))

with np.load(DATASET_PATH, allow_pickle=False) as ds:
    # Flexible aliases so the cell remains robust to the exact dataset field names.
    k_coords = first_key(ds, ['coords', 'coordinates', 's', 'locations', 'x', 'X'], required=False)
    k_mu = first_key(ds, ['mu_true', 'true_mu', 'mu', 'f_true', 'true_f', 'f', 'latent_mu'], required=False)
    k_z = first_key(ds, ['z_true', 'true_z', 'z', 'latent_z'], required=False)
    k_y = first_key(ds, ['y', 'counts', 'observations', 'obs'], required=False)
    k_rate = first_key(ds, ['rate_true', 'true_rate', 'rate', 'lambda_true', 'lam_true', 'intensity_true'], required=False)

    coords = None if k_coords is None else np.asarray(ds[k_coords])
    mu_true = None if k_mu is None else np.asarray(ds[k_mu]).squeeze()
    z_true = None if k_z is None else np.asarray(ds[k_z]).squeeze()
    y_obs = None if k_y is None else np.asarray(ds[k_y]).squeeze()
    rate_true_saved = None if k_rate is None else np.asarray(ds[k_rate]).squeeze()

# Infer/check N from whichever array is available.
candidate_n = []
for arr in (mu_true, z_true, y_obs, rate_true_saved):
    if arr is not None and arr.ndim >= 1:
        candidate_n.append(arr.shape[0])
if coords is not None:
    candidate_n.append(coords.shape[0])
if not candidate_n:
    raise RuntimeError('Could not infer N from dataset.')
if len(set(candidate_n)) != 1:
    raise RuntimeError(f'Inconsistent dataset lengths: {candidate_n}')
N = candidate_n[0]
if N != EXPECTED_N:
    raise RuntimeError(f'Expected N={EXPECTED_N}, found N={N}')

# Fallback: reconstruct true latent GP if dataset did not save mu but did save coords+z.
if mu_true is None:
    if coords is None or z_true is None:
        raise RuntimeError(
            'Dataset does not expose true mu and cannot reconstruct it because coords/z are missing.'
        )
    c = np.asarray(coords, dtype=np.float64)
    if c.ndim != 2:
        raise ValueError(f'coords must be [N,d], got {c.shape}')
    diff = c[:, None, :] - c[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    K = TRUE_VARIANCE * np.exp(-dist / TRUE_LS)
    K[np.diag_indices_from(K)] += JITTER
    L = np.linalg.cholesky(K)
    mu_true = L @ np.asarray(z_true, dtype=np.float64)
    print('Reconstructed mu_true from coords + z_true using Matern-1/2 kernel.')

mu_true = np.asarray(mu_true, dtype=np.float64).reshape(N)
rate_true = (
    np.asarray(rate_true_saved, dtype=np.float64).reshape(N)
    if rate_true_saved is not None
    else np.exp(TRUE_BETA + mu_true)
)

print('N =', N)
print('true lengthscale =', TRUE_LS)
print('true beta =', TRUE_BETA)
print('mu_true range =', (float(mu_true.min()), float(mu_true.max())))
print('rate_true range =', (float(rate_true.min()), float(rate_true.max())))

# ------------------------------------------------------------
# 3. Load the four completed formal chains
# ------------------------------------------------------------
posterior = {}
run_summaries = {}
runtime_rows = []

for method in METHODS:
    chain_arrays = {k: [] for k in ('beta', 'ls', 'mu', 'z')}
    run_summaries[method] = []

    for slot in CHAIN_SLOTS:
        run_dir = FORMAL_ROOT / method / f'chain_{slot}'
        p_path = run_dir / 'posterior_samples.npz'
        e_path = run_dir / 'extra_fields.npz'
        s_path = run_dir / 'RUN_SUMMARY.json'

        for p in (p_path, e_path, s_path):
            if not p.is_file():
                raise FileNotFoundError(p)

        s = load_json(s_path)
        if s.get('status') != 'success':
            raise RuntimeError(f'{method} chain {slot} status={s.get("status")}')
        if int(s.get('retained_samples', -1)) != EXPECTED_DRAWS:
            raise RuntimeError(f'{method} chain {slot} retained_samples mismatch')
        if int(s.get('divergences', -1)) < 0:
            raise RuntimeError(f'{method} chain {slot}: invalid divergence count')

        run_summaries[method].append(s)

        launch_path = ROOT / 'launch_configs' / f'formal_{method}_chain{slot}.json'
        gpu = None
        if launch_path.is_file():
            gpu = load_json(launch_path).get('gpu')

        runtime_rows.append({
            'method': method,
            'chain': slot,
            'gpu': gpu,
            'runtime_seconds': safe_float(s.get('runtime_seconds')),
            'runtime_minutes': safe_float(s.get('runtime_seconds')) / 60.0,
            'final_adapted_step_size': safe_float(s.get('final_adapted_step_size')),
            'mean_acceptance': safe_float(s.get('mean_acceptance')),
            'mean_num_steps': safe_float(s.get('mean_num_steps')),
            'max_num_steps': int(s.get('max_num_steps')),
            'max_tree_depth_saturation_fraction': safe_float(s.get('max_tree_depth_saturation_fraction')),
            'divergences': int(s.get('divergences')),
            'posterior_sha256': sha256(p_path),
            'extra_fields_sha256': sha256(e_path),
        })

        with np.load(p_path, allow_pickle=False) as p:
            print(f'\n{method.upper()} chain {slot} posterior keys:', p.files)
            for var in chain_arrays:
                if var not in p.files:
                    raise KeyError(f'{p_path}: missing posterior variable {var}; keys={p.files}')
                arr = normalize_single_chain_array(np.asarray(p[var]))

                # NumPyro may preserve a singleton model/batch axis for spatial
                # latent variables.  For this workflow z can therefore be saved
                # as [draw, 1, N] rather than [draw, N].  Canonicalise these
                # harmless singleton axes before stacking chains/diagnostics.
                if var in ("z", "mu"):
                    if arr.ndim == 3 and arr.shape[1] == 1 and arr.shape[2] == N:
                        arr = arr[:, 0, :]
                    elif arr.ndim == 3 and arr.shape[1] == N and arr.shape[2] == 1:
                        arr = arr[:, :, 0]

                chain_arrays[var].append(arr)

    posterior[method] = {
        var: np.stack(arrs, axis=0)
        for var, arrs in chain_arrays.items()
    }

    print(f'\n{method.upper()} COMBINED SHAPES:')
    for var, arr in posterior[method].items():
        print(f'  {var}: {arr.shape}')

    # Strict expected shapes.
    if posterior[method]['beta'].shape[:2] != (EXPECTED_CHAINS, EXPECTED_DRAWS):
        raise RuntimeError(f'{method} beta shape mismatch')
    if posterior[method]['ls'].shape[:2] != (EXPECTED_CHAINS, EXPECTED_DRAWS):
        raise RuntimeError(f'{method} ls shape mismatch')
    if posterior[method]['mu'].shape != (EXPECTED_CHAINS, EXPECTED_DRAWS, N):
        raise RuntimeError(f'{method} mu shape mismatch: {posterior[method]["mu"].shape}')
    if posterior[method]['z'].shape != (EXPECTED_CHAINS, EXPECTED_DRAWS, N):
        raise RuntimeError(f'{method} z shape mismatch: {posterior[method]["z"].shape}')

print('\nCHAIN SHAPE CHECK: PASS')

runtime_df = pd.DataFrame(runtime_rows)
runtime_df.to_csv(REPORT_DIR / 'runtime_summary.csv', index=False)

# ------------------------------------------------------------
# 4. ArviZ convergence diagnostics
# ------------------------------------------------------------
def diagnostics_for_method(method: str) -> dict:
    p = posterior[method]
    idata = az.from_dict(
        posterior={
            'ls': p['ls'],
            'beta': p['beta'],
            'z': p['z'],
            'mu': p['mu'],
        }
    )

    def scalar_diag(var: str):
        r = float(np.asarray(az.rhat(idata, var_names=[var], method='rank')[var]).squeeze())
        eb = float(np.asarray(az.ess(idata, var_names=[var], method='bulk')[var]).squeeze())
        et = float(np.asarray(az.ess(idata, var_names=[var], method='tail')[var]).squeeze())
        return r, eb, et

    ls_rhat, ls_bulk, ls_tail = scalar_diag('ls')
    beta_rhat, beta_bulk, beta_tail = scalar_diag('beta')

    out = {
        'ls_rhat': ls_rhat,
        'ls_bulk_ess': ls_bulk,
        'ls_tail_ess': ls_tail,
        'beta_rhat': beta_rhat,
        'beta_bulk_ess': beta_bulk,
        'beta_tail_ess': beta_tail,
    }

    for var in ('z', 'mu'):
        rhat = np.asarray(az.rhat(idata, var_names=[var], method='rank')[var]).ravel()
        bulk = np.asarray(az.ess(idata, var_names=[var], method='bulk')[var]).ravel()
        tail = np.asarray(az.ess(idata, var_names=[var], method='tail')[var]).ravel()
        out.update({
            f'{var}_max_rhat': float(np.nanmax(rhat)),
            f'{var}_median_rhat': float(np.nanmedian(rhat)),
            f'{var}_min_bulk_ess': float(np.nanmin(bulk)),
            f'{var}_median_bulk_ess': float(np.nanmedian(bulk)),
            f'{var}_min_tail_ess': float(np.nanmin(tail)),
            f'{var}_median_tail_ess': float(np.nanmedian(tail)),
        })

    summaries = run_summaries[method]
    out.update({
        'divergences': int(sum(int(s['divergences']) for s in summaries)),
        'mean_acceptance': float(np.mean([float(s['mean_acceptance']) for s in summaries])),
        'mean_num_steps': float(np.mean([float(s['mean_num_steps']) for s in summaries])),
        'max_num_steps': int(max(int(s['max_num_steps']) for s in summaries)),
        'max_tree_depth_saturation_fraction': float(
            np.mean([float(s['max_tree_depth_saturation_fraction']) for s in summaries])
        ),
    })

    rhat_values = [
        out['ls_rhat'], out['beta_rhat'], out['z_max_rhat'], out['mu_max_rhat']
    ]
    out['scalar_rhat_pass_1_01'] = bool(max(out['ls_rhat'], out['beta_rhat']) < 1.01)
    out['all_rhat_pass_1_01'] = bool(max(rhat_values) < 1.01)
    out['no_divergences'] = bool(out['divergences'] == 0)
    out['no_max_depth_saturation'] = bool(out['max_tree_depth_saturation_fraction'] == 0.0)
    return out

convergence = {m: diagnostics_for_method(m) for m in METHODS}

print('\n=== CONVERGENCE ===')
for m in METHODS:
    print('\n', m.upper())
    print(json.dumps(json_ready(convergence[m]), indent=2))

# ------------------------------------------------------------
# 5. Scalar posterior summaries: lengthscale and beta
# ------------------------------------------------------------
def scalar_summary(x: np.ndarray, truth: float) -> dict:
    f = np.asarray(x, dtype=np.float64).reshape(-1)
    q025, q50, q975 = np.quantile(f, [0.025, 0.5, 0.975])
    return {
        'mean': float(np.mean(f)),
        'median': float(q50),
        'sd': float(np.std(f, ddof=1)),
        'q025': float(q025),
        'q975': float(q975),
        'true_value': float(truth),
        'true_covered_95': bool(q025 <= truth <= q975),
        'mean_abs_error_to_truth': float(abs(np.mean(f) - truth)),
    }

scalar_post = {}
for m in METHODS:
    scalar_post[m] = {
        'ls': scalar_summary(posterior[m]['ls'], TRUE_LS),
        'beta': scalar_summary(posterior[m]['beta'], TRUE_BETA),
    }

# ------------------------------------------------------------
# 6. Truth recovery for latent mu and Poisson rate
# ------------------------------------------------------------
def truth_recovery(method: str) -> tuple[dict, dict]:
    p = posterior[method]
    mu_draws = np.asarray(p['mu'], dtype=np.float64).reshape(-1, N)
    beta_draws = np.asarray(p['beta'], dtype=np.float64).reshape(-1, 1)

    mu_mean = np.mean(mu_draws, axis=0)
    mu_q10, mu_q025, mu_q975, mu_q90 = None, None, None, None

    # Compute both 80% and 95% intervals.
    mu_q10, mu_q90 = np.quantile(mu_draws, [0.10, 0.90], axis=0)
    mu_q025, mu_q975 = np.quantile(mu_draws, [0.025, 0.975], axis=0)

    # Rate = exp(beta + mu) for each posterior draw/location.
    # 4000 x 1024 is manageable on CPU RAM; delete after summary.
    rate_draws = np.exp(beta_draws + mu_draws)
    rate_mean = np.mean(rate_draws, axis=0)
    rate_q10, rate_q90 = np.quantile(rate_draws, [0.10, 0.90], axis=0)
    rate_q025, rate_q975 = np.quantile(rate_draws, [0.025, 0.975], axis=0)

    metrics = {
        'latent_mu_rmse_to_truth': rmse(mu_mean, mu_true),
        'latent_mu_mae_to_truth': mae(mu_mean, mu_true),
        'latent_mu_corr_to_truth': pearson_corr(mu_mean, mu_true),
        'latent_mu_80_coverage': coverage(mu_true, mu_q10, mu_q90),
        'latent_mu_95_coverage': coverage(mu_true, mu_q025, mu_q975),
        'rate_rmse_to_truth': rmse(rate_mean, rate_true),
        'rate_mae_to_truth': mae(rate_mean, rate_true),
        'rate_corr_to_truth': pearson_corr(rate_mean, rate_true),
        'rate_80_coverage': coverage(rate_true, rate_q10, rate_q90),
        'rate_95_coverage': coverage(rate_true, rate_q025, rate_q975),
    }

    objects = {
        'mu_mean': mu_mean,
        'mu_q10': mu_q10,
        'mu_q90': mu_q90,
        'mu_q025': mu_q025,
        'mu_q975': mu_q975,
        'rate_mean': rate_mean,
        'rate_q10': rate_q10,
        'rate_q90': rate_q90,
        'rate_q025': rate_q025,
        'rate_q975': rate_q975,
    }

    del rate_draws
    return metrics, objects

truth_metrics = {}
truth_objects = {}
for m in METHODS:
    truth_metrics[m], truth_objects[m] = truth_recovery(m)

# ------------------------------------------------------------
# 7. Dense-vs-Scan posterior comparison
# ------------------------------------------------------------
dense_ls = posterior['dense']['ls'].reshape(-1).astype(np.float64)
scan_ls = posterior['scan']['ls'].reshape(-1).astype(np.float64)
dense_beta = posterior['dense']['beta'].reshape(-1).astype(np.float64)
scan_beta = posterior['scan']['beta'].reshape(-1).astype(np.float64)

comparison = {
    'lengthscale_posterior_mean_abs_difference': float(abs(dense_ls.mean() - scan_ls.mean())),
    'lengthscale_posterior_mean_relative_difference_vs_dense': float(
        abs(dense_ls.mean() - scan_ls.mean()) / max(abs(dense_ls.mean()), 1e-12)
    ),
    'beta_posterior_mean_abs_difference': float(abs(dense_beta.mean() - scan_beta.mean())),
    'beta_posterior_mean_relative_difference_vs_dense': float(
        abs(dense_beta.mean() - scan_beta.mean()) / max(abs(dense_beta.mean()), 1e-12)
    ),
    'wasserstein_w1_lengthscale': float(wasserstein_distance(dense_ls, scan_ls)),
    'wasserstein_w1_beta': float(wasserstein_distance(dense_beta, scan_beta)),
    'latent_posterior_mean_rmse_dense_vs_scan': rmse(
        truth_objects['dense']['mu_mean'], truth_objects['scan']['mu_mean']
    ),
    'latent_posterior_mean_corr_dense_vs_scan': pearson_corr(
        truth_objects['dense']['mu_mean'], truth_objects['scan']['mu_mean']
    ),
    'rate_posterior_mean_rmse_dense_vs_scan': rmse(
        truth_objects['dense']['rate_mean'], truth_objects['scan']['rate_mean']
    ),
    'rate_posterior_mean_corr_dense_vs_scan': pearson_corr(
        truth_objects['dense']['rate_mean'], truth_objects['scan']['rate_mean']
    ),
}

# Runtime summary + hardware caveat flag.
runtime_method = runtime_df.groupby('method', as_index=False).agg(
    runtime_seconds_mean=('runtime_seconds', 'mean'),
    runtime_seconds_min=('runtime_seconds', 'min'),
    runtime_seconds_max=('runtime_seconds', 'max'),
)
runtime_means = dict(zip(runtime_method['method'], runtime_method['runtime_seconds_mean']))
comparison['observed_end_to_end_runtime_ratio_scan_over_dense'] = float(
    runtime_means['scan'] / runtime_means['dense']
)

all_gpus = runtime_df['gpu'].dropna().astype(str).tolist()
hardware_controlled = len(set(all_gpus)) <= 1 and len(all_gpus) == len(runtime_df)
comparison['runtime_hardware_fully_controlled'] = bool(hardware_controlled)
comparison['runtime_gpu_labels'] = sorted(set(all_gpus))

# ------------------------------------------------------------
# 8. Save tabular summaries
# ------------------------------------------------------------
method_rows = []
for m in METHODS:
    row = {'method': m}
    row.update(convergence[m])
    row.update({f'ls_{k}': v for k, v in scalar_post[m]['ls'].items()})
    row.update({f'beta_{k}': v for k, v in scalar_post[m]['beta'].items()})
    row.update(truth_metrics[m])
    sub = runtime_df[runtime_df['method'] == m]
    row['runtime_seconds_mean'] = float(sub['runtime_seconds'].mean())
    row['runtime_minutes_mean'] = float(sub['runtime_minutes'].mean())
    method_rows.append(row)

method_df = pd.DataFrame(method_rows)
method_df.to_csv(REPORT_DIR / 'method_summary.csv', index=False)

pd.DataFrame([
    {'metric': k, 'value': json.dumps(v) if isinstance(v, (list, dict)) else v}
    for k, v in comparison.items()
]).to_csv(REPORT_DIR / 'dense_scan_comparison.csv', index=False)

truth_df = pd.DataFrame([
    {'method': m, **truth_metrics[m]} for m in METHODS
])
truth_df.to_csv(REPORT_DIR / 'truth_recovery_supplement.csv', index=False)

conv_df = pd.DataFrame([
    {'method': m, **convergence[m]} for m in METHODS
])
conv_df.to_csv(REPORT_DIR / 'convergence_summary.csv', index=False)

# Save per-location posterior means/intervals for reproducibility.
location_df = pd.DataFrame({
    'location_index': np.arange(N),
    'mu_true': mu_true,
    'rate_true': rate_true,
    'dense_mu_mean': truth_objects['dense']['mu_mean'],
    'scan_mu_mean': truth_objects['scan']['mu_mean'],
    'dense_mu_q10': truth_objects['dense']['mu_q10'],
    'dense_mu_q90': truth_objects['dense']['mu_q90'],
    'scan_mu_q10': truth_objects['scan']['mu_q10'],
    'scan_mu_q90': truth_objects['scan']['mu_q90'],
    'dense_rate_mean': truth_objects['dense']['rate_mean'],
    'scan_rate_mean': truth_objects['scan']['rate_mean'],
    'dense_rate_q10': truth_objects['dense']['rate_q10'],
    'dense_rate_q90': truth_objects['dense']['rate_q90'],
    'scan_rate_q10': truth_objects['scan']['rate_q10'],
    'scan_rate_q90': truth_objects['scan']['rate_q90'],
})
if coords is not None and coords.ndim == 2:
    for j in range(coords.shape[1]):
        location_df[f'coord_{j}'] = coords[:, j]
location_df.to_csv(REPORT_DIR / 'per_location_posterior_summary.csv', index=False)

# ------------------------------------------------------------
# 9. Figures
# ------------------------------------------------------------
def save_trace(method: str, var: str, ylabel: str, path: Path):
    x = posterior[method][var]
    plt.figure(figsize=(10, 4))
    for c in range(x.shape[0]):
        plt.plot(np.arange(x.shape[1]), x[c], linewidth=0.7, alpha=0.85, label=f'chain {c+1}')
    plt.xlabel('retained draw')
    plt.ylabel(ylabel)
    plt.title(f'N=1024 {method.capitalize()} {ylabel} trace')
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()

for m in METHODS:
    save_trace(m, 'ls', 'lengthscale', REPORT_DIR / f'{m}_ls_trace.png')
    save_trace(m, 'beta', 'beta', REPORT_DIR / f'{m}_beta_trace.png')

# Posterior overlays.
plt.figure(figsize=(8, 5))
plt.hist(dense_ls, bins=60, density=True, histtype='step', linewidth=1.8, label='Dense')
plt.hist(scan_ls, bins=60, density=True, histtype='step', linewidth=1.8, label='Scan')
plt.axvline(TRUE_LS, linestyle='--', linewidth=1.2, label='true = 20')
plt.xlabel('lengthscale')
plt.ylabel('density')
plt.title('N=1024 lengthscale posterior: Dense vs Scan')
plt.legend()
plt.tight_layout()
plt.savefig(REPORT_DIR / 'posterior_lengthscale_dense_vs_scan.png', dpi=180)
plt.close()

plt.figure(figsize=(8, 5))
plt.hist(dense_beta, bins=60, density=True, histtype='step', linewidth=1.8, label='Dense')
plt.hist(scan_beta, bins=60, density=True, histtype='step', linewidth=1.8, label='Scan')
plt.axvline(TRUE_BETA, linestyle='--', linewidth=1.2, label='true = 1')
plt.xlabel('beta')
plt.ylabel('density')
plt.title('N=1024 beta posterior: Dense vs Scan')
plt.legend()
plt.tight_layout()
plt.savefig(REPORT_DIR / 'posterior_beta_dense_vs_scan.png', dpi=180)
plt.close()

# Truth-vs-posterior-mean plots.
plt.figure(figsize=(6, 6))
plt.scatter(mu_true, truth_objects['dense']['mu_mean'], s=10, alpha=0.55, label='Dense')
plt.scatter(mu_true, truth_objects['scan']['mu_mean'], s=10, alpha=0.55, label='Scan')
mn = min(mu_true.min(), truth_objects['dense']['mu_mean'].min(), truth_objects['scan']['mu_mean'].min())
mx = max(mu_true.max(), truth_objects['dense']['mu_mean'].max(), truth_objects['scan']['mu_mean'].max())
plt.plot([mn, mx], [mn, mx], linestyle='--', linewidth=1)
plt.xlabel('true latent mu')
plt.ylabel('posterior mean latent mu')
plt.title('N=1024 latent truth recovery')
plt.legend()
plt.tight_layout()
plt.savefig(REPORT_DIR / 'latent_truth_vs_posterior_mean.png', dpi=180)
plt.close()

plt.figure(figsize=(6, 6))
plt.scatter(rate_true, truth_objects['dense']['rate_mean'], s=10, alpha=0.55, label='Dense')
plt.scatter(rate_true, truth_objects['scan']['rate_mean'], s=10, alpha=0.55, label='Scan')
mn = min(rate_true.min(), truth_objects['dense']['rate_mean'].min(), truth_objects['scan']['rate_mean'].min())
mx = max(rate_true.max(), truth_objects['dense']['rate_mean'].max(), truth_objects['scan']['rate_mean'].max())
plt.plot([mn, mx], [mn, mx], linestyle='--', linewidth=1)
plt.xlabel('true Poisson rate')
plt.ylabel('posterior mean Poisson rate')
plt.title('N=1024 rate truth recovery')
plt.legend()
plt.tight_layout()
plt.savefig(REPORT_DIR / 'rate_truth_vs_posterior_mean.png', dpi=180)
plt.close()

# Dense-vs-Scan posterior mean agreement.
plt.figure(figsize=(6, 6))
plt.scatter(truth_objects['dense']['mu_mean'], truth_objects['scan']['mu_mean'], s=10, alpha=0.6)
mn = min(truth_objects['dense']['mu_mean'].min(), truth_objects['scan']['mu_mean'].min())
mx = max(truth_objects['dense']['mu_mean'].max(), truth_objects['scan']['mu_mean'].max())
plt.plot([mn, mx], [mn, mx], linestyle='--', linewidth=1)
plt.xlabel('Dense posterior mean mu')
plt.ylabel('Scan posterior mean mu')
plt.title('N=1024 Dense-vs-Scan latent agreement')
plt.tight_layout()
plt.savefig(REPORT_DIR / 'dense_scan_latent_posterior_mean_agreement.png', dpi=180)
plt.close()

# ------------------------------------------------------------
# 10. Final JSON report
# ------------------------------------------------------------
final_report = {
    'experiment': 'N1024 synthetic Dense-vs-Scan statistical validation',
    'read_only_evaluation': True,
    'dataset': {
        'path': str(DATASET_PATH),
        'sha256': sha256(DATASET_PATH),
        'n': N,
        'true_lengthscale': TRUE_LS,
        'true_beta': TRUE_BETA,
        'variance': TRUE_VARIANCE,
        'jitter': JITTER,
        'dataset_keys': npz_keys(DATASET_PATH),
    },
    'posterior_shapes': {
        m: {k: list(v.shape) for k, v in posterior[m].items()}
        for m in METHODS
    },
    'convergence': convergence,
    'scalar_posteriors': scalar_post,
    'truth_recovery': truth_metrics,
    'dense_scan_comparison': comparison,
    'runtime_chains': runtime_rows,
    'runtime_method_summary': runtime_method.to_dict(orient='records'),
    'interpretation_flags': {
        'dense_converged_by_rhat_divergence_depth_checks': bool(
            convergence['dense']['all_rhat_pass_1_01']
            and convergence['dense']['no_divergences']
            and convergence['dense']['no_max_depth_saturation']
        ),
        'scan_converged_by_rhat_divergence_depth_checks': bool(
            convergence['scan']['all_rhat_pass_1_01']
            and convergence['scan']['no_divergences']
            and convergence['scan']['no_max_depth_saturation']
        ),
        'runtime_ratio_is_hardware_controlled': bool(hardware_controlled),
        'runtime_ratio_label': (
            'same-hardware end-to-end NUTS runtime ratio'
            if hardware_controlled
            else 'observed end-to-end NUTS runtime ratio; GPU labels differ/missing, so not a strict hardware-controlled benchmark'
        ),
    },
    'files_written': [
        'method_summary.csv',
        'dense_scan_comparison.csv',
        'truth_recovery_supplement.csv',
        'convergence_summary.csv',
        'runtime_summary.csv',
        'per_location_posterior_summary.csv',
        'posterior_lengthscale_dense_vs_scan.png',
        'posterior_beta_dense_vs_scan.png',
        'dense_ls_trace.png',
        'dense_beta_trace.png',
        'scan_ls_trace.png',
        'scan_beta_trace.png',
        'latent_truth_vs_posterior_mean.png',
        'rate_truth_vs_posterior_mean.png',
        'dense_scan_latent_posterior_mean_agreement.png',
        'FINAL_DENSE_SCAN_EVALUATION.json',
    ],
}

final_path = REPORT_DIR / 'FINAL_DENSE_SCAN_EVALUATION.json'
final_path.write_text(json.dumps(json_ready(final_report), indent=2), encoding='utf-8')

# ------------------------------------------------------------
# 11. Compact final console summary
# ------------------------------------------------------------
print('\n' + '=' * 72)
print('N=1024 DENSE-vs-SCAN FINAL EVALUATION COMPLETE')
print('=' * 72)

for m in METHODS:
    c = convergence[m]
    ls = scalar_post[m]['ls']
    be = scalar_post[m]['beta']
    tr = truth_metrics[m]
    print(f'\n[{m.upper()}]')
    print(f"max R-hat (z/mu/scalars): {max(c['z_max_rhat'], c['mu_max_rhat'], c['ls_rhat'], c['beta_rhat']):.6f}")
    print(f"ls R-hat={c['ls_rhat']:.6f}, bulk ESS={c['ls_bulk_ess']:.1f}, tail ESS={c['ls_tail_ess']:.1f}")
    print(f"beta R-hat={c['beta_rhat']:.6f}, bulk ESS={c['beta_bulk_ess']:.1f}, tail ESS={c['beta_tail_ess']:.1f}")
    print(f"divergences={c['divergences']}, depth saturation={c['max_tree_depth_saturation_fraction']:.6f}")
    print(f"ls mean={ls['mean']:.6f}, 95% CI=({ls['q025']:.6f}, {ls['q975']:.6f}), true20 covered={ls['true_covered_95']}")
    print(f"beta mean={be['mean']:.6f}, 95% CI=({be['q025']:.6f}, {be['q975']:.6f}), true1 covered={be['true_covered_95']}")
    print(f"latent RMSE={tr['latent_mu_rmse_to_truth']:.6f}, corr={tr['latent_mu_corr_to_truth']:.6f}, 80% cov={tr['latent_mu_80_coverage']:.4f}, 95% cov={tr['latent_mu_95_coverage']:.4f}")
    print(f"rate RMSE={tr['rate_rmse_to_truth']:.6f}, corr={tr['rate_corr_to_truth']:.6f}, 80% cov={tr['rate_80_coverage']:.4f}, 95% cov={tr['rate_95_coverage']:.4f}")

print('\n[DENSE vs SCAN]')
print(f"W1 lengthscale = {comparison['wasserstein_w1_lengthscale']:.8f}")
print(f"W1 beta        = {comparison['wasserstein_w1_beta']:.8f}")
print(f"latent posterior-mean corr = {comparison['latent_posterior_mean_corr_dense_vs_scan']:.8f}")
print(f"latent posterior-mean RMSE = {comparison['latent_posterior_mean_rmse_dense_vs_scan']:.8f}")
print(f"rate posterior-mean corr   = {comparison['rate_posterior_mean_corr_dense_vs_scan']:.8f}")
print(f"rate posterior-mean RMSE   = {comparison['rate_posterior_mean_rmse_dense_vs_scan']:.8f}")
print(f"observed runtime ratio Scan/Dense = {comparison['observed_end_to_end_runtime_ratio_scan_over_dense']:.4f}x")
print('runtime hardware fully controlled =', comparison['runtime_hardware_fully_controlled'])
print('GPU labels =', comparison['runtime_gpu_labels'])

print('\nSaved report:', final_path)
print('Saved CSVs/figures under:', REPORT_DIR)
print('\nIMPORTANT: this cell is read-only with respect to NUTS chains; it only reads and summarizes saved results.')
