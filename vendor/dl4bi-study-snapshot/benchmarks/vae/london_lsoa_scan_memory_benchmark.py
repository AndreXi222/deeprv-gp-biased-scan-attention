"""Isolated GPU memory benchmark on the real London spatial coordinates.

Each backend runs in a fresh subprocess. The worker executes model
initialisation and several forward/backward optimisation steps at the actual
MSOA or LSOA coordinates. This is a whole-model train-step memory benchmark;
it is separate from posterior predictive fit.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MIB = 1024**2
BACKENDS = ("dense_gp_biased", "scan_gp_biased")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps-dir", type=Path, default=Path("benchmarks/vae/maps"))
    parser.add_argument(
        "--data-type",
        default="London_LSOA_education_deprivation_parsed_thrs_0",
    )
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--num-blks", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--qs-chunk-size", type=int, default=256)
    parser.add_argument("--ks-chunk-size", type=int, default=256)
    parser.add_argument("--lengthscale", type=float, default=20.0)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--sample-interval", type=float, default=0.05)
    parser.add_argument("--timeout-seconds", type=float, default=1200.0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/london_scan_memory"))
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--backend", choices=BACKENDS, default=None)
    return parser.parse_args()


def gpu_memory_mib() -> int | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return int(proc.stdout.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def jax_memory_stats() -> dict[str, int | None]:
    import jax

    try:
        stats = jax.devices()[0].memory_stats()
    except Exception:  # noqa: BLE001 - backend-specific diagnostic.
        stats = None
    return {
        "jax_bytes_in_use": None if stats is None else stats.get("bytes_in_use"),
        "jax_peak_bytes_in_use": None if stats is None else stats.get("peak_bytes_in_use"),
        "jax_bytes_limit": None if stats is None else stats.get("bytes_limit"),
    }


def block_until_ready(tree: Any) -> Any:
    import jax

    return jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
        tree,
    )


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    if args.backend is None:
        raise ValueError("--worker requires --backend")

    import flax.linen as nn
    import geopandas as gpd
    import jax
    import jax.numpy as jnp
    import optax
    from jax import random

    from benchmarks.vae.london_lsoa import gen_spatial_structure
    from dl4bi.core.mlp import MLP
    from dl4bi.vae import KernelBiasScanTransformerDeepRV, KernelBiasTransformerDeepRV
    from dl4bi_sps.kernels import matern_1_2

    map_path = args.maps_dir / args.data_type
    map_data = gpd.read_file(map_path)
    s = gen_spatial_structure(map_data, s_max=100).astype(jnp.float32)
    n = int(s.shape[0])
    rng = random.key(args.seed)
    rng_z, rng_init = random.split(rng)
    z = random.normal(rng_z, (args.batch_size, n), dtype=jnp.float32)
    conditionals = jnp.asarray([args.lengthscale], dtype=jnp.float32)
    mask = jnp.ones((args.batch_size, n), dtype=bool)

    common = {
        "max_locations": n,
        "dim": args.dim,
        "num_blks": args.num_blks,
        "head": MLP([args.dim * 2, args.dim, 1], nn.gelu),
    }
    if args.backend == "dense_gp_biased":
        if args.num_heads != 4:
            raise ValueError("The dense model currently uses four attention heads.")
        model = KernelBiasTransformerDeepRV(**common)
        kernel = matern_1_2(s, s, 1.0, args.lengthscale)
        kernel = kernel + 5.0e-4 * jnp.eye(n, dtype=jnp.float32)
    else:
        model = KernelBiasScanTransformerDeepRV(
            **common,
            num_heads=args.num_heads,
            lengthscale_idx=0,
            qs_chunk_size=args.qs_chunk_size,
            ks_chunk_size=args.ks_chunk_size,
        )
        kernel = None

    variables = model.init(
        {"params": rng_init, "extra": rng_init},
        z,
        conditionals,
        s,
        K=kernel,
        mask=mask,
    )
    params = variables["params"]
    optimizer = optax.adam(args.learning_rate)
    opt_state = optimizer.init(params)

    def loss_fn(p):
        output = model.apply(
            {"params": p},
            z,
            conditionals,
            s,
            K=kernel,
            mask=mask,
        )
        return jnp.mean(jnp.square(output.f_hat))

    @jax.jit
    def train_step(p, state):
        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, state = optimizer.update(grads, state, p)
        return optax.apply_updates(p, updates), state, loss

    step_times = []
    losses = []
    for _ in range(args.steps):
        start = time.perf_counter()
        params, opt_state, loss = block_until_ready(train_step(params, opt_state))
        step_times.append(time.perf_counter() - start)
        losses.append(float(loss))

    q = min(args.qs_chunk_size, n)
    k = min(args.ks_chunk_size, n)
    result = {
        "backend": args.backend,
        "data_type": args.data_type,
        "locations": n,
        "batch_size": args.batch_size,
        "dim": args.dim,
        "num_blks": args.num_blks,
        "num_heads": args.num_heads,
        "steps": args.steps,
        "qs_chunk_size": args.qs_chunk_size if args.backend == "scan_gp_biased" else None,
        "ks_chunk_size": args.ks_chunk_size if args.backend == "scan_gp_biased" else None,
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "first_step_seconds": step_times[0],
        "warmed_seconds_per_step": float(sum(step_times[1:]) / max(1, len(step_times) - 1)),
        "full_kernel_mib": n * n * 4 / MIB,
        "dense_gp_bias_mib": args.batch_size * args.num_heads * n * n * 4 / MIB,
        "one_scan_gp_bias_block_mib": args.batch_size * args.num_heads * q * k * 4 / MIB,
        "jax_backend": jax.default_backend(),
        "device_kind": jax.devices()[0].device_kind,
        **jax_memory_stats(),
    }
    return result


def worker_command(args: argparse.Namespace, backend: str) -> list[str]:
    return [
        sys.executable,
        "-u",
        "-m",
        "benchmarks.vae.london_lsoa_scan_memory_benchmark",
        "--worker",
        "--backend",
        backend,
        "--maps-dir",
        str(args.maps_dir.resolve()),
        "--data-type",
        args.data_type,
        "--batch-size",
        str(args.batch_size),
        "--dim",
        str(args.dim),
        "--num-blks",
        str(args.num_blks),
        "--num-heads",
        str(args.num_heads),
        "--qs-chunk-size",
        str(args.qs_chunk_size),
        "--ks-chunk-size",
        str(args.ks_chunk_size),
        "--lengthscale",
        str(args.lengthscale),
        "--steps",
        str(args.steps),
        "--learning-rate",
        str(args.learning_rate),
        "--seed",
        str(args.seed),
    ]


def run_backend(args: argparse.Namespace, backend: str) -> dict[str, Any]:
    baseline = gpu_memory_mib()
    peak = baseline
    env = os.environ.copy()
    project_root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = str(project_root) + os.pathsep + env.get("PYTHONPATH", "")
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    start = time.perf_counter()
    proc = subprocess.Popen(
        worker_command(args, backend),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(project_root),
    )
    timed_out = False
    while proc.poll() is None:
        if time.perf_counter() - start > args.timeout_seconds:
            timed_out = True
            proc.kill()
            break
        sample = gpu_memory_mib()
        if sample is not None:
            peak = sample if peak is None else max(peak, sample)
        time.sleep(args.sample_interval)
    stdout, stderr = proc.communicate()
    result: dict[str, Any] = {
        "backend": backend,
        "success": proc.returncode == 0 and not timed_out,
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "process_seconds": time.perf_counter() - start,
        "nvidia_smi_baseline_mib": baseline,
        "nvidia_smi_peak_mib": peak,
        "nvidia_smi_delta_mib": None if baseline is None or peak is None else peak - baseline,
    }
    if result["success"]:
        try:
            result.update(json.loads(stdout.strip().splitlines()[-1]))
        except (IndexError, json.JSONDecodeError):
            result["success"] = False
            result["error"] = "Worker output did not end with JSON."
    else:
        result["error"] = "\n".join((stderr or stdout).splitlines()[-50:])
    return result


def write_outputs(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(results)
    frame.to_csv(args.output_dir / "london_dense_vs_scan_gpu_memory.csv", index=False)
    (args.output_dir / "london_dense_vs_scan_gpu_memory.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    successful = frame[frame.success].copy()
    if not successful.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
        axes[0].bar(successful.backend, successful.nvidia_smi_delta_mib)
        axes[0].set_title("Sampled additional GPU memory")
        axes[0].set_ylabel("MiB (peak - pre-run baseline)")
        axes[1].bar(successful.backend, successful.warmed_seconds_per_step)
        axes[1].set_title("Warmed forward/backward step")
        axes[1].set_ylabel("seconds")
        theoretical = [
            row.dense_gp_bias_mib
            if row.backend == "dense_gp_biased"
            else row.one_scan_gp_bias_block_mib
            for row in successful.itertuples()
        ]
        axes[2].bar(successful.backend, theoretical)
        axes[2].set_title("GP-bias working footprint")
        axes[2].set_ylabel("MiB float32")
        for ax in axes:
            ax.tick_params(axis="x", rotation=15)
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle(f"London real coordinates: {args.data_type}")
        fig.savefig(
            args.output_dir / "london_dense_vs_scan_gpu_memory.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.worker:
        print(json.dumps(run_worker(args)), flush=True)
        return
    map_path = args.maps_dir / args.data_type
    if not map_path.exists():
        raise FileNotFoundError(f"Missing London map data: {map_path}")
    results = []
    for backend in args.backends:
        print(f"Running isolated London memory benchmark: {backend}", flush=True)
        result = run_backend(args, backend)
        print(json.dumps(result, indent=2), flush=True)
        results.append(result)
    write_outputs(args, results)


if __name__ == "__main__":
    main()
