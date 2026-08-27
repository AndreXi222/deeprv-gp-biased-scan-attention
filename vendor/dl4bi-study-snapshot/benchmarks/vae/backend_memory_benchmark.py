"""Run isolated dense-vs-scan GP-biased attention memory benchmarks.

The normal mode of this script launches a fresh Python worker process for each
`(backend, locations)` pair and samples `nvidia-smi` while that worker runs.
That isolation is important because JAX compilation caches and allocator state
make same-process peak-memory comparisons misleading.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from jax import random

sys.path.append(str(Path(__file__).parent))

from attention_backend_benchmark import (  # noqa: E402
    block_until_ready,
    build_fixed_matern12_bias,
    fixed_matern12_bias,
    read_memory_stats,
)
from dl4bi.core.attention import Attention, BiasedScanAttention  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", default=["dense", "scan"])
    parser.add_argument("--locations", nargs="+", type=int, default=[512, 1024, 2048])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--coord-dim", type=int, default=2)
    parser.add_argument("--lengthscale", type=float, default=20.0)
    parser.add_argument("--variance", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=-1.0)
    parser.add_argument("--qs-chunk-size", type=int, default=256)
    parser.add_argument("--ks-chunk-size", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--sample-interval", type=float, default=0.05)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--nvidia-smi", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--backend", choices=["dense", "scan"], default=None)
    parser.add_argument("--location", type=int, default=None)
    return parser.parse_args()


def compile_and_time(fn, qs, ks, vs, repeats: int) -> tuple[Any, float, float]:
    """Compile a JIT function, then time warmed execution."""
    jitted = jax.jit(fn)
    start = time.perf_counter()
    value = block_until_ready(jitted(qs, ks, vs))
    compile_seconds = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(repeats):
        value = jitted(qs, ks, vs)
    value = block_until_ready(value)
    warmed_seconds = (time.perf_counter() - start) / repeats
    return value, compile_seconds, warmed_seconds


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    """Run one backend/location benchmark inside an isolated process."""
    if args.backend is None or args.location is None:
        raise ValueError("--worker requires --backend and --location")

    jax.config.update("jax_default_matmul_precision", "highest")
    locations = args.location
    backend = args.backend
    key = random.key(args.seed + locations)
    rng_qkv, rng_coords, rng_loss, rng_init = random.split(key, 4)

    shape = (args.batch_size, args.num_heads, locations, args.head_dim)
    qs, ks, vs = random.normal(rng_qkv, (3, *shape), dtype=jnp.float32)
    coords = random.uniform(
        rng_coords,
        (args.batch_size, locations, args.coord_dim),
        minval=0.0,
        maxval=50.0,
        dtype=jnp.float32,
    )
    mask = jnp.ones((args.batch_size, locations), dtype=bool)
    cotangent = random.normal(rng_loss, shape, dtype=jnp.float32)

    if backend == "dense":
        alpha = jnp.full((args.num_heads,), args.alpha, dtype=jnp.float32)
        dense_bias = fixed_matern12_bias(
            coords,
            coords,
            alpha,
            jnp.asarray(args.lengthscale, dtype=jnp.float32),
            jnp.asarray(args.variance, dtype=jnp.float32),
        )
        attn = Attention()
        variables = attn.init(rng_init, qs, ks, vs, mask, bias=dense_bias)

        def forward(q, k, v):
            return attn.apply(variables, q, k, v, mask, bias=dense_bias)[0]

    else:
        attn = BiasedScanAttention(
            bias={
                "s": build_fixed_matern12_bias(
                    args.num_heads,
                    args.alpha,
                    args.lengthscale,
                    args.variance,
                )
            },
            qs_chunk_size=args.qs_chunk_size,
            ks_chunk_size=args.ks_chunk_size,
        )
        variables = attn.init(rng_init, qs, ks, vs, mask, qs_s=coords, ks_s=coords)

        def forward(q, k, v):
            return attn.apply(variables, q, k, v, mask, qs_s=coords, ks_s=coords)[0]

    def loss(q, k, v):
        return jnp.mean(forward(q, k, v) * cotangent)

    backward = jax.grad(loss, argnums=(0, 1, 2))
    out, forward_compile, forward_seconds = compile_and_time(
        forward, qs, ks, vs, args.repeats
    )
    grads, backward_compile, backward_seconds = compile_and_time(
        backward, qs, ks, vs, args.repeats
    )
    device = jax.devices()[0]
    memory_stats = read_memory_stats(device)
    return {
        "backend": backend,
        "locations": locations,
        "batch_size": args.batch_size,
        "num_heads": args.num_heads,
        "head_dim": args.head_dim,
        "qs_chunk_size": args.qs_chunk_size if backend == "scan" else None,
        "ks_chunk_size": args.ks_chunk_size if backend == "scan" else None,
        "repeats": args.repeats,
        "jax_backend": jax.default_backend(),
        "device_kind": jax.devices()[0].device_kind,
        "output_shape": tuple(out.shape),
        "gradient_shapes": tuple(tuple(g.shape) for g in grads),
        "finite": bool(
            jnp.isfinite(out).all()
            & jax.tree_util.tree_all(
                jax.tree_util.tree_map(lambda g: jnp.isfinite(g).all(), grads)
            )
        ),
        "forward_compile_seconds": forward_compile,
        "backward_compile_seconds": backward_compile,
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "jax_bytes_in_use": memory_stats.get("bytes_in_use"),
        "jax_peak_bytes_in_use": memory_stats.get("peak_bytes_in_use"),
        "jax_bytes_limit": memory_stats.get("bytes_limit"),
    }


def find_nvidia_smi(path: Path | None) -> str | None:
    """Return a usable nvidia-smi command path, if available."""
    if path is not None and path.exists():
        return str(path)
    candidates = [
        "/usr/lib/wsl/lib/nvidia-smi",
        "nvidia-smi",
    ]
    for candidate in candidates:
        try:
            subprocess.run(
                [
                    candidate,
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return candidate
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def sample_gpu_memory_mib(nvidia_smi: str | None) -> int | None:
    """Return current GPU memory used in MiB from nvidia-smi."""
    if nvidia_smi is None:
        return None
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    first = proc.stdout.strip().splitlines()[0]
    return int(first.strip())


def worker_command(args: argparse.Namespace, backend: str, location: int) -> list[str]:
    """Build a worker subprocess command for one backend/location pair."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--backend",
        backend,
        "--location",
        str(location),
        "--batch-size",
        str(args.batch_size),
        "--num-heads",
        str(args.num_heads),
        "--head-dim",
        str(args.head_dim),
        "--coord-dim",
        str(args.coord_dim),
        "--lengthscale",
        str(args.lengthscale),
        "--variance",
        str(args.variance),
        "--alpha",
        str(args.alpha),
        "--qs-chunk-size",
        str(args.qs_chunk_size),
        "--ks-chunk-size",
        str(args.ks_chunk_size),
        "--repeats",
        str(args.repeats),
        "--seed",
        str(args.seed),
    ]
    return cmd


def run_isolated(args: argparse.Namespace, backend: str, location: int) -> dict[str, Any]:
    """Launch one worker process and sample peak nvidia-smi memory."""
    nvidia_smi = find_nvidia_smi(args.nvidia_smi)
    baseline_mib = sample_gpu_memory_mib(nvidia_smi)
    peak_mib = baseline_mib
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    start = time.perf_counter()
    proc = subprocess.Popen(
        worker_command(args, backend, location),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    timed_out = False
    while proc.poll() is None:
        now = time.perf_counter()
        if now - start > args.timeout_seconds:
            timed_out = True
            proc.kill()
            break
        sample = sample_gpu_memory_mib(nvidia_smi)
        if sample is not None:
            peak_mib = sample if peak_mib is None else max(peak_mib, sample)
        time.sleep(args.sample_interval)

    stdout, stderr = proc.communicate()
    elapsed = time.perf_counter() - start
    sample = sample_gpu_memory_mib(nvidia_smi)
    if sample is not None:
        peak_mib = sample if peak_mib is None else max(peak_mib, sample)

    result = {
        "backend": backend,
        "locations": location,
        "success": proc.returncode == 0 and not timed_out,
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "process_elapsed_seconds": elapsed,
        "nvidia_smi_baseline_mib": baseline_mib,
        "nvidia_smi_peak_mib": peak_mib,
        "nvidia_smi_delta_mib": None
        if baseline_mib is None or peak_mib is None
        else peak_mib - baseline_mib,
        "stdout": stdout,
        "stderr": stderr,
    }
    if result["success"]:
        try:
            worker_result = json.loads(stdout)
        except json.JSONDecodeError:
            result["success"] = False
            result["parse_error"] = "worker stdout was not valid JSON"
        else:
            result.update(worker_result)
    else:
        result["error_tail"] = "\n".join((stderr or stdout).splitlines()[-20:])
    return result


def printable_row(result: dict[str, Any]) -> dict[str, Any]:
    """Return a compact result row for CSV/table output."""
    keys = [
        "backend",
        "locations",
        "success",
        "returncode",
        "timed_out",
        "jax_backend",
        "device_kind",
        "finite",
        "forward_compile_seconds",
        "backward_compile_seconds",
        "forward_seconds",
        "backward_seconds",
        "process_elapsed_seconds",
        "nvidia_smi_baseline_mib",
        "nvidia_smi_peak_mib",
        "nvidia_smi_delta_mib",
        "jax_bytes_in_use",
        "jax_peak_bytes_in_use",
        "jax_bytes_limit",
        "error_tail",
    ]
    return {key: result.get(key) for key in keys}


def write_results(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    """Write compact CSV and full JSON results if requested."""
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        rows = [printable_row(result) for result in results]
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(results, indent=2), encoding="utf-8")


def run_parent(args: argparse.Namespace) -> None:
    """Run all requested backend/location pairs in isolated workers."""
    results = []
    for location in args.locations:
        for backend in args.backends:
            print(f"running backend={backend} locations={location}", flush=True)
            result = run_isolated(args, backend, location)
            results.append(result)
            row = printable_row(result)
            print("\t".join(str(row[key]) for key in row), flush=True)

    rows = [printable_row(result) for result in results]
    print("\nsummary")
    print("\t".join(rows[0]))
    for row in rows:
        print("\t".join(str(value) for value in row.values()))
    write_results(args, results)


def main() -> None:
    args = parse_args()
    if args.worker:
        print(json.dumps(run_worker(args)), flush=True)
    else:
        run_parent(args)


if __name__ == "__main__":
    main()
