"""Benchmark dense GP-biased attention against biased scan attention.

This script is intentionally attention-level only. It compares the current
dense additive-bias attention target

    softmax(Q K^T / sqrt(d) + alpha K_theta) V

against `BiasedScanAttention`, which computes the same target blockwise from
query/key metadata without materializing the full attention matrix.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax import random

from dl4bi.core.attention import Attention, BiasedScanAttention
from dl4bi.core.bias import Bias


ArrayTree = Any


@dataclass
class TimedResult:
    value: ArrayTree
    compile_seconds: float
    seconds_per_run: float
    memory_stats: dict[str, int | None]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare dense GP-biased attention and BiasedScanAttention."
    )
    parser.add_argument(
        "--locations",
        type=int,
        nargs="+",
        default=[512, 1024, 2048],
        help="Sequence/location sizes to benchmark.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--coord-dim", type=int, default=2)
    parser.add_argument("--lengthscale", type=float, default=20.0)
    parser.add_argument("--variance", type=float, default=1.0)
    parser.add_argument(
        "--alpha",
        type=float,
        default=-1.0,
        help="Fixed per-head scalar multiplying the GP kernel bias.",
    )
    parser.add_argument("--qs-chunk-size", type=int, default=256)
    parser.add_argument("--ks-chunk-size", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument(
        "--matmul-precision",
        choices=["default", "high", "highest"],
        default="highest",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional path for JSON results.",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=None,
        help="Optional path for CSV results.",
    )
    return parser.parse_args()


def matern12_kernel(
    qs_s: jax.Array,
    ks_s: jax.Array,
    lengthscale: jax.Array,
    variance: jax.Array,
) -> jax.Array:
    """Return a batched Matern-1/2 kernel matrix `[B, Q, K]`."""
    diff = qs_s[:, :, None, :] - ks_s[:, None, :, :]
    sqdist = jnp.sum(diff * diff, axis=-1)
    dist = jnp.sqrt(jnp.maximum(sqdist, 0.0))
    return variance * jnp.exp(-dist / lengthscale)


def fixed_matern12_bias(
    qs_s: jax.Array,
    ks_s: jax.Array,
    alpha: jax.Array,
    lengthscale: jax.Array,
    variance: jax.Array,
) -> jax.Array:
    """Return additive GP-kernel attention bias `[B, H, Q, K]`."""
    kernel = matern12_kernel(qs_s, ks_s, lengthscale, variance)
    return kernel[:, None, :, :] * alpha[None, :, None, None]


def init_fixed_matern12_bias_params(
    mod: nn.Module,
    name: str,
    num_heads: int,
    alpha: float,
    lengthscale: float,
    variance: float,
) -> dict[str, jax.Array]:
    """Return fixed bias parameters matching DeepRV's scalar kernel bias."""
    del mod, name
    return {
        "alpha": jnp.full((num_heads,), alpha, dtype=jnp.float32),
        "lengthscale": jnp.asarray(lengthscale, dtype=jnp.float32),
        "variance": jnp.asarray(variance, dtype=jnp.float32),
    }


def build_fixed_matern12_bias(
    num_heads: int,
    alpha: float,
    lengthscale: float,
    variance: float,
) -> Bias:
    """Build a scan-compatible fixed Matern-1/2 kernel bias module."""
    return Bias(
        init_params=init_fixed_matern12_bias_params,
        init_kwargs={
            "num_heads": num_heads,
            "alpha": alpha,
            "lengthscale": lengthscale,
            "variance": variance,
        },
        # Not used by this benchmark, but kept consistent with Bias API.
        bias_func=lambda d, mask, **kwargs: d,
        scanned_bias_func=fixed_matern12_bias,
    )


def block_until_ready(tree: ArrayTree) -> ArrayTree:
    """Synchronize a JAX pytree and return it."""
    return jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
        tree,
    )


def clear_memory_stats(device: jax.Device) -> bool:
    """Reset JAX device memory peak stats when the backend supports it."""
    clear_fn = getattr(device, "clear_memory_stats", None)
    if clear_fn is None:
        return False
    clear_fn()
    return True


def read_memory_stats(device: jax.Device) -> dict[str, int | None]:
    """Read a small stable subset of JAX device memory stats."""
    stats = device.memory_stats() or {}
    keys = [
        "bytes_in_use",
        "peak_bytes_in_use",
        "bytes_limit",
        "largest_free_block_bytes",
    ]
    return {key: stats.get(key) for key in keys}


def compile_and_time(
    fn: Callable[[jax.Array, jax.Array, jax.Array], ArrayTree],
    qs: jax.Array,
    ks: jax.Array,
    vs: jax.Array,
    repeats: int,
    device: jax.Device,
) -> TimedResult:
    """JIT compile `fn`, then time warmed repeated execution."""
    jitted = jax.jit(fn)
    start = perf_counter()
    value = block_until_ready(jitted(qs, ks, vs))
    compile_seconds = perf_counter() - start

    clear_memory_stats(device)
    start = perf_counter()
    for _ in range(repeats):
        value = jitted(qs, ks, vs)
    value = block_until_ready(value)
    seconds_per_run = (perf_counter() - start) / repeats
    memory_stats = read_memory_stats(device)
    return TimedResult(value, compile_seconds, seconds_per_run, memory_stats)


def mse_and_max_abs(a: jax.Array, b: jax.Array) -> tuple[float, float]:
    """Return mean squared error and max absolute error."""
    diff = a - b
    return float(jnp.mean(diff * diff)), float(jnp.max(jnp.abs(diff)))


def grad_metrics(
    dense_grads: tuple[jax.Array, jax.Array, jax.Array],
    scan_grads: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[float, float]:
    """Return aggregate MSE and max absolute error across Q/K/V gradients."""
    grad_mses = []
    grad_maxes = []
    for dense_grad, scan_grad in zip(dense_grads, scan_grads):
        mse, max_abs = mse_and_max_abs(dense_grad, scan_grad)
        grad_mses.append(mse)
        grad_maxes.append(max_abs)
    return max(grad_mses), max(grad_maxes)


def run_case(args: argparse.Namespace, locations: int) -> dict[str, Any]:
    key = random.key(args.seed + locations)
    rng_qkv, rng_coords, rng_mask, rng_loss, rng_init = random.split(key, 5)

    shape = (args.batch_size, args.num_heads, locations, args.head_dim)
    qs, ks, vs = random.normal(rng_qkv, (3, *shape), dtype=jnp.float32)
    coords = random.uniform(
        rng_coords,
        (args.batch_size, locations, args.coord_dim),
        minval=0.0,
        maxval=50.0,
        dtype=jnp.float32,
    )
    # Keep a real mask in the benchmark path. The default makes all locations
    # valid, matching the first equivalence target while exercising mask wiring.
    valid_lens = jnp.full((args.batch_size,), locations, dtype=jnp.int32)
    del rng_mask
    mask = jnp.arange(locations)[None, :] < valid_lens[:, None]
    cotangent = random.normal(rng_loss, shape, dtype=jnp.float32)

    alpha = jnp.full((args.num_heads,), args.alpha, dtype=jnp.float32)
    dense_bias = fixed_matern12_bias(
        coords,
        coords,
        alpha,
        jnp.asarray(args.lengthscale, dtype=jnp.float32),
        jnp.asarray(args.variance, dtype=jnp.float32),
    )

    dense_attn = Attention()
    dense_vars = dense_attn.init(rng_init, qs, ks, vs, mask, bias=dense_bias)

    scan_attn = BiasedScanAttention(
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
    scan_vars = scan_attn.init(rng_init, qs, ks, vs, mask, qs_s=coords, ks_s=coords)

    def dense_forward(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
        return dense_attn.apply(dense_vars, q, k, v, mask, bias=dense_bias)[0]

    def scan_forward(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
        return scan_attn.apply(scan_vars, q, k, v, mask, qs_s=coords, ks_s=coords)[0]

    def dense_loss(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
        return jnp.mean(dense_forward(q, k, v) * cotangent)

    def scan_loss(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
        return jnp.mean(scan_forward(q, k, v) * cotangent)

    dense_backward = jax.grad(dense_loss, argnums=(0, 1, 2))
    scan_backward = jax.grad(scan_loss, argnums=(0, 1, 2))

    device = jax.devices()[0]
    dense_fwd = compile_and_time(
        dense_forward, qs, ks, vs, args.repeats, device
    )
    scan_fwd = compile_and_time(scan_forward, qs, ks, vs, args.repeats, device)
    dense_bwd = compile_and_time(
        dense_backward, qs, ks, vs, args.repeats, device
    )
    scan_bwd = compile_and_time(scan_backward, qs, ks, vs, args.repeats, device)

    output_mse, output_max_abs = mse_and_max_abs(dense_fwd.value, scan_fwd.value)
    grad_mse, grad_max_abs = grad_metrics(dense_bwd.value, scan_bwd.value)

    result = {
        "locations": locations,
        "batch_size": args.batch_size,
        "num_heads": args.num_heads,
        "head_dim": args.head_dim,
        "coord_dim": args.coord_dim,
        "alpha": args.alpha,
        "lengthscale": args.lengthscale,
        "variance": args.variance,
        "qs_chunk_size": args.qs_chunk_size,
        "ks_chunk_size": args.ks_chunk_size,
        "repeats": args.repeats,
        "memory_stats_reset_supported": hasattr(device, "clear_memory_stats"),
        "output_mse": output_mse,
        "output_max_abs": output_max_abs,
        "grad_mse": grad_mse,
        "grad_max_abs": grad_max_abs,
        "dense_forward_compile_seconds": dense_fwd.compile_seconds,
        "scan_forward_compile_seconds": scan_fwd.compile_seconds,
        "dense_backward_compile_seconds": dense_bwd.compile_seconds,
        "scan_backward_compile_seconds": scan_bwd.compile_seconds,
        "dense_forward_seconds": dense_fwd.seconds_per_run,
        "scan_forward_seconds": scan_fwd.seconds_per_run,
        "dense_backward_seconds": dense_bwd.seconds_per_run,
        "scan_backward_seconds": scan_bwd.seconds_per_run,
        "dense_forward_peak_bytes": dense_fwd.memory_stats.get("peak_bytes_in_use"),
        "scan_forward_peak_bytes": scan_fwd.memory_stats.get("peak_bytes_in_use"),
        "dense_backward_peak_bytes": dense_bwd.memory_stats.get("peak_bytes_in_use"),
        "scan_backward_peak_bytes": scan_bwd.memory_stats.get("peak_bytes_in_use"),
    }
    return result


def print_results(results: list[dict[str, Any]]) -> None:
    headers = [
        "locations",
        "memory_stats_reset_supported",
        "output_mse",
        "output_max_abs",
        "grad_mse",
        "grad_max_abs",
        "dense_forward_seconds",
        "scan_forward_seconds",
        "dense_backward_seconds",
        "scan_backward_seconds",
        "dense_forward_peak_bytes",
        "scan_forward_peak_bytes",
        "dense_backward_peak_bytes",
        "scan_backward_peak_bytes",
    ]
    print("\t".join(headers))
    for row in results:
        print("\t".join(str(row.get(header)) for header in headers))


def write_outputs(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.csv_output is not None:
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)


def main() -> None:
    args = parse_args()
    jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    print(f"jax_version={jax.__version__}")
    print(f"default_backend={jax.default_backend()}")
    print(f"devices={jax.devices()}")
    print(f"matmul_precision={args.matmul_precision}")
    print(f"memory_stats_reset_supported={hasattr(jax.devices()[0], 'clear_memory_stats')}")

    results = [run_case(args, locations) for locations in args.locations]
    print_results(results)
    write_outputs(args, results)


if __name__ == "__main__":
    main()
