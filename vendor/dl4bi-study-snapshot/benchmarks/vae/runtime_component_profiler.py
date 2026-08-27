"""Fine-grained GPU microbenchmarks for DeepRV GP-biased scan attention.

This script profiles the final London-shaped attention configuration without
running model training or HMC. It loads the actual custom-backward attention
implementation from ``dl4bi/vae/custom_backward_attention.py`` and times:

* nested scan control and dynamic slicing;
* Matérn-1/2 kernel-block construction;
* blockwise QK matrix products;
* the combined GP-biased score block;
* the online-softmax update;
* the complete forward scan;
* the two recomputation passes used by the custom backward rule; and
* the complete custom backward pass.

The isolated component times are deliberately reported as non-additive
microbenchmarks. XLA may fuse operations differently in the complete scan, so
the component bars must not be interpreted as percentages of total runtime.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pandas as pd
from jax import lax, random


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--locations", type=int, default=4994)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--lengthscale", type=float, default=20.0)
    parser.add_argument("--variance", type=float, default=1.0)
    parser.add_argument("--kernel-jitter", type=float, default=5.0e-4)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--write-jax-trace", action="store_true")
    parser.add_argument("--allow-cpu-smoke", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def load_attention_module(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing attention module: {path}")
    spec = importlib.util.spec_from_file_location("deeprv_custom_backward_attention", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def synchronise(tree: Any) -> Any:
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return tree


def benchmark(
    name: str,
    fn: Callable[..., Any],
    fn_args: tuple[Any, ...],
    warmups: int,
    repeats: int,
    category: str,
) -> tuple[dict[str, Any], Any]:
    compiled = jax.jit(fn)
    start = time.perf_counter()
    result = synchronise(compiled(*fn_args))
    compile_plus_first = time.perf_counter() - start

    for _ in range(warmups):
        result = synchronise(compiled(*fn_args))

    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = synchronise(compiled(*fn_args))
        samples.append(time.perf_counter() - start)

    row = {
        "name": name,
        "category": category,
        "compile_plus_first_seconds": compile_plus_first,
        "median_seconds": statistics.median(samples),
        "mean_seconds": statistics.mean(samples),
        "min_seconds": min(samples),
        "max_seconds": max(samples),
        "warmups": warmups,
        "repeats": repeats,
    }
    print(json.dumps(row, indent=2), flush=True)
    return row, result


def make_inputs(args: argparse.Namespace) -> dict[str, jax.Array]:
    n_pad = math.ceil(args.locations / args.chunk_size) * args.chunk_size
    key = random.key(args.seed)
    key_q, key_k, key_v, key_s, key_g = random.split(key, 5)

    shape = (args.batch_size, args.heads, n_pad, args.head_dim)
    qs = random.normal(key_q, shape, dtype=jnp.float32) * 0.2
    ks = random.normal(key_k, shape, dtype=jnp.float32) * 0.2
    vs = random.normal(key_v, shape, dtype=jnp.float32)
    grad_out = random.normal(key_g, shape, dtype=jnp.float32)

    coords = random.uniform(
        key_s,
        (args.batch_size, args.locations, 2),
        dtype=jnp.float32,
        minval=0.0,
        maxval=50.0,
    )
    if n_pad > args.locations:
        coords = jnp.pad(
            coords,
            ((0, 0), (0, n_pad - args.locations), (0, 0)),
            mode="edge",
        )
    ids = jnp.arange(n_pad, dtype=jnp.float32)[None, :, None]
    ids = jnp.repeat(ids, args.batch_size, axis=0)
    lengthscale = jnp.full(
        (args.batch_size, n_pad, 1), args.lengthscale, dtype=jnp.float32
    )
    meta = jnp.concatenate([coords, ids, lengthscale], axis=-1)
    mask = (jnp.arange(n_pad)[None, :] < args.locations).astype(jnp.float32)
    mask = jnp.repeat(mask, args.batch_size, axis=0)
    alpha = jnp.full((args.heads,), -1.0, dtype=jnp.float32)
    return {
        "qs": qs,
        "ks": ks,
        "vs": vs,
        "meta": meta,
        "mask": mask,
        "alpha": alpha,
        "grad_out": grad_out,
        "n_pad": n_pad,
    }


def build_profile_functions(module: Any, args: argparse.Namespace, n_pad: int):
    b = args.batch_size
    h = args.heads
    d = args.head_dim
    chunk = args.chunk_size
    q_blocks = n_pad // chunk
    k_blocks = n_pad // chunk
    meta_dim = 4
    score_block = module._score_block
    kernel_block = module._matern12_kernel_from_meta

    def loop_and_slicing(qs, ks):
        def q_loop(qi, total):
            q_start = qi * chunk
            q_block = lax.dynamic_slice(qs, (0, 0, q_start, 0), (b, h, chunk, d))

            def k_loop(ki, inner):
                k_start = ki * chunk
                k_block = lax.dynamic_slice(
                    ks, (0, 0, k_start, 0), (b, h, chunk, d)
                )
                # Tiny data dependency prevents XLA from deleting the loops.
                return inner + q_block[0, 0, 0, 0] + 1.0e-6 * k_block[0, 0, 0, 0]

            return lax.fori_loop(0, k_blocks, k_loop, total)

        return lax.fori_loop(0, q_blocks, q_loop, jnp.array(0.0, jnp.float32))

    def kernel_only(meta):
        def q_loop(qi, total):
            q_start = qi * chunk
            q_meta = lax.dynamic_slice(meta, (0, q_start, 0), (b, chunk, meta_dim))

            def k_loop(ki, inner):
                k_start = ki * chunk
                k_meta = lax.dynamic_slice(
                    meta, (0, k_start, 0), (b, chunk, meta_dim)
                )
                block = kernel_block(
                    q_meta,
                    k_meta,
                    coord_dim=2,
                    variance=args.variance,
                    kernel_jitter=args.kernel_jitter,
                )
                return inner + jnp.sum(block)

            return lax.fori_loop(0, k_blocks, k_loop, total)

        return lax.fori_loop(0, q_blocks, q_loop, jnp.array(0.0, jnp.float32))

    def qk_only(qs, ks):
        scale = 1.0 / jnp.sqrt(d)

        def q_loop(qi, total):
            q_start = qi * chunk
            q_block = lax.dynamic_slice(qs, (0, 0, q_start, 0), (b, h, chunk, d))

            def k_loop(ki, inner):
                k_start = ki * chunk
                k_block = lax.dynamic_slice(
                    ks, (0, 0, k_start, 0), (b, h, chunk, d)
                )
                qk = jnp.einsum("bhqd,bhkd->bhqk", q_block, k_block) * scale
                return inner + jnp.sum(qk)

            return lax.fori_loop(0, k_blocks, k_loop, total)

        return lax.fori_loop(0, q_blocks, q_loop, jnp.array(0.0, jnp.float32))

    def combined_score(qs, ks, meta, alpha):
        def q_loop(qi, total):
            q_start = qi * chunk
            q_block = lax.dynamic_slice(qs, (0, 0, q_start, 0), (b, h, chunk, d))
            q_meta = lax.dynamic_slice(meta, (0, q_start, 0), (b, chunk, meta_dim))

            def k_loop(ki, inner):
                k_start = ki * chunk
                k_block = lax.dynamic_slice(
                    ks, (0, 0, k_start, 0), (b, h, chunk, d)
                )
                k_meta = lax.dynamic_slice(
                    meta, (0, k_start, 0), (b, chunk, meta_dim)
                )
                scores, _ = score_block(
                    q_block,
                    k_block,
                    q_meta,
                    k_meta,
                    alpha,
                    2,
                    args.variance,
                    args.kernel_jitter,
                )
                return inner + jnp.sum(scores)

            return lax.fori_loop(0, k_blocks, k_loop, total)

        return lax.fori_loop(0, q_blocks, q_loop, jnp.array(0.0, jnp.float32))

    def online_softmax_only(score_seed, value_seed):
        def q_loop(qi, total):
            del qi
            row_max0 = jnp.full((b, h, chunk, 1), -jnp.inf, jnp.float32)
            row_sum0 = jnp.zeros((b, h, chunk, 1), jnp.float32)
            acc0 = jnp.zeros((b, h, chunk, d), jnp.float32)

            def k_loop(ki, carry):
                row_max, row_sum, acc = carry
                scores = score_seed + jnp.asarray(ki, jnp.float32) * 1.0e-7
                block_max = jnp.max(scores, axis=-1, keepdims=True)
                new_max = jnp.maximum(row_max, block_max)
                old_scale = jnp.exp(row_max - new_max)
                exp_scores = jnp.exp(scores - new_max)
                new_sum = old_scale * row_sum + jnp.sum(
                    exp_scores, axis=-1, keepdims=True
                )
                new_acc = old_scale * acc + jnp.einsum(
                    "bhqk,bhkd->bhqd", exp_scores, value_seed
                )
                return new_max, new_sum, new_acc

            _, row_sum, acc = lax.fori_loop(
                0, k_blocks, k_loop, (row_max0, row_sum0, acc0)
            )
            return total + jnp.sum(acc / row_sum)

        return lax.fori_loop(0, q_blocks, q_loop, jnp.array(0.0, jnp.float32))

    def full_forward(qs, ks, vs, meta, mask, alpha):
        with jax.named_scope("full_forward_scan"):
            return module._forward_scan(
                qs,
                ks,
                vs,
                meta,
                meta,
                mask,
                alpha,
                chunk,
                chunk,
                2,
                args.variance,
                args.kernel_jitter,
            )

    def backward_stats(qs, ks, meta, mask, alpha):
        row_max_all = jnp.full((b, h, n_pad, 1), -jnp.inf, jnp.float32)
        row_sum_all = jnp.zeros((b, h, n_pad, 1), jnp.float32)

        def q_loop(qi, carry):
            max_all, sum_all = carry
            q_start = qi * chunk
            q_block = lax.dynamic_slice(qs, (0, 0, q_start, 0), (b, h, chunk, d))
            q_meta = lax.dynamic_slice(meta, (0, q_start, 0), (b, chunk, meta_dim))
            max0 = jnp.full((b, h, chunk, 1), -jnp.inf, jnp.float32)
            sum0 = jnp.zeros((b, h, chunk, 1), jnp.float32)

            def k_loop(ki, stats):
                row_max, row_sum = stats
                k_start = ki * chunk
                k_block = lax.dynamic_slice(
                    ks, (0, 0, k_start, 0), (b, h, chunk, d)
                )
                k_meta = lax.dynamic_slice(
                    meta, (0, k_start, 0), (b, chunk, meta_dim)
                )
                mask_block = lax.dynamic_slice(mask, (0, k_start), (b, chunk))
                scores, _ = score_block(
                    q_block,
                    k_block,
                    q_meta,
                    k_meta,
                    alpha,
                    2,
                    args.variance,
                    args.kernel_jitter,
                )
                scores = jnp.where(
                    mask_block[:, None, None, :] > 0, scores, -jnp.inf
                )
                block_max = jnp.max(scores, axis=-1, keepdims=True)
                new_max = jnp.maximum(row_max, block_max)
                old_scale = jnp.exp(row_max - new_max)
                exp_scores = jnp.exp(scores - new_max)
                new_sum = old_scale * row_sum + jnp.sum(
                    exp_scores, axis=-1, keepdims=True
                )
                return new_max, new_sum

            row_max, row_sum = lax.fori_loop(0, k_blocks, k_loop, (max0, sum0))
            max_all = lax.dynamic_update_slice(max_all, row_max, (0, 0, q_start, 0))
            sum_all = lax.dynamic_update_slice(sum_all, row_sum, (0, 0, q_start, 0))
            return max_all, sum_all

        with jax.named_scope("backward_stats_recompute"):
            return lax.fori_loop(
                0, q_blocks, q_loop, (row_max_all, row_sum_all)
            )

    def backward_grad(
        qs, ks, vs, meta, mask, alpha, out, grad_out, row_max_all, row_sum_all
    ):
        scale = 1.0 / jnp.sqrt(d)
        dqs0 = jnp.zeros_like(qs)
        dks0 = jnp.zeros_like(ks)
        dvs0 = jnp.zeros_like(vs)
        dalpha0 = jnp.zeros_like(alpha)

        def q_loop(qi, carry):
            dqs, dks, dvs, dalpha = carry
            q_start = qi * chunk
            q_block = lax.dynamic_slice(qs, (0, 0, q_start, 0), (b, h, chunk, d))
            q_meta = lax.dynamic_slice(meta, (0, q_start, 0), (b, chunk, meta_dim))
            out_block = lax.dynamic_slice(out, (0, 0, q_start, 0), (b, h, chunk, d))
            grad_block = lax.dynamic_slice(
                grad_out, (0, 0, q_start, 0), (b, h, chunk, d)
            )
            row_max = lax.dynamic_slice(
                row_max_all, (0, 0, q_start, 0), (b, h, chunk, 1)
            )
            row_sum = lax.dynamic_slice(
                row_sum_all, (0, 0, q_start, 0), (b, h, chunk, 1)
            )
            delta = jnp.sum(grad_block * out_block, axis=-1, keepdims=True)
            dqs_block0 = jnp.zeros_like(q_block)

            def k_loop(ki, inner):
                dqs_block, dks_inner, dvs_inner, dalpha_inner = inner
                k_start = ki * chunk
                k_block = lax.dynamic_slice(
                    ks, (0, 0, k_start, 0), (b, h, chunk, d)
                )
                v_block = lax.dynamic_slice(
                    vs, (0, 0, k_start, 0), (b, h, chunk, d)
                )
                k_meta = lax.dynamic_slice(
                    meta, (0, k_start, 0), (b, chunk, meta_dim)
                )
                mask_block = lax.dynamic_slice(mask, (0, k_start), (b, chunk))
                scores, kernel = score_block(
                    q_block,
                    k_block,
                    q_meta,
                    k_meta,
                    alpha,
                    2,
                    args.variance,
                    args.kernel_jitter,
                )
                scores = jnp.where(
                    mask_block[:, None, None, :] > 0, scores, -jnp.inf
                )
                probs = jnp.exp(scores - row_max) / row_sum
                dprobs = jnp.einsum("bhqd,bhkd->bhqk", grad_block, v_block)
                dscores = probs * (dprobs - delta)
                dqs_add = jnp.einsum("bhqk,bhkd->bhqd", dscores, k_block) * scale
                dks_add = jnp.einsum("bhqk,bhqd->bhkd", dscores, q_block) * scale
                dvs_add = jnp.einsum("bhqk,bhqd->bhkd", probs, grad_block)
                dalpha_add = jnp.sum(
                    dscores * kernel[:, None, :, :], axis=(0, 2, 3)
                )
                old_dks = lax.dynamic_slice(
                    dks_inner, (0, 0, k_start, 0), (b, h, chunk, d)
                )
                old_dvs = lax.dynamic_slice(
                    dvs_inner, (0, 0, k_start, 0), (b, h, chunk, d)
                )
                dks_inner = lax.dynamic_update_slice(
                    dks_inner, old_dks + dks_add, (0, 0, k_start, 0)
                )
                dvs_inner = lax.dynamic_update_slice(
                    dvs_inner, old_dvs + dvs_add, (0, 0, k_start, 0)
                )
                return (
                    dqs_block + dqs_add,
                    dks_inner,
                    dvs_inner,
                    dalpha_inner + dalpha_add,
                )

            dqs_block, dks, dvs, dalpha = lax.fori_loop(
                0, k_blocks, k_loop, (dqs_block0, dks, dvs, dalpha)
            )
            dqs = lax.dynamic_update_slice(dqs, dqs_block, (0, 0, q_start, 0))
            return dqs, dks, dvs, dalpha

        with jax.named_scope("backward_gradient_accumulation"):
            return lax.fori_loop(
                0, q_blocks, q_loop, (dqs0, dks0, dvs0, dalpha0)
            )

    def custom_backward(qs, ks, vs, meta, mask, alpha, out, grad_out):
        with jax.named_scope("custom_backward_total"):
            return module._backward_scan(
                qs,
                ks,
                vs,
                meta,
                meta,
                mask,
                alpha,
                out,
                grad_out,
                chunk,
                chunk,
                2,
                args.variance,
                args.kernel_jitter,
            )

    return {
        "loop_and_slicing": loop_and_slicing,
        "kernel_blocks_only": kernel_only,
        "qk_matmul_only": qk_only,
        "combined_score_blocks": combined_score,
        "online_softmax_only": online_softmax_only,
        "full_forward_scan": full_forward,
        "backward_stats_recompute": backward_stats,
        "backward_gradient_accumulation": backward_grad,
        "custom_backward_total": custom_backward,
    }


def save_plots(frame: pd.DataFrame, output_dir: Path) -> None:
    component_order = [
        "loop_and_slicing",
        "kernel_blocks_only",
        "qk_matmul_only",
        "combined_score_blocks",
        "online_softmax_only",
    ]
    backward_order = [
        "full_forward_scan",
        "backward_stats_recompute",
        "backward_gradient_accumulation",
        "custom_backward_total",
    ]
    labels = {
        "loop_and_slicing": "loop + slicing",
        "kernel_blocks_only": "kernel blocks",
        "qk_matmul_only": "QK matmul",
        "combined_score_blocks": "combined score",
        "online_softmax_only": "online softmax",
        "full_forward_scan": "full forward",
        "backward_stats_recompute": "backward stats pass",
        "backward_gradient_accumulation": "backward gradient pass",
        "custom_backward_total": "custom backward total",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    for axis, names, title in [
        (axes[0], component_order, "Isolated forward components"),
        (axes[1], backward_order, "Forward and custom-backward passes"),
    ]:
        part = frame.set_index("name").loc[names].copy()
        values = part["median_seconds"] * 1000.0
        bars = axis.barh([labels[name] for name in names], values, color="#4C78A8")
        axis.bar_label(bars, fmt="%.3f ms", padding=3, fontsize=9)
        axis.set_xlabel("median warmed GPU time (ms)")
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.25)
        axis.margins(x=0.24)
        axis.invert_yaxis()
    fig.suptitle(
        "DeepRV GP-biased scan component profile (isolated kernels)", y=0.98
    )
    fig.text(
        0.5,
        0.925,
        "Component bars are not additive: XLA fusion differs in the complete scan.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    fig.savefig(output_dir / "runtime_component_profile.png", dpi=220)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.2, 5.6), constrained_layout=True)
    passes = frame.set_index("name").loc[backward_order]
    values = passes["median_seconds"] * 1000.0
    bars = axis.bar([labels[name] for name in backward_order], values, color=[
        "#4C78A8", "#F58518", "#E45756", "#72B7B2"
    ])
    axis.bar_label(bars, fmt="%.3f ms", padding=3)
    axis.set_ylabel("median warmed GPU time (ms)")
    axis.set_title("Why custom backward costs more than forward")
    axis.tick_params(axis="x", rotation=14)
    axis.grid(axis="y", alpha=0.25)
    fig.savefig(output_dir / "custom_backward_pass_profile.png", dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if jax.default_backend() not in {"gpu", "cuda"} and not args.allow_cpu_smoke:
        raise RuntimeError(
            f"This profiler requires a GPU backend, got {jax.default_backend()!r}."
        )
    if args.chunk_size <= 0:
        raise ValueError("chunk size must be positive")

    module = load_attention_module(args.module_path)
    inputs = make_inputs(args)
    n_pad = int(inputs["n_pad"])
    functions = build_profile_functions(module, args, n_pad)
    chunk = args.chunk_size

    q0 = inputs["qs"][:, :, :chunk, :]
    k0 = inputs["ks"][:, :, :chunk, :]
    v0 = inputs["vs"][:, :, :chunk, :]
    meta0 = inputs["meta"][:, :chunk, :]
    score_seed, _ = module._score_block(
        q0,
        k0,
        meta0,
        meta0,
        inputs["alpha"],
        2,
        args.variance,
        args.kernel_jitter,
    )

    print("jax:", jax.__version__)
    print("backend:", jax.default_backend())
    print("devices:", jax.devices())
    print(
        f"N={args.locations}, padded_N={n_pad}, H={args.heads}, D={args.head_dim}, "
        f"chunk={chunk}x{chunk}, block_pairs={(n_pad // chunk) ** 2}"
    )

    rows: list[dict[str, Any]] = []
    specs = [
        (
            "loop_and_slicing",
            (inputs["qs"], inputs["ks"]),
            "isolated_forward_component",
        ),
        ("kernel_blocks_only", (inputs["meta"],), "isolated_forward_component"),
        (
            "qk_matmul_only",
            (inputs["qs"], inputs["ks"]),
            "isolated_forward_component",
        ),
        (
            "combined_score_blocks",
            (inputs["qs"], inputs["ks"], inputs["meta"], inputs["alpha"]),
            "isolated_forward_component",
        ),
        (
            "online_softmax_only",
            (score_seed, v0),
            "isolated_forward_component",
        ),
        (
            "full_forward_scan",
            (
                inputs["qs"],
                inputs["ks"],
                inputs["vs"],
                inputs["meta"],
                inputs["mask"],
                inputs["alpha"],
            ),
            "end_to_end_pass",
        ),
    ]

    cached: dict[str, Any] = {}
    for name, fn_args, category in specs:
        print(f"\nProfiling {name}", flush=True)
        row, result = benchmark(
            name,
            functions[name],
            fn_args,
            args.warmups,
            args.repeats,
            category,
        )
        rows.append(row)
        cached[name] = result

    out = cached["full_forward_scan"]
    stats_args = (
        inputs["qs"],
        inputs["ks"],
        inputs["meta"],
        inputs["mask"],
        inputs["alpha"],
    )
    row, stats = benchmark(
        "backward_stats_recompute",
        functions["backward_stats_recompute"],
        stats_args,
        args.warmups,
        args.repeats,
        "custom_backward_pass",
    )
    rows.append(row)
    row, _ = benchmark(
        "backward_gradient_accumulation",
        functions["backward_gradient_accumulation"],
        (
            inputs["qs"],
            inputs["ks"],
            inputs["vs"],
            inputs["meta"],
            inputs["mask"],
            inputs["alpha"],
            out,
            inputs["grad_out"],
            stats[0],
            stats[1],
        ),
        args.warmups,
        args.repeats,
        "custom_backward_pass",
    )
    rows.append(row)
    row, _ = benchmark(
        "custom_backward_total",
        functions["custom_backward_total"],
        (
            inputs["qs"],
            inputs["ks"],
            inputs["vs"],
            inputs["meta"],
            inputs["mask"],
            inputs["alpha"],
            out,
            inputs["grad_out"],
        ),
        args.warmups,
        args.repeats,
        "end_to_end_pass",
    )
    rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "runtime_component_profile.csv", index=False)
    (args.output_dir / "runtime_component_profile.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    config = {
        "locations": args.locations,
        "padded_locations": n_pad,
        "batch_size": args.batch_size,
        "heads": args.heads,
        "head_dim": args.head_dim,
        "chunk_size": args.chunk_size,
        "query_blocks": n_pad // args.chunk_size,
        "key_blocks": n_pad // args.chunk_size,
        "block_pairs": (n_pad // args.chunk_size) ** 2,
        "lengthscale": args.lengthscale,
        "variance": args.variance,
        "kernel_jitter": args.kernel_jitter,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "seed": args.seed,
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "scope": (
            "Attention-level component microbenchmark at the final London shape; "
            "not whole-model training throughput, predictive fit, or HMC."
        ),
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    save_plots(frame, args.output_dir)

    if args.write_jax_trace:
        trace_dir = args.output_dir / "jax_trace"
        trace_dir.mkdir(exist_ok=True)
        try:
            forward_jit = jax.jit(functions["full_forward_scan"])
            backward_jit = jax.jit(functions["custom_backward_total"])
            forward_args = specs[-1][1]
            backward_args = (
                inputs["qs"],
                inputs["ks"],
                inputs["vs"],
                inputs["meta"],
                inputs["mask"],
                inputs["alpha"],
                out,
                inputs["grad_out"],
            )
            synchronise(forward_jit(*forward_args))
            synchronise(backward_jit(*backward_args))
            with jax.profiler.trace(str(trace_dir)):
                with jax.profiler.StepTraceAnnotation("forward_scan", step_num=0):
                    synchronise(forward_jit(*forward_args))
                with jax.profiler.StepTraceAnnotation("custom_backward", step_num=1):
                    synchronise(backward_jit(*backward_args))
        except Exception as exc:  # The numerical tables remain valid without a trace.
            (args.output_dir / "jax_trace_error.txt").write_text(
                repr(exc), encoding="utf-8"
            )

    indexed = frame.set_index("name")
    forward_ms = indexed.loc["full_forward_scan", "median_seconds"] * 1000.0
    backward_ms = indexed.loc["custom_backward_total", "median_seconds"] * 1000.0
    stats_ms = indexed.loc["backward_stats_recompute", "median_seconds"] * 1000.0
    grad_ms = (
        indexed.loc["backward_gradient_accumulation", "median_seconds"] * 1000.0
    )
    readme = f"""# DeepRV scan runtime component profile

Configuration: N={args.locations} (padded to {n_pad}), batch={args.batch_size},
H={args.heads}, D={args.head_dim}, chunk={chunk}x{chunk},
block pairs={(n_pad // chunk) ** 2}.

Median warmed times:

* full forward scan: {forward_ms:.4f} ms
* custom backward total: {backward_ms:.4f} ms
* isolated backward statistics pass: {stats_ms:.4f} ms
* isolated backward gradient pass: {grad_ms:.4f} ms
* backward/forward ratio: {backward_ms / forward_ms:.2f}x

The custom backward traverses the score and kernel blocks twice: once to
reconstruct row-wise softmax statistics and once to reconstruct probabilities
and accumulate dQ, dK, dV, and d-alpha. This explains why its work is greater
than one forward traversal.

Important boundary: isolated component timings are not additive percentages of
the complete scan because XLA can fuse and schedule operations differently.
This is an attention-level GPU microbenchmark, not whole-model training
throughput or predictive evidence.
"""
    (args.output_dir / "README.md").write_text(readme, encoding="utf-8")

    print("\nFinal profile:")
    print(frame[["name", "median_seconds", "compile_plus_first_seconds"]].to_string(index=False))
    print(f"\nOutputs: {args.output_dir}")


if __name__ == "__main__":
    main()
