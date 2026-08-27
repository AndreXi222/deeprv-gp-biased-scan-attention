"""Check the DeepRV custom-backward GP-biased attention module.

This is an attention-level benchmark. It compares the new
``Matern12CustomBackwardScanAttention`` module against a dense reference for

    softmax(QK^T / sqrt(d_h) + alpha K_theta(s, s)) V.

It measures output agreement and gradient agreement for Q/K/V/alpha.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import flax.core
import jax
import jax.numpy as jnp
from jax import random

from dl4bi.vae.custom_backward_attention import Matern12CustomBackwardScanAttention


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locations", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--coord-dim", type=int, default=2)
    parser.add_argument("--lengthscale", type=float, default=20.0)
    parser.add_argument("--variance", type=float, default=1.0)
    parser.add_argument("--kernel-jitter", type=float, default=0.0)
    parser.add_argument("--alpha-init", type=float, default=-1.0)
    parser.add_argument("--qs-chunk-size", type=int, default=256)
    parser.add_argument("--ks-chunk-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--json-output", type=Path, default=None)
    return parser.parse_args()


def matern12_kernel_from_meta(
    qs_meta: jax.Array,
    ks_meta: jax.Array,
    coord_dim: int,
    variance: float,
    kernel_jitter: float,
) -> jax.Array:
    qs_s, ks_s = qs_meta[..., :coord_dim], ks_meta[..., :coord_dim]
    qs_id, ks_id = qs_meta[..., coord_dim], ks_meta[..., coord_dim]
    lengthscale = qs_meta[..., coord_dim + 1]
    diff = qs_s[:, :, None, :] - ks_s[:, None, :, :]
    dist = jnp.sqrt(jnp.maximum(jnp.sum(diff * diff, axis=-1), 0.0))
    kernel = variance * jnp.exp(-dist / lengthscale[:, :, None])
    same_location = qs_id[:, :, None] == ks_id[:, None, :]
    return kernel + kernel_jitter * same_location


def dense_reference(
    qs: jax.Array,
    ks: jax.Array,
    vs: jax.Array,
    qs_meta: jax.Array,
    ks_meta: jax.Array,
    alpha: jax.Array,
    coord_dim: int,
    variance: float,
    kernel_jitter: float,
) -> jax.Array:
    d = qs.shape[-1]
    qk = jnp.einsum("bhqd,bhkd->bhqk", qs, ks) / jnp.sqrt(d)
    kernel = matern12_kernel_from_meta(
        qs_meta,
        ks_meta,
        coord_dim=coord_dim,
        variance=variance,
        kernel_jitter=kernel_jitter,
    )
    scores = qk + alpha[None, :, None, None] * kernel[:, None, :, :]
    probs = jax.nn.softmax(scores, axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", probs, vs)


def make_inputs(args: argparse.Namespace, locations: int):
    key = random.key(args.seed + locations)
    rng_qkv, rng_coords, rng_cot = random.split(key, 3)
    shape = (args.batch_size, args.num_heads, locations, args.head_dim)
    qs, ks, vs = random.normal(rng_qkv, (3, *shape), dtype=jnp.float32)
    coords = random.uniform(
        rng_coords,
        (args.batch_size, locations, args.coord_dim),
        minval=0.0,
        maxval=50.0,
        dtype=jnp.float32,
    )
    ids = jnp.repeat(
        jnp.arange(locations, dtype=jnp.float32)[None, :, None],
        args.batch_size,
        axis=0,
    )
    lengthscale = jnp.full(
        (args.batch_size, locations, 1), args.lengthscale, dtype=jnp.float32
    )
    meta = jnp.concatenate([coords, ids, lengthscale], axis=-1)
    cotangent = random.normal(rng_cot, shape, dtype=jnp.float32)
    return qs, ks, vs, meta, cotangent


def block_until_ready(tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
        tree,
    )


def mse_and_max_abs(a: jax.Array, b: jax.Array) -> tuple[float, float]:
    diff = a - b
    return float(jnp.mean(diff * diff)), float(jnp.max(jnp.abs(diff)))


def grad_metrics(dense_grads: tuple[jax.Array, ...], custom_grads: tuple[jax.Array, ...]):
    mses, maxes = [], []
    for dense_grad, custom_grad in zip(dense_grads, custom_grads):
        mse, max_abs = mse_and_max_abs(dense_grad, custom_grad)
        mses.append(mse)
        maxes.append(max_abs)
    return max(mses), max(maxes)


@dataclass
class Result:
    locations: int
    batch_size: int
    num_heads: int
    head_dim: int
    qs_chunk_size: int
    ks_chunk_size: int
    output_mse: float
    output_max_abs: float
    grad_mse: float
    grad_max_abs: float
    custom_forward_compile_seconds: float
    custom_backward_compile_seconds: float


def run_case(args: argparse.Namespace, locations: int) -> Result:
    qs, ks, vs, meta, cotangent = make_inputs(args, locations)
    module = Matern12CustomBackwardScanAttention(
        num_heads=args.num_heads,
        coord_dim=args.coord_dim,
        variance=args.variance,
        kernel_jitter=args.kernel_jitter,
        alpha_init=args.alpha_init,
        qs_chunk_size=args.qs_chunk_size,
        ks_chunk_size=args.ks_chunk_size,
    )
    variables = module.init(random.key(args.seed), qs, ks, vs, None, qs_s=meta, ks_s=meta)
    params = variables["params"]
    alpha = params["alpha"]

    def dense_forward(q, k, v, a):
        return dense_reference(
            q,
            k,
            v,
            meta,
            meta,
            a,
            coord_dim=args.coord_dim,
            variance=args.variance,
            kernel_jitter=args.kernel_jitter,
        )

    def custom_forward(q, k, v, p):
        vars_with_params = flax.core.freeze({"params": p})
        return module.apply(vars_with_params, q, k, v, None, qs_s=meta, ks_s=meta)[0]

    dense_out = block_until_ready(jax.jit(dense_forward)(qs, ks, vs, alpha))
    start = perf_counter()
    custom_out = block_until_ready(jax.jit(custom_forward)(qs, ks, vs, params))
    custom_forward_compile_seconds = perf_counter() - start

    def dense_loss(q, k, v, a):
        return jnp.mean(dense_forward(q, k, v, a) * cotangent)

    def custom_loss(q, k, v, p):
        return jnp.mean(custom_forward(q, k, v, p) * cotangent)

    dense_grad = block_until_ready(
        jax.jit(jax.grad(dense_loss, argnums=(0, 1, 2, 3)))(qs, ks, vs, alpha)
    )
    start = perf_counter()
    custom_grad_raw = block_until_ready(
        jax.jit(jax.grad(custom_loss, argnums=(0, 1, 2, 3)))(qs, ks, vs, params)
    )
    custom_backward_compile_seconds = perf_counter() - start
    custom_grad = (
        custom_grad_raw[0],
        custom_grad_raw[1],
        custom_grad_raw[2],
        custom_grad_raw[3]["alpha"],
    )

    output_mse, output_max_abs = mse_and_max_abs(custom_out, dense_out)
    grad_mse, grad_max_abs = grad_metrics(dense_grad, custom_grad)
    return Result(
        locations=locations,
        batch_size=args.batch_size,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
        qs_chunk_size=args.qs_chunk_size,
        ks_chunk_size=args.ks_chunk_size,
        output_mse=output_mse,
        output_max_abs=output_max_abs,
        grad_mse=grad_mse,
        grad_max_abs=grad_max_abs,
        custom_forward_compile_seconds=custom_forward_compile_seconds,
        custom_backward_compile_seconds=custom_backward_compile_seconds,
    )


def main() -> None:
    args = parse_args()
    results = [run_case(args, locations) for locations in args.locations]
    payload = [asdict(result) for result in results]
    print(json.dumps(payload, indent=2))
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
