"""Smoke-test the custom-backward scan backend inside KernelBiasScanTransformerDeepRV.

This is a model-level smoke test, not a full training experiment. It checks that
``KernelBiasScanTransformerDeepRV(use_custom_backward=True)`` can run a forward
pass and a parameter-gradient backward pass on a synthetic GP-like batch.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
from jax import random

from dl4bi.core.mlp import MLP
from dl4bi.vae.deep_rv import KernelBiasScanTransformerDeepRV


@dataclass
class Result:
    locations: int
    batch_size: int
    dim: int
    num_blks: int
    num_heads: int
    qs_chunk_size: int
    ks_chunk_size: int
    backend: str
    forward_compile_plus_run_seconds: float | None
    backward_compile_plus_run_seconds: float | None
    loss: float | None
    grad_l2_norm: float | None
    output_finite: bool
    grad_finite: bool
    success: bool
    error: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locations", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--num-blks", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--coord-dim", type=int, default=2)
    parser.add_argument("--lengthscale", type=float, default=20.0)
    parser.add_argument("--variance", type=float, default=1.0)
    parser.add_argument("--kernel-jitter", type=float, default=5.0e-4)
    parser.add_argument("--qs-chunk-size", type=int, default=256)
    parser.add_argument("--ks-chunk-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--csv-output", type=Path, default=None)
    return parser.parse_args()


def matern12_kernel(
    s: jax.Array,
    lengthscale: float,
    variance: float,
    kernel_jitter: float,
) -> jax.Array:
    diff = s[:, None, :] - s[None, :, :]
    dist = jnp.sqrt(jnp.maximum(jnp.sum(diff * diff, axis=-1), 0.0))
    kernel = variance * jnp.exp(-dist / lengthscale)
    return kernel + kernel_jitter * jnp.eye(s.shape[0], dtype=s.dtype)


def make_batch(args: argparse.Namespace) -> dict[str, jax.Array]:
    rng = random.key(args.seed)
    rng_s, rng_z = random.split(rng)
    s = random.uniform(
        rng_s,
        (args.locations, args.coord_dim),
        minval=0.0,
        maxval=50.0,
        dtype=jnp.float32,
    )
    z = random.normal(rng_z, (args.batch_size, args.locations), dtype=jnp.float32)
    kernel = matern12_kernel(
        s,
        lengthscale=args.lengthscale,
        variance=args.variance,
        kernel_jitter=args.kernel_jitter,
    )
    chol = jnp.linalg.cholesky(kernel)
    f = jnp.einsum("ij,bj->bi", chol, z)
    return {
        "z": z,
        "conditionals": jnp.asarray([args.lengthscale], dtype=jnp.float32),
        "s": s,
        "K": kernel,
        "mask": jnp.ones((args.batch_size, args.locations), dtype=bool),
        "f": f,
    }


def tree_all_finite(tree: Any) -> bool:
    return all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree_util.tree_leaves(tree)
        if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.number)
    )


def tree_l2_norm(tree: Any) -> float:
    leaves = [
        leaf
        for leaf in jax.tree_util.tree_leaves(tree)
        if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.number)
    ]
    return float(jnp.sqrt(sum(jnp.sum(jnp.square(leaf)) for leaf in leaves)))


def block_until_ready(tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
        tree,
    )


def build_model(args: argparse.Namespace) -> KernelBiasScanTransformerDeepRV:
    return KernelBiasScanTransformerDeepRV(
        max_locations=args.locations,
        dim=args.dim,
        num_blks=args.num_blks,
        num_heads=args.num_heads,
        head=MLP([args.dim * 2, args.dim, 1]),
        lengthscale_idx=0,
        variance=args.variance,
        kernel_jitter=args.kernel_jitter,
        bias_alpha_init=-1.0,
        qs_chunk_size=args.qs_chunk_size,
        ks_chunk_size=args.ks_chunk_size,
        use_custom_backward=True,
    )


def run_case(args: argparse.Namespace) -> Result:
    model = build_model(args)
    batch = make_batch(args)
    rng_init = random.key(args.seed + 1)
    row = Result(
        locations=args.locations,
        batch_size=args.batch_size,
        dim=args.dim,
        num_blks=args.num_blks,
        num_heads=args.num_heads,
        qs_chunk_size=args.qs_chunk_size,
        ks_chunk_size=args.ks_chunk_size,
        backend="KernelBiasScanTransformerDeepRV(use_custom_backward=True)",
        forward_compile_plus_run_seconds=None,
        backward_compile_plus_run_seconds=None,
        loss=None,
        grad_l2_norm=None,
        output_finite=False,
        grad_finite=False,
        success=False,
        error="",
    )

    try:
        variables = model.init(
            {"params": rng_init, "extra": rng_init},
            batch["z"],
            batch["conditionals"],
            batch["s"],
            K=batch["K"],
            mask=batch["mask"],
        )
        params = variables["params"]

        def forward_loss(p):
            out = model.apply(
                {"params": p},
                batch["z"],
                batch["conditionals"],
                batch["s"],
                K=batch["K"],
                mask=batch["mask"],
            )
            diff = (out.f_hat.squeeze(-1) - batch["f"]) * batch["mask"]
            return jnp.sum(diff * diff) / jnp.sum(batch["mask"])

        forward_jit = jax.jit(forward_loss)
        start = perf_counter()
        loss = block_until_ready(forward_jit(params))
        row.forward_compile_plus_run_seconds = perf_counter() - start
        row.loss = float(loss)
        row.output_finite = bool(jnp.isfinite(loss))

        grad_jit = jax.jit(jax.grad(forward_loss))
        start = perf_counter()
        grads = block_until_ready(grad_jit(params))
        row.backward_compile_plus_run_seconds = perf_counter() - start
        row.grad_finite = tree_all_finite(grads)
        row.grad_l2_norm = tree_l2_norm(grads)
        row.success = row.output_finite and row.grad_finite
    except Exception as exc:  # noqa: BLE001 - benchmark records failures.
        row.error = repr(exc)
    return row


def write_outputs(args: argparse.Namespace, result: Result) -> None:
    payload = asdict(result)
    print(json.dumps(payload, indent=2))
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.csv_output is not None:
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(payload))
            writer.writeheader()
            writer.writerow(payload)


def main() -> None:
    args = parse_args()
    print(f"jax_version={jax.__version__}")
    print(f"default_backend={jax.default_backend()}")
    print(f"devices={jax.devices()}")
    write_outputs(args, run_case(args))


if __name__ == "__main__":
    main()
