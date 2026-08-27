"""Targeted dense-vs-standard-scan mathematical consistency checks.

This script does not run NUTS and does not use the custom VJP.  It checks:

1. the Matérn-1/2 GP-bias formula on representative London coordinate blocks;
2. the standard-scan remainder path against explicit padding plus key masking;
3. ordinary-autodiff gradients for the two equivalent remainder treatments.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import FrozenDict
from flax.traverse_util import flatten_dict
from jax import random

from dl4bi.core.attention import biased_scan_attention
from dl4bi.vae.deep_rv import scanned_matern12_kernel_bias
from dl4bi_sps.kernels import matern_1_2
from benchmarks.vae.london_lsoa_resume_hmc import resolve_checkpoint_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=81)
    parser.add_argument("--x64", action="store_true")
    return parser.parse_args()


def metrics(left: Any, right: Any) -> dict[str, float]:
    left64 = np.asarray(left, dtype=np.float64)
    right64 = np.asarray(right, dtype=np.float64)
    diff = left64 - right64
    denom = max(float(np.linalg.norm(left64.ravel())), np.finfo(np.float64).tiny)
    return {
        "mse": float(np.mean(diff * diff)),
        "maximum_absolute_difference": float(np.max(np.abs(diff))),
        "mean_absolute_difference": float(np.mean(np.abs(diff))),
        "relative_l2_difference": float(np.linalg.norm(diff.ravel()) / denom),
    }


def scan_kernel(q_meta: jax.Array, k_meta: jax.Array, alpha: jax.Array) -> jax.Array:
    return scanned_matern12_kernel_bias(
        q_meta,
        k_meta,
        alpha,
        coord_dim=2,
        variance=1.0,
        kernel_jitter=5.0e-4,
    )


def london_kernel_checks(checkpoint: Path) -> dict[str, Any]:
    checkpoint = resolve_checkpoint_root(checkpoint)
    inputs = np.load(checkpoint / "experiment_inputs.npz")
    s = jnp.asarray(inputs["spatial_locations"], dtype=jnp.float32)
    with (checkpoint / "hmc_initial_values.pkl").open("rb") as handle:
        init_values = pickle.load(handle)
    with (checkpoint / "scan_gp_biased" / "trained_params.pkl").open("rb") as handle:
        params = pickle.load(handle)

    ls = jnp.asarray(init_values[0]["ls"], dtype=jnp.float32)
    flat = flatten_dict(params)
    alpha_leaves = {
        "/".join(path): np.asarray(value)
        for path, value in flat.items()
        if path[-1] == "s_bias_a"
    }
    alpha = jnp.asarray(next(iter(alpha_leaves.values())), dtype=jnp.float32)
    ids = jnp.arange(s.shape[0], dtype=jnp.float32)[:, None]
    ls_column = jnp.full((s.shape[0], 1), ls, dtype=jnp.float32)
    meta = jnp.concatenate([s, ids, ls_column], axis=-1)[None, ...]

    block_ranges = {
        "leading_diagonal": (0, 128, 0, 128),
        "interior_off_diagonal": (1024, 1152, 3072, 3200),
        "trailing_remainder": (4864, int(s.shape[0]), 4864, int(s.shape[0])),
    }
    blocks = {}
    for name, (q0, q1, k0, k1) in block_ranges.items():
        dense_raw = matern_1_2(s[q0:q1], s[k0:k1], 1.0, ls)
        if q0 == k0:
            dense_raw = dense_raw + 5.0e-4 * jnp.eye(q1 - q0, dtype=jnp.float32)
        scan_all_heads = scan_kernel(meta[:, q0:q1], meta[:, k0:k1], alpha)
        dense_all_heads = dense_raw[None, None, :, :] * alpha[None, :, None, None]
        blocks[name] = {
            "query_range": [q0, q1],
            "key_range": [k0, k1],
            "shape": list(dense_all_heads.shape),
            "raw_kernel": metrics(
                dense_raw,
                scan_kernel(
                    meta[:, q0:q1],
                    meta[:, k0:k1],
                    jnp.ones_like(alpha),
                )[0, 0],
            ),
            "alpha_scaled_bias": metrics(dense_all_heads, scan_all_heads),
        }

    return {
        "locations": int(s.shape[0]),
        "lengthscale": float(ls),
        "distance": "Euclidean L2 on the same float32 coordinates",
        "variance": 1.0,
        "kernel_jitter": 5.0e-4,
        "alpha_leaves": {name: value.tolist() for name, value in alpha_leaves.items()},
        "blocks": blocks,
    }


def make_metadata(coords: jax.Array, ls: jax.Array) -> jax.Array:
    ids = jnp.arange(coords.shape[1], dtype=coords.dtype)[None, :, None]
    ls_column = jnp.broadcast_to(ls, (coords.shape[0], coords.shape[1], 1))
    return jnp.concatenate([coords, ids, ls_column], axis=-1)


def remainder_vs_padding(seed: int, dtype: Any) -> dict[str, Any]:
    batch, heads, n, dim, chunk = 1, 2, 37, 8, 16
    padded_n = 48
    keys = random.split(random.key(seed), 4)
    q = random.normal(keys[0], (batch, heads, n, dim), dtype=dtype)
    k = random.normal(keys[1], (batch, heads, n, dim), dtype=dtype)
    v = random.normal(keys[2], (batch, heads, n, dim), dtype=dtype)
    coords = random.uniform(keys[3], (batch, n, 2), dtype=dtype)
    alpha = jnp.asarray([-1.0, -0.75], dtype=dtype)
    bias_func = FrozenDict({"s": scan_kernel})
    bias_kwargs = {"s": {"alpha": alpha}}

    def dense_apply(q_real, k_real, v_real, ls):
        meta = make_metadata(coords, ls)
        bias = scan_kernel(meta, meta, alpha)
        scores = jnp.einsum("bhqd,bhkd->bhqk", q_real, k_real) / jnp.sqrt(dim)
        probabilities = jax.nn.softmax(scores + bias, axis=-1)
        return jnp.einsum("bhqk,bhkd->bhqd", probabilities, v_real)

    def apply(q_real, k_real, v_real, ls, padded, adversarial_padding=False):
        if padded:
            pad = padded_n - n
            q_use = jnp.pad(q_real, ((0, 0), (0, 0), (0, pad), (0, 0)))
            k_use = jnp.pad(k_real, ((0, 0), (0, 0), (0, pad), (0, 0)))
            v_use = jnp.pad(v_real, ((0, 0), (0, 0), (0, pad), (0, 0)))
            coords_use = jnp.pad(coords, ((0, 0), (0, pad), (0, 0)))
            if adversarial_padding:
                q_use = q_use.at[:, :, n:, :].set(17.0)
                k_use = k_use.at[:, :, n:, :].set(-23.0)
                v_use = v_use.at[:, :, n:, :].set(31.0)
                coords_use = coords_use.at[:, n:, :].set(101.0)
            mask = jnp.arange(padded_n)[None, :] < n
        else:
            q_use, k_use, v_use, coords_use = q_real, k_real, v_real, coords
            mask = jnp.ones((batch, n), dtype=bool)
        meta = make_metadata(coords_use, ls)
        output = biased_scan_attention(
            q_use,
            k_use,
            v_use,
            mask=mask,
            qs_bias={"s": meta},
            ks_bias={"s": meta},
            bias_func=bias_func,
            bias_kwargs=bias_kwargs,
            qs_chunk_size=chunk,
            ks_chunk_size=chunk,
        )
        return output[:, :, :n, :]

    ls = jnp.asarray(0.37, dtype=dtype)
    direct = apply(q, k, v, ls, False)
    padded = apply(q, k, v, ls, True)
    padded_adversarial = apply(q, k, v, ls, True, True)
    dense = dense_apply(q, k, v, ls)

    def loss(q_arg, k_arg, v_arg, ls_arg, padded_arg, adversarial_padding=False):
        output = apply(
            q_arg, k_arg, v_arg, ls_arg, padded_arg, adversarial_padding
        )
        weights = jnp.linspace(0.25, 1.25, output.size, dtype=output.dtype).reshape(
            output.shape
        )
        return jnp.sum(output * weights)

    direct_grad = jax.grad(lambda q_, k_, v_, ls_: loss(q_, k_, v_, ls_, False), (0, 1, 2, 3))(
        q, k, v, ls
    )
    padded_grad = jax.grad(lambda q_, k_, v_, ls_: loss(q_, k_, v_, ls_, True), (0, 1, 2, 3))(
        q, k, v, ls
    )
    padded_adversarial_grad = jax.grad(
        lambda q_, k_, v_, ls_: loss(q_, k_, v_, ls_, True, True),
        (0, 1, 2, 3),
    )(q, k, v, ls)
    dense_grad = jax.grad(
        lambda q_, k_, v_, ls_: jnp.sum(
            dense_apply(q_, k_, v_, ls_)
            * jnp.linspace(
                0.25,
                1.25,
                direct.size,
                dtype=direct.dtype,
            ).reshape(direct.shape)
        ),
        (0, 1, 2, 3),
    )(q, k, v, ls)
    direct.block_until_ready()
    padded.block_until_ready()
    return {
        "real_length": n,
        "padded_length": padded_n,
        "chunk_size": chunk,
        "direct_remainder_blocks": [3, 3],
        "padded_full_blocks": [3, 3],
        "output": metrics(direct, padded),
        "dense_vs_direct_scan_output": metrics(dense, direct),
        "masked_padding_invariance_output": metrics(padded, padded_adversarial),
        "gradients": {
            name: metrics(left, right)
            for name, left, right in zip(
                ("q", "k", "v", "ls"), direct_grad, padded_grad, strict=True
            )
        },
        "masked_padding_invariance_gradients": {
            name: metrics(left, right)
            for name, left, right in zip(
                ("q", "k", "v", "ls"),
                padded_grad,
                padded_adversarial_grad,
                strict=True,
            )
        },
        "dense_vs_direct_scan_gradients": {
            name: metrics(left, right)
            for name, left, right in zip(
                ("q", "k", "v", "ls"), dense_grad, direct_grad, strict=True
            )
        },
    }


def main() -> None:
    args = parse_args()
    if args.x64:
        jax.config.update("jax_enable_x64", True)
    dtype = jnp.float64 if args.x64 else jnp.float32
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "device": jax.devices()[0].device_kind,
        "dtype": "float64" if args.x64 else "float32",
        "custom_vjp_used": False,
        "nuts_run": False,
        "london_kernel": london_kernel_checks(args.checkpoint_dir),
        "standard_scan_remainder_vs_explicit_padding": remainder_vs_padding(
            args.seed, dtype
        ),
    }
    output = args.output_dir / "minimal_scan_consistency_diagnostic.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
