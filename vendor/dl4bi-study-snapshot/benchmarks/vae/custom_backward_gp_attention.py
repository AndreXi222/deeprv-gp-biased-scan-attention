"""Prototype custom-backward GP-biased scan attention benchmark.

This file is intentionally attention-level only. It implements the same target

    softmax(Q K^T / sqrt(d_h) + alpha K_theta(s, s)) V

but defines a custom VJP for the scan version. The backward pass recomputes
score/kernel blocks and accumulates dQ, dK, dV, and dAlpha block by block, so it
does not rely on JAX autodiff through the forward scan.

Current scope:
- supports unmasked self-attention with Q length == K length;
- supports gradients for Q/K/V/alpha;
- treats spatial coordinates as fixed inputs, so coordinate gradients are zero.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
from jax import lax, random


def matern12_kernel(
    coords_q: jax.Array,
    coords_k: jax.Array,
    lengthscale: float = 20.0,
    variance: float = 1.0,
) -> jax.Array:
    """Matérn-1/2 / exponential kernel for coordinate blocks.

    Args:
        coords_q: query coordinates, shape [B, Q, C].
        coords_k: key coordinates, shape [B, K, C].

    Returns:
        Kernel block, shape [B, Q, K].
    """
    diff = coords_q[:, :, None, :] - coords_k[:, None, :, :]
    dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1.0e-12)
    return variance * jnp.exp(-dist / lengthscale)


def dense_gp_biased_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    coords: jax.Array,
    alpha: jax.Array,
    lengthscale: float = 20.0,
    variance: float = 1.0,
) -> jax.Array:
    """Dense reference implementation. Shapes: q/k/v [B, H, N, D]."""
    d = q.shape[-1]
    qk = jnp.einsum("bhqd,bhkd->bhqk", q, k) / jnp.sqrt(d)
    kernel = matern12_kernel(coords, coords, lengthscale, variance)
    scores = qk + alpha[None, :, None, None] * kernel[:, None, :, :]
    probs = jax.nn.softmax(scores, axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", probs, v)


def _score_block(
    q_block: jax.Array,
    k_block: jax.Array,
    coords_q: jax.Array,
    coords_k: jax.Array,
    alpha: jax.Array,
    lengthscale: float,
    variance: float,
) -> tuple[jax.Array, jax.Array]:
    d = q_block.shape[-1]
    qk = jnp.einsum("bhqd,bhkd->bhqk", q_block, k_block) / jnp.sqrt(d)
    kernel = matern12_kernel(coords_q, coords_k, lengthscale, variance)
    scores = qk + alpha[None, :, None, None] * kernel[:, None, :, :]
    return scores, kernel


def _scan_forward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    coords: jax.Array,
    alpha: jax.Array,
    q_chunk: int,
    k_chunk: int,
    lengthscale: float = 20.0,
    variance: float = 1.0,
) -> jax.Array:
    """Blockwise online-softmax forward pass."""
    b, h, n, d = q.shape
    d_v = v.shape[-1]
    coord_dim = coords.shape[-1]
    if n % q_chunk or n % k_chunk:
        raise ValueError("This prototype requires N divisible by q_chunk and k_chunk.")

    num_q_blocks = n // q_chunk
    num_k_blocks = n // k_chunk
    out0 = jnp.zeros((b, h, n, d_v), dtype=q.dtype)

    def q_loop(qi: int, out: jax.Array) -> jax.Array:
        q_start = qi * q_chunk
        q_block = lax.dynamic_slice(q, (0, 0, q_start, 0), (b, h, q_chunk, d))
        coords_q = lax.dynamic_slice(
            coords, (0, q_start, 0), (b, q_chunk, coord_dim)
        )
        m0 = jnp.full((b, h, q_chunk, 1), -jnp.inf, dtype=q.dtype)
        l0 = jnp.zeros((b, h, q_chunk, 1), dtype=q.dtype)
        acc0 = jnp.zeros((b, h, q_chunk, d_v), dtype=q.dtype)

        def k_loop(ki: int, carry: tuple[jax.Array, jax.Array, jax.Array]):
            m, l, acc = carry
            k_start = ki * k_chunk
            k_block = lax.dynamic_slice(k, (0, 0, k_start, 0), (b, h, k_chunk, d))
            v_block = lax.dynamic_slice(v, (0, 0, k_start, 0), (b, h, k_chunk, d_v))
            coords_k = lax.dynamic_slice(
                coords, (0, k_start, 0), (b, k_chunk, coord_dim)
            )
            scores, _ = _score_block(
                q_block, k_block, coords_q, coords_k, alpha, lengthscale, variance
            )
            block_m = jnp.max(scores, axis=-1, keepdims=True)
            new_m = jnp.maximum(m, block_m)
            old_scale = jnp.exp(m - new_m)
            exp_scores = jnp.exp(scores - new_m)
            new_l = old_scale * l + jnp.sum(exp_scores, axis=-1, keepdims=True)
            new_acc = old_scale * acc + jnp.einsum(
                "bhqk,bhkd->bhqd", exp_scores, v_block
            )
            return new_m, new_l, new_acc

        m, l, acc = lax.fori_loop(0, num_k_blocks, k_loop, (m0, l0, acc0))
        out_block = acc / l
        return lax.dynamic_update_slice(out, out_block, (0, 0, q_start, 0))

    return lax.fori_loop(0, num_q_blocks, q_loop, out0)


def _manual_backward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    coords: jax.Array,
    alpha: jax.Array,
    out: jax.Array,
    grad_out: jax.Array,
    q_chunk: int,
    k_chunk: int,
    lengthscale: float = 20.0,
    variance: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Manual blockwise VJP for GP-biased attention."""
    b, h, n, d = q.shape
    d_v = v.shape[-1]
    coord_dim = coords.shape[-1]
    scale = 1.0 / jnp.sqrt(d)
    num_q_blocks = n // q_chunk
    num_k_blocks = n // k_chunk

    dq0 = jnp.zeros_like(q)
    dk0 = jnp.zeros_like(k)
    dv0 = jnp.zeros_like(v)
    dalpha0 = jnp.zeros_like(alpha)

    def q_loop(qi: int, carry):
        dq, dk, dv, dalpha = carry
        q_start = qi * q_chunk
        q_block = lax.dynamic_slice(q, (0, 0, q_start, 0), (b, h, q_chunk, d))
        out_block = lax.dynamic_slice(out, (0, 0, q_start, 0), (b, h, q_chunk, d_v))
        grad_block = lax.dynamic_slice(
            grad_out, (0, 0, q_start, 0), (b, h, q_chunk, d_v)
        )
        coords_q = lax.dynamic_slice(
            coords, (0, q_start, 0), (b, q_chunk, coord_dim)
        )

        # Recompute row-wise softmax statistics for this query block.
        m0 = jnp.full((b, h, q_chunk, 1), -jnp.inf, dtype=q.dtype)
        l0 = jnp.zeros((b, h, q_chunk, 1), dtype=q.dtype)

        def stats_loop(ki: int, carry_stats):
            m, l = carry_stats
            k_start = ki * k_chunk
            k_block = lax.dynamic_slice(k, (0, 0, k_start, 0), (b, h, k_chunk, d))
            coords_k = lax.dynamic_slice(
                coords, (0, k_start, 0), (b, k_chunk, coord_dim)
            )
            scores, _ = _score_block(
                q_block, k_block, coords_q, coords_k, alpha, lengthscale, variance
            )
            block_m = jnp.max(scores, axis=-1, keepdims=True)
            new_m = jnp.maximum(m, block_m)
            old_scale = jnp.exp(m - new_m)
            exp_scores = jnp.exp(scores - new_m)
            new_l = old_scale * l + jnp.sum(exp_scores, axis=-1, keepdims=True)
            return new_m, new_l

        row_m, row_l = lax.fori_loop(0, num_k_blocks, stats_loop, (m0, l0))
        delta = jnp.sum(grad_block * out_block, axis=-1, keepdims=True)
        dq_block0 = jnp.zeros_like(q_block)

        def grad_k_loop(ki: int, inner):
            dq_block, dk_inner, dv_inner, dalpha_inner = inner
            k_start = ki * k_chunk
            k_block = lax.dynamic_slice(k, (0, 0, k_start, 0), (b, h, k_chunk, d))
            v_block = lax.dynamic_slice(v, (0, 0, k_start, 0), (b, h, k_chunk, d_v))
            coords_k = lax.dynamic_slice(
                coords, (0, k_start, 0), (b, k_chunk, coord_dim)
            )
            scores, kernel = _score_block(
                q_block, k_block, coords_q, coords_k, alpha, lengthscale, variance
            )
            probs = jnp.exp(scores - row_m) / row_l
            d_probs = jnp.einsum("bhqd,bhkd->bhqk", grad_block, v_block)
            d_scores = probs * (d_probs - delta)

            dq_add = jnp.einsum("bhqk,bhkd->bhqd", d_scores, k_block) * scale
            dk_add = jnp.einsum("bhqk,bhqd->bhkd", d_scores, q_block) * scale
            dv_add = jnp.einsum("bhqk,bhqd->bhkd", probs, grad_block)
            dalpha_add = jnp.sum(d_scores * kernel[:, None, :, :], axis=(0, 2, 3))

            dk_old = lax.dynamic_slice(
                dk_inner, (0, 0, k_start, 0), (b, h, k_chunk, d)
            )
            dv_old = lax.dynamic_slice(
                dv_inner, (0, 0, k_start, 0), (b, h, k_chunk, d_v)
            )
            dk_inner = lax.dynamic_update_slice(
                dk_inner, dk_old + dk_add, (0, 0, k_start, 0)
            )
            dv_inner = lax.dynamic_update_slice(
                dv_inner, dv_old + dv_add, (0, 0, k_start, 0)
            )
            return dq_block + dq_add, dk_inner, dv_inner, dalpha_inner + dalpha_add

        dq_block, dk, dv, dalpha = lax.fori_loop(
            0, num_k_blocks, grad_k_loop, (dq_block0, dk, dv, dalpha)
        )
        dq = lax.dynamic_update_slice(dq, dq_block, (0, 0, q_start, 0))
        return dq, dk, dv, dalpha

    dq, dk, dv, dalpha = lax.fori_loop(
        0, num_q_blocks, q_loop, (dq0, dk0, dv0, dalpha0)
    )
    dcoords = jnp.zeros_like(coords)
    return dq, dk, dv, dcoords, dalpha


def make_custom_vjp_gp_attention(q_chunk: int = 512, k_chunk: int = 512):
    """Create a custom-VJP scan attention function with fixed chunk sizes."""

    @jax.custom_vjp
    def attention(q, k, v, coords, alpha):
        return _scan_forward(q, k, v, coords, alpha, q_chunk, k_chunk)

    def attention_fwd(q, k, v, coords, alpha):
        out = _scan_forward(q, k, v, coords, alpha, q_chunk, k_chunk)
        return out, (q, k, v, coords, alpha, out)

    def attention_bwd(res, grad_out):
        q, k, v, coords, alpha, out = res
        return _manual_backward(
            q, k, v, coords, alpha, out, grad_out, q_chunk, k_chunk
        )

    attention.defvjp(attention_fwd, attention_bwd)
    return attention


def make_inputs(n: int, b: int, h: int, d: int, seed: int = 0):
    key = random.PRNGKey(seed)
    key_q, key_k, key_v, key_coords, key_cot = random.split(key, 5)
    q = random.normal(key_q, (b, h, n, d), dtype=jnp.float32) * 0.2
    k = random.normal(key_k, (b, h, n, d), dtype=jnp.float32) * 0.2
    v = random.normal(key_v, (b, h, n, d), dtype=jnp.float32)
    coords = random.uniform(key_coords, (b, n, 2), dtype=jnp.float32) * 100.0
    cotangent = random.normal(key_cot, (b, h, n, d), dtype=jnp.float32)
    alpha = jnp.full((h,), -1.0, dtype=jnp.float32)
    return q, k, v, coords, alpha, cotangent


def tree_mse(a, b) -> float:
    leaves_a, leaves_b = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    vals = [jnp.mean((x - y) ** 2) for x, y in zip(leaves_a, leaves_b)]
    return float(jnp.mean(jnp.stack(vals)))


def tree_max_abs(a, b) -> float:
    leaves_a, leaves_b = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    vals = [jnp.max(jnp.abs(x - y)) for x, y in zip(leaves_a, leaves_b)]
    return float(jnp.max(jnp.stack(vals)))


@dataclass
class Result:
    n: int
    heads: int
    head_dim: int
    q_chunk: int
    k_chunk: int
    output_mse: float
    output_max_abs: float
    grad_mse: float
    grad_max_abs: float
    custom_forward_seconds: float
    custom_backward_seconds: float


def time_call(fn, *args):
    start = time.perf_counter()
    y = fn(*args)
    jax.block_until_ready(y)
    return y, time.perf_counter() - start


def run_correctness(args) -> Result:
    q, k, v, coords, alpha, cotangent = make_inputs(
        args.n, args.batch_size, args.heads, args.head_dim, args.seed
    )
    custom_attention = make_custom_vjp_gp_attention(args.q_chunk, args.k_chunk)

    dense_jit = jax.jit(dense_gp_biased_attention)
    custom_jit = jax.jit(custom_attention)

    dense_out = dense_jit(q, k, v, coords, alpha)
    custom_out, f_time = time_call(custom_jit, q, k, v, coords, alpha)

    def dense_loss(q_, k_, v_, alpha_):
        return jnp.mean(dense_gp_biased_attention(q_, k_, v_, coords, alpha_) * cotangent)

    def custom_loss(q_, k_, v_, alpha_):
        return jnp.mean(custom_attention(q_, k_, v_, coords, alpha_) * cotangent)

    dense_grad_fn = jax.jit(jax.grad(dense_loss, argnums=(0, 1, 2, 3)))
    custom_grad_fn = jax.jit(jax.grad(custom_loss, argnums=(0, 1, 2, 3)))

    dense_grads = dense_grad_fn(q, k, v, alpha)
    custom_grads, b_time = time_call(custom_grad_fn, q, k, v, alpha)

    return Result(
        n=args.n,
        heads=args.heads,
        head_dim=args.head_dim,
        q_chunk=args.q_chunk,
        k_chunk=args.k_chunk,
        output_mse=tree_mse(custom_out, dense_out),
        output_max_abs=tree_max_abs(custom_out, dense_out),
        grad_mse=tree_mse(custom_grads, dense_grads),
        grad_max_abs=tree_max_abs(custom_grads, dense_grads),
        custom_forward_seconds=f_time,
        custom_backward_seconds=b_time,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--q-chunk", type=int, default=128)
    parser.add_argument("--k-chunk", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    result = run_correctness(args)
    print(json.dumps(asdict(result), indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
