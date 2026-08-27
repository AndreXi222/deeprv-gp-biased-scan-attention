"""Custom-backward GP-biased scan attention for DeepRV experiments.

This module implements the DeepRV-specific Matérn-1/2 GP-kernel-biased
attention target

    softmax(QK^T / sqrt(d_h) + alpha K_theta(s, s)) V

with a custom VJP. The backward pass recomputes score/kernel blocks and
accumulates gradients blockwise instead of differentiating through the whole
online-softmax scan. It is intentionally narrower than the generic
``BiasedScanAttention`` module: it targets the arbitrary-location DeepRV
Matérn-1/2 kernel-bias setting.
"""

from __future__ import annotations

from typing import Optional

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax import Array, lax


def _matern12_kernel_from_meta(
    qs_meta: Array,
    ks_meta: Array,
    coord_dim: int,
    variance: float,
    kernel_jitter: float,
) -> Array:
    """Compute a Matérn-1/2 kernel block from DeepRV metadata.

    Metadata layout is ``[coords..., location_id, lengthscale]``.
    """
    qs_s, ks_s = qs_meta[..., :coord_dim], ks_meta[..., :coord_dim]
    qs_id, ks_id = qs_meta[..., coord_dim], ks_meta[..., coord_dim]
    lengthscale = qs_meta[..., coord_dim + 1]
    diff = qs_s[:, :, None, :] - ks_s[:, None, :, :]
    dist = jnp.sqrt(jnp.maximum(jnp.sum(diff * diff, axis=-1), 0.0))
    kernel = variance * jnp.exp(-dist / lengthscale[:, :, None])
    same_location = qs_id[:, :, None] == ks_id[:, None, :]
    return kernel + kernel_jitter * same_location


def _score_block(
    qs_block: Array,
    ks_block: Array,
    qs_meta_block: Array,
    ks_meta_block: Array,
    alpha: Array,
    coord_dim: int,
    variance: float,
    kernel_jitter: float,
) -> tuple[Array, Array]:
    d = qs_block.shape[-1]
    qk = jnp.einsum("bhqd,bhkd->bhqk", qs_block, ks_block) / jnp.sqrt(d)
    kernel = _matern12_kernel_from_meta(
        qs_meta_block,
        ks_meta_block,
        coord_dim=coord_dim,
        variance=variance,
        kernel_jitter=kernel_jitter,
    )
    scores = qk + alpha[None, :, None, None] * kernel[:, None, :, :]
    return scores, kernel


def _forward_scan(
    qs: Array,
    ks: Array,
    vs: Array,
    qs_meta: Array,
    ks_meta: Array,
    mask: Array,
    alpha: Array,
    q_chunk_size: int,
    k_chunk_size: int,
    coord_dim: int,
    variance: float,
    kernel_jitter: float,
) -> Array:
    """Run blockwise online-softmax GP-biased attention."""
    b, h, q_len, d = qs.shape
    k_len, d_v = ks.shape[2], vs.shape[-1]
    meta_dim = qs_meta.shape[-1]
    q_blocks = q_len // q_chunk_size
    k_blocks = k_len // k_chunk_size
    out0 = jnp.zeros((b, h, q_len, d_v), dtype=qs.dtype)

    def q_loop(qi: int, out: Array) -> Array:
        q_start = qi * q_chunk_size
        qs_block = lax.dynamic_slice(
            qs, (0, 0, q_start, 0), (b, h, q_chunk_size, d)
        )
        qs_meta_block = lax.dynamic_slice(
            qs_meta, (0, q_start, 0), (b, q_chunk_size, meta_dim)
        )
        row_max0 = jnp.full((b, h, q_chunk_size, 1), -jnp.inf, dtype=qs.dtype)
        row_sum0 = jnp.zeros((b, h, q_chunk_size, 1), dtype=qs.dtype)
        acc0 = jnp.zeros((b, h, q_chunk_size, d_v), dtype=qs.dtype)

        def k_loop(ki: int, carry: tuple[Array, Array, Array]):
            row_max, row_sum, acc = carry
            k_start = ki * k_chunk_size
            ks_block = lax.dynamic_slice(
                ks, (0, 0, k_start, 0), (b, h, k_chunk_size, d)
            )
            vs_block = lax.dynamic_slice(
                vs, (0, 0, k_start, 0), (b, h, k_chunk_size, d_v)
            )
            ks_meta_block = lax.dynamic_slice(
                ks_meta, (0, k_start, 0), (b, k_chunk_size, meta_dim)
            )
            mask_block = lax.dynamic_slice(mask, (0, k_start), (b, k_chunk_size))
            scores, _ = _score_block(
                qs_block,
                ks_block,
                qs_meta_block,
                ks_meta_block,
                alpha,
                coord_dim,
                variance,
                kernel_jitter,
            )
            scores = jnp.where(mask_block[:, None, None, :] > 0, scores, -jnp.inf)
            block_max = jnp.max(scores, axis=-1, keepdims=True)
            new_row_max = jnp.maximum(row_max, block_max)
            old_scale = jnp.exp(row_max - new_row_max)
            exp_scores = jnp.exp(scores - new_row_max)
            new_row_sum = old_scale * row_sum + jnp.sum(
                exp_scores, axis=-1, keepdims=True
            )
            new_acc = old_scale * acc + jnp.einsum(
                "bhqk,bhkd->bhqd", exp_scores, vs_block
            )
            return new_row_max, new_row_sum, new_acc

        _, row_sum, acc = lax.fori_loop(
            0, k_blocks, k_loop, (row_max0, row_sum0, acc0)
        )
        out_block = acc / row_sum
        return lax.dynamic_update_slice(out, out_block, (0, 0, q_start, 0))

    return lax.fori_loop(0, q_blocks, q_loop, out0)


def _backward_scan(
    qs: Array,
    ks: Array,
    vs: Array,
    qs_meta: Array,
    ks_meta: Array,
    mask: Array,
    alpha: Array,
    out: Array,
    grad_out: Array,
    q_chunk_size: int,
    k_chunk_size: int,
    coord_dim: int,
    variance: float,
    kernel_jitter: float,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Manual blockwise VJP for GP-biased attention."""
    b, h, q_len, d = qs.shape
    k_len, d_v = ks.shape[2], vs.shape[-1]
    meta_dim = qs_meta.shape[-1]
    scale = 1.0 / jnp.sqrt(d)
    q_blocks = q_len // q_chunk_size
    k_blocks = k_len // k_chunk_size

    dqs0 = jnp.zeros_like(qs)
    dks0 = jnp.zeros_like(ks)
    dvs0 = jnp.zeros_like(vs)
    dalpha0 = jnp.zeros_like(alpha)

    def q_loop(qi: int, carry: tuple[Array, Array, Array, Array]):
        dqs, dks, dvs, dalpha = carry
        q_start = qi * q_chunk_size
        qs_block = lax.dynamic_slice(
            qs, (0, 0, q_start, 0), (b, h, q_chunk_size, d)
        )
        out_block = lax.dynamic_slice(
            out, (0, 0, q_start, 0), (b, h, q_chunk_size, d_v)
        )
        grad_block = lax.dynamic_slice(
            grad_out, (0, 0, q_start, 0), (b, h, q_chunk_size, d_v)
        )
        qs_meta_block = lax.dynamic_slice(
            qs_meta, (0, q_start, 0), (b, q_chunk_size, meta_dim)
        )
        row_max0 = jnp.full((b, h, q_chunk_size, 1), -jnp.inf, dtype=qs.dtype)
        row_sum0 = jnp.zeros((b, h, q_chunk_size, 1), dtype=qs.dtype)

        def stats_loop(ki: int, stats: tuple[Array, Array]):
            row_max, row_sum = stats
            k_start = ki * k_chunk_size
            ks_block = lax.dynamic_slice(
                ks, (0, 0, k_start, 0), (b, h, k_chunk_size, d)
            )
            ks_meta_block = lax.dynamic_slice(
                ks_meta, (0, k_start, 0), (b, k_chunk_size, meta_dim)
            )
            mask_block = lax.dynamic_slice(mask, (0, k_start), (b, k_chunk_size))
            scores, _ = _score_block(
                qs_block,
                ks_block,
                qs_meta_block,
                ks_meta_block,
                alpha,
                coord_dim,
                variance,
                kernel_jitter,
            )
            scores = jnp.where(mask_block[:, None, None, :] > 0, scores, -jnp.inf)
            block_max = jnp.max(scores, axis=-1, keepdims=True)
            new_row_max = jnp.maximum(row_max, block_max)
            old_scale = jnp.exp(row_max - new_row_max)
            exp_scores = jnp.exp(scores - new_row_max)
            new_row_sum = old_scale * row_sum + jnp.sum(
                exp_scores, axis=-1, keepdims=True
            )
            return new_row_max, new_row_sum

        row_max, row_sum = lax.fori_loop(
            0, k_blocks, stats_loop, (row_max0, row_sum0)
        )
        delta = jnp.sum(grad_block * out_block, axis=-1, keepdims=True)
        dqs_block0 = jnp.zeros_like(qs_block)

        def grad_loop(ki: int, inner: tuple[Array, Array, Array, Array]):
            dqs_block, dks_inner, dvs_inner, dalpha_inner = inner
            k_start = ki * k_chunk_size
            ks_block = lax.dynamic_slice(
                ks, (0, 0, k_start, 0), (b, h, k_chunk_size, d)
            )
            vs_block = lax.dynamic_slice(
                vs, (0, 0, k_start, 0), (b, h, k_chunk_size, d_v)
            )
            ks_meta_block = lax.dynamic_slice(
                ks_meta, (0, k_start, 0), (b, k_chunk_size, meta_dim)
            )
            mask_block = lax.dynamic_slice(mask, (0, k_start), (b, k_chunk_size))
            scores, kernel = _score_block(
                qs_block,
                ks_block,
                qs_meta_block,
                ks_meta_block,
                alpha,
                coord_dim,
                variance,
                kernel_jitter,
            )
            scores = jnp.where(mask_block[:, None, None, :] > 0, scores, -jnp.inf)
            probs = jnp.exp(scores - row_max) / row_sum
            dprobs = jnp.einsum("bhqd,bhkd->bhqk", grad_block, vs_block)
            dscores = probs * (dprobs - delta)

            dqs_add = jnp.einsum("bhqk,bhkd->bhqd", dscores, ks_block) * scale
            dks_add = jnp.einsum("bhqk,bhqd->bhkd", dscores, qs_block) * scale
            dvs_add = jnp.einsum("bhqk,bhqd->bhkd", probs, grad_block)
            dalpha_add = jnp.sum(
                dscores * kernel[:, None, :, :], axis=(0, 2, 3)
            )

            dks_old = lax.dynamic_slice(
                dks_inner, (0, 0, k_start, 0), (b, h, k_chunk_size, d)
            )
            dvs_old = lax.dynamic_slice(
                dvs_inner, (0, 0, k_start, 0), (b, h, k_chunk_size, d_v)
            )
            dks_inner = lax.dynamic_update_slice(
                dks_inner, dks_old + dks_add, (0, 0, k_start, 0)
            )
            dvs_inner = lax.dynamic_update_slice(
                dvs_inner, dvs_old + dvs_add, (0, 0, k_start, 0)
            )
            return (
                dqs_block + dqs_add,
                dks_inner,
                dvs_inner,
                dalpha_inner + dalpha_add,
            )

        dqs_block, dks, dvs, dalpha = lax.fori_loop(
            0, k_blocks, grad_loop, (dqs_block0, dks, dvs, dalpha)
        )
        dqs = lax.dynamic_update_slice(dqs, dqs_block, (0, 0, q_start, 0))
        return dqs, dks, dvs, dalpha

    dqs, dks, dvs, dalpha = lax.fori_loop(
        0, q_blocks, q_loop, (dqs0, dks0, dvs0, dalpha0)
    )
    return (
        dqs,
        dks,
        dvs,
        jnp.zeros_like(qs_meta),
        jnp.zeros_like(ks_meta),
        jnp.zeros_like(mask),
        dalpha,
    )


def make_matern12_custom_vjp_attention(
    q_chunk_size: int,
    k_chunk_size: int,
    coord_dim: int,
    variance: float,
    kernel_jitter: float,
):
    """Create a fixed-configuration custom-VJP attention function."""

    @jax.custom_vjp
    def attention(qs: Array, ks: Array, vs: Array, qs_meta: Array, ks_meta: Array, mask: Array, alpha: Array):
        return _forward_scan(
            qs,
            ks,
            vs,
            qs_meta,
            ks_meta,
            mask,
            alpha,
            q_chunk_size,
            k_chunk_size,
            coord_dim,
            variance,
            kernel_jitter,
        )

    def attention_fwd(qs: Array, ks: Array, vs: Array, qs_meta: Array, ks_meta: Array, mask: Array, alpha: Array):
        out = _forward_scan(
            qs,
            ks,
            vs,
            qs_meta,
            ks_meta,
            mask,
            alpha,
            q_chunk_size,
            k_chunk_size,
            coord_dim,
            variance,
            kernel_jitter,
        )
        return out, (qs, ks, vs, qs_meta, ks_meta, mask, alpha, out)

    def attention_bwd(res, grad_out: Array):
        qs, ks, vs, qs_meta, ks_meta, mask, alpha, out = res
        return _backward_scan(
            qs,
            ks,
            vs,
            qs_meta,
            ks_meta,
            mask,
            alpha,
            out,
            grad_out,
            q_chunk_size,
            k_chunk_size,
            coord_dim,
            variance,
            kernel_jitter,
        )

    attention.defvjp(attention_fwd, attention_bwd)
    return attention


class Matern12CustomBackwardScanAttention(nn.Module):
    """DeepRV-specific GP-biased scan attention with a custom backward pass."""

    num_heads: int = 4
    coord_dim: int = 2
    variance: float = 1.0
    kernel_jitter: float = 5.0e-4
    alpha_init: float = -1.0
    qs_chunk_size: int = 1024
    ks_chunk_size: int = 1024

    @nn.compact
    def __call__(
        self,
        qs: Array,
        ks: Array,
        vs: Array,
        mask: Optional[Array] = None,
        training: bool = False,
        **kwargs,
    ):
        del training
        q_len, k_len = qs.shape[2], ks.shape[2]
        qs_meta = kwargs["qs_s"]
        ks_meta = kwargs["ks_s"]
        if mask is None:
            mask = jnp.ones((qs.shape[0], k_len), dtype=qs.dtype)
        else:
            mask = mask.astype(qs.dtype)

        # The custom VJP uses fixed-size dynamic slices. Pad inside this module
        # so arbitrary location counts can use it without changing the model's
        # external sequence length. Padded keys are excluded by the key mask;
        # padded query outputs are discarded, so their cotangents are zero.
        q_pad = (-q_len) % self.qs_chunk_size
        k_pad = (-k_len) % self.ks_chunk_size
        if q_pad:
            qs = jnp.pad(qs, ((0, 0), (0, 0), (0, q_pad), (0, 0)))
            qs_meta = jnp.pad(
                qs_meta, ((0, 0), (0, q_pad), (0, 0)), mode="edge"
            )
        if k_pad:
            ks = jnp.pad(ks, ((0, 0), (0, 0), (0, k_pad), (0, 0)))
            vs = jnp.pad(vs, ((0, 0), (0, 0), (0, k_pad), (0, 0)))
            ks_meta = jnp.pad(
                ks_meta, ((0, 0), (0, k_pad), (0, 0)), mode="edge"
            )
            mask = jnp.pad(mask, ((0, 0), (0, k_pad)), constant_values=0)
        alpha = self.param(
            "alpha",
            lambda _: jnp.full((self.num_heads,), self.alpha_init, dtype=qs.dtype),
        )
        attention = make_matern12_custom_vjp_attention(
            q_chunk_size=self.qs_chunk_size,
            k_chunk_size=self.ks_chunk_size,
            coord_dim=self.coord_dim,
            variance=self.variance,
            kernel_jitter=self.kernel_jitter,
        )
        out = attention(qs, ks, vs, qs_meta, ks_meta, mask, alpha)
        return out[:, :, :q_len, :], None
