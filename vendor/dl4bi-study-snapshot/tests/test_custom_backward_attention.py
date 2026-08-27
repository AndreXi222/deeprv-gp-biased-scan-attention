import jax
import jax.numpy as jnp
from jax import random

from dl4bi.vae.custom_backward_attention import (
    Matern12CustomBackwardScanAttention,
    _score_block,
)


def _metadata(key, batch_size, length, coord_dim, lengthscale):
    coords = random.uniform(key, (batch_size, length, coord_dim))
    ids = jnp.broadcast_to(
        jnp.arange(length, dtype=coords.dtype)[None, :, None],
        (batch_size, length, 1),
    )
    scales = jnp.full((batch_size, length, 1), lengthscale, dtype=coords.dtype)
    return jnp.concatenate([coords, ids, scales], axis=-1)


def _dense_attention(qs, ks, vs, qs_meta, ks_meta, mask, alpha):
    scores, _ = _score_block(
        qs,
        ks,
        qs_meta,
        ks_meta,
        alpha,
        coord_dim=2,
        variance=1.0,
        kernel_jitter=5.0e-4,
    )
    scores = jnp.where(mask[:, None, None, :], scores, -jnp.inf)
    return jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(scores), vs)


def test_custom_backward_padding_matches_dense_output_and_gradients():
    batch_size, heads, q_len, k_len, dim = 1, 2, 7, 11, 4
    q_chunk, k_chunk = 4, 6
    keys = random.split(random.key(47), 7)
    qs = random.normal(keys[0], (batch_size, heads, q_len, dim))
    ks = random.normal(keys[1], (batch_size, heads, k_len, dim))
    vs = random.normal(keys[2], (batch_size, heads, k_len, dim))
    qs_meta = _metadata(keys[3], batch_size, q_len, 2, 2.5)
    ks_meta = _metadata(keys[4], batch_size, k_len, 2, 2.5)
    mask = jnp.asarray([[True, True, True, True, True, True, True, True, False, False, False]])
    cotangent = random.normal(keys[5], (batch_size, heads, q_len, dim))

    module = Matern12CustomBackwardScanAttention(
        num_heads=heads,
        coord_dim=2,
        qs_chunk_size=q_chunk,
        ks_chunk_size=k_chunk,
    )
    variables = module.init(
        keys[6], qs, ks, vs, mask, qs_s=qs_meta, ks_s=ks_meta
    )
    params = variables["params"]

    def custom_loss(p, q, k, v):
        out, _ = module.apply(
            {"params": p}, q, k, v, mask, qs_s=qs_meta, ks_s=ks_meta
        )
        return jnp.sum(out * cotangent)

    def dense_loss(alpha, q, k, v):
        out = _dense_attention(q, k, v, qs_meta, ks_meta, mask, alpha)
        return jnp.sum(out * cotangent)

    custom_out, _ = module.apply(
        variables, qs, ks, vs, mask, qs_s=qs_meta, ks_s=ks_meta
    )
    dense_out = _dense_attention(
        qs, ks, vs, qs_meta, ks_meta, mask, params["alpha"]
    )
    custom_grads = jax.grad(custom_loss, argnums=(0, 1, 2, 3))(
        params, qs, ks, vs
    )
    dense_grads = jax.grad(dense_loss, argnums=(0, 1, 2, 3))(
        params["alpha"], qs, ks, vs
    )

    assert custom_out.shape == (batch_size, heads, q_len, dim)
    assert jnp.allclose(custom_out, dense_out, atol=2.0e-6, rtol=2.0e-6)
    assert jnp.allclose(
        custom_grads[0]["alpha"], dense_grads[0], atol=2.0e-5, rtol=2.0e-5
    )
    for custom_grad, dense_grad in zip(custom_grads[1:], dense_grads[1:]):
        assert jnp.allclose(custom_grad, dense_grad, atol=2.0e-5, rtol=2.0e-5)
