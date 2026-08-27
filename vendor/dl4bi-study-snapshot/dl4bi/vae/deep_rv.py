from collections.abc import Callable
from typing import Optional, Union

import flax.linen as nn
import jax.numpy as jnp
from jax import Array

from ..core.attention import BiasedScanAttention, MultiHeadAttention
from ..core.bias import Bias
from ..core.mlp import MLP, gMLP, gMLPBlock
from ..core.model_output import VAEOutput
from ..core.transformer import TransformerEncoderBlock
from ..vae.train_utils import cond_as_feats, cond_as_locs
from .custom_backward_attention import Matern12CustomBackwardScanAttention


def init_matern12_kernel_bias_params(
    mod: nn.Module,
    name: str,
    num_heads: int,
    alpha_init: float,
):
    """Initialize per-head scalar weights for Matérn-1/2 kernel bias."""
    a = mod.param(
        f"{name}_a",
        lambda _: jnp.full((num_heads,), alpha_init, dtype=jnp.float32),
    )
    return {"a": a}


def scanned_matern12_kernel_bias(
    qs_meta: Array,
    ks_meta: Array,
    a: Array,
    coord_dim: int,
    variance: float,
    kernel_jitter: float,
):
    """Compute chunked Matérn-1/2 kernel bias from coordinates and lengthscale.

    Metadata layout is `[coords..., location_id, lengthscale]`.
    """
    qs_s, ks_s = qs_meta[..., :coord_dim], ks_meta[..., :coord_dim]
    qs_id, ks_id = qs_meta[..., coord_dim], ks_meta[..., coord_dim]
    ls = qs_meta[..., coord_dim + 1]
    diff = qs_s[:, :, None, :] - ks_s[:, None, :, :]
    dist = jnp.sqrt(jnp.maximum(jnp.sum(diff * diff, axis=-1), 0.0))
    kernel = variance * jnp.exp(-dist / ls[:, :, None])
    same_location = qs_id[:, :, None] == ks_id[:, None, :]
    kernel += kernel_jitter * same_location
    return kernel[:, None, :, :] * a[None, :, None, None]


def build_matern12_kernel_bias(
    num_heads: int = 4,
    alpha_init: float = -1.0,
    coord_dim: int = 2,
    variance: float = 1.0,
    kernel_jitter: float = 5.0e-4,
):
    """Build a scan-compatible Matérn-1/2 kernel attention bias."""
    return Bias(
        init_params=init_matern12_kernel_bias_params,
        init_kwargs={"num_heads": num_heads, "alpha_init": alpha_init},
        bias_func=lambda d, mask, **kwargs: d,
        scanned_bias_func=lambda qs_meta, ks_meta, **kwargs: scanned_matern12_kernel_bias(
            qs_meta,
            ks_meta,
            coord_dim=coord_dim,
            variance=variance,
            kernel_jitter=kernel_jitter,
            **kwargs,
        ),
    )


class DeepRV(nn.Module):
    r"""`DeepRV` learns to emulate samples from a fixed size stochastic process.

    The model learns the function $f_\mathbf{c}:(\mathbf{z})\to\mathbf{T}_{\mathbf{c}}\mathbf{z}$,
    from the latent space to the realizations of the process given conditional hyperparameters $\mathbf{c}$,
    where $\mathbf{L}_{\mathbf{c}}$ is conditioned on the hyperparameters $\mathbf{c}$.

    E.g for a Gaussian Process (GP) with a kernel $\mathcal{K}_\mathbf{c}$, and a fixed spatial structure
    $\mathbf{x}$, the model emulates the GP by learning the following function:
    $\text{Cholesky}(\mathbf{K}_\mathbf{c})\mathbf{z} \approx  \text{DeepRV}(\mathbf{z}, \mathbf{c})$,
    which subsequentially gives us:

    $\mathbf{f}_\mathbf{c}\sim\mathcal{GP}_\mathbf{c}(\cdot,\cdot) \approx \mathbf{\hat{f}}_{\mathbf{c}} =
    \text{DeepRV}(\mathbf{z}, \mathbf{c}), \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$

    The decoder submodule can be any neural network whose output
    size is `num_locations`.

    Args:
        z: latent vector samples. The first dimension is assumed to be the
            batch dimension.
        conditionals: conditional hyperparameters of the process.

    Returns:
        An instance of the `DeepRV` network.
    """

    decoder: nn.Module
    cond_stack_fn: Callable

    @nn.compact
    def __call__(self, z: Array, conditionals: Array, **kwargs):
        r"""Run module forward.

        Args:
            z: latent vector samples.
            conditionals: conditional hyperparameters of the process.

        Returns:
            $\hat{\mathbf{f}}$, an approximation of the stochastic process's realizations.
        """
        return VAEOutput(self.decode(z, conditionals, **kwargs))

    def decode(self, z: Array, conditionals: Array, **kwargs):
        return self.decoder(self.cond_stack_fn(z, conditionals), **kwargs)


# NOTE: Explicit decoder definitions for DeepRV
class gMLPDeepRV(nn.Module):
    num_blks: int = 2
    s_embed: Union[Callable, nn.Module] = lambda s: s
    proj_in: nn.Module = MLP([128, 128], nn.gelu)
    proj_out: nn.Module = MLP([64, 64], nn.gelu)
    attn: Optional[nn.Module] = None
    gate_fn: Union[Callable, nn.Module] = lambda x: x
    embed: nn.Module = MLP([64, 64], nn.gelu)
    head: nn.Module = MLP([128, 1], nn.gelu)

    @nn.compact
    def __call__(self, z: Array, conditionals: Array, s: Array, **kwargs):
        s_embeded = self.s_embed(s)
        batched_s = jnp.repeat(s_embeded[None, ...], z.shape[0], axis=0)
        x = jnp.concat([jnp.atleast_3d(z), batched_s], axis=-1)
        x = cond_as_feats(x, conditionals)
        return VAEOutput(
            gMLP(
                num_blks=self.num_blks,
                embed=self.embed,
                blk=gMLPBlock(self.proj_in, self.proj_out, self.attn, self.gate_fn),
                head=self.head,
            )(x, **kwargs)
        )

    def decode(self, z: Array, conditionals: Array, s: Array, **kwargs):
        return self(z, conditionals, s, **kwargs).f_hat


class MLPDeepRV(nn.Module):
    dims: list[int]

    @nn.compact
    def __call__(self, z: Array, conditionals: Array, **kwargs):
        x = cond_as_locs(z, conditionals)
        return VAEOutput(MLP(self.dims)(x))

    def decode(self, z: Array, conditionals: Array, **kwargs):
        return self(z, conditionals, **kwargs).f_hat


class KernelBiasTransformerDeepRV(nn.Module):
    max_locations: int
    dim: int = 64
    num_blks: int = 2
    s_embed: Union[Callable, nn.Module] = lambda x: x
    head: Union[Callable, nn.Module] = MLP([128, 1], nn.gelu)

    @nn.compact
    def __call__(
        self,
        z: Array,
        conditionals: Array,
        s: Array,
        K: Array,
        mask: Optional[Array] = None,
        **kwargs,
    ):
        (B, L), D, C = z.shape, self.dim, conditionals.shape[0]
        batched_s = jnp.repeat(s[None, ...], z.shape[0], axis=0)
        s_embeded = self.s_embed(batched_s)
        ids = jnp.repeat(jnp.arange(L, dtype=int)[None, :], B, axis=0)
        ids_embed = nn.Embed(self.max_locations, features=(D * 2) - (C + 1))(ids)
        x = jnp.concat([jnp.atleast_3d(z), s_embeded, ids_embed], axis=-1)
        x = cond_as_feats(x, conditionals)
        x = MLP([D * 4, D], nn.gelu)(x)
        for _ in range(self.num_blks):
            kwargs = {"bias": Bias.build_scalar_bias()(jnp.repeat(K[None], B, axis=0))}
            attn = MultiHeadAttention(
                proj_qs=MLP([D * 2]),
                proj_ks=MLP([D * 2]),
                proj_vs=MLP([D * 2]),
                proj_out=MLP([D]),
            )
            ffn = MLP([D * 4, D])
            x, _ = TransformerEncoderBlock(attn=attn, ffn=ffn)(
                x, mask=mask, training=False, **kwargs
            )
        return VAEOutput(self.head(x))

    def decode(self, z: Array, conditionals: Array, **kwargs):
        return self(z, conditionals, **kwargs).f_hat


class StandardTransformerDeepRV(nn.Module):
    """DeepRV Transformer baseline without an additive GP-kernel attention bias."""

    max_locations: int
    dim: int = 64
    num_blks: int = 2
    num_heads: int = 4
    s_embed: Union[Callable, nn.Module] = lambda x: x
    head: Union[Callable, nn.Module] = MLP([128, 1], nn.gelu)

    @nn.compact
    def __call__(
        self,
        z: Array,
        conditionals: Array,
        s: Array,
        K: Optional[Array] = None,
        mask: Optional[Array] = None,
        **kwargs,
    ):
        del K, kwargs
        (B, L), D, C = z.shape, self.dim, conditionals.shape[0]
        batched_s = jnp.repeat(s[None, ...], z.shape[0], axis=0)
        s_embeded = self.s_embed(batched_s)
        ids = jnp.repeat(jnp.arange(L, dtype=int)[None, :], B, axis=0)
        ids_embed = nn.Embed(self.max_locations, features=(D * 2) - (C + 1))(ids)
        x = jnp.concat([jnp.atleast_3d(z), s_embeded, ids_embed], axis=-1)
        x = cond_as_feats(x, conditionals)
        x = MLP([D * 4, D], nn.gelu)(x)
        for _ in range(self.num_blks):
            attn = MultiHeadAttention(
                num_heads=self.num_heads,
                proj_qs=MLP([D * 2]),
                proj_ks=MLP([D * 2]),
                proj_vs=MLP([D * 2]),
                proj_out=MLP([D]),
            )
            ffn = MLP([D * 4, D])
            x, _ = TransformerEncoderBlock(attn=attn, ffn=ffn)(
                x, mask=mask, training=False
            )
        return VAEOutput(self.head(x))

    def decode(self, z: Array, conditionals: Array, **kwargs):
        return self(z, conditionals, **kwargs).f_hat


class KernelBiasScanTransformerDeepRV(nn.Module):
    """Arbitrary-location DeepRV using chunked exact GP-kernel biased attention.

    This variant targets the multi-location Matérn-1/2 setting where
    `conditionals[lengthscale_idx]` is the GP lengthscale. Unlike
    `KernelBiasTransformerDeepRV`, it does not use the full `K` matrix to form
    an additive attention bias; the bias is evaluated from coordinates inside
    `BiasedScanAttention` chunks.
    """

    max_locations: int
    dim: int = 64
    num_blks: int = 2
    num_heads: int = 4
    s_embed: Union[Callable, nn.Module] = lambda x: x
    head: Union[Callable, nn.Module] = MLP([128, 1], nn.gelu)
    lengthscale_idx: int = 0
    variance: float = 1.0
    kernel_jitter: float = 5.0e-4
    bias_alpha_init: float = -1.0
    qs_chunk_size: int = 1024
    ks_chunk_size: int = 1024
    use_custom_backward: bool = False

    @nn.compact
    def __call__(
        self,
        z: Array,
        conditionals: Array,
        s: Array,
        K: Optional[Array] = None,
        mask: Optional[Array] = None,
        **kwargs,
    ):
        del K, kwargs
        (B, L), D, C = z.shape, self.dim, conditionals.shape[0]
        batched_s = jnp.repeat(s[None, ...], z.shape[0], axis=0)
        s_embeded = self.s_embed(batched_s)
        ids = jnp.repeat(jnp.arange(L, dtype=int)[None, :], B, axis=0)
        ids_embed = nn.Embed(self.max_locations, features=(D * 2) - (C + 1))(ids)
        x = jnp.concat([jnp.atleast_3d(z), s_embeded, ids_embed], axis=-1)
        x = cond_as_feats(x, conditionals)
        x = MLP([D * 4, D], nn.gelu)(x)

        lengthscale = jnp.full(
            (B, L, 1),
            conditionals[self.lengthscale_idx],
            dtype=batched_s.dtype,
        )
        bias_meta = jnp.concat(
            [batched_s, ids[..., None].astype(batched_s.dtype), lengthscale],
            axis=-1,
        )
        if not self.use_custom_backward:
            bias = build_matern12_kernel_bias(
                num_heads=self.num_heads,
                alpha_init=self.bias_alpha_init,
                coord_dim=s.shape[-1],
                variance=self.variance,
                kernel_jitter=self.kernel_jitter,
            )
        for _ in range(self.num_blks):
            if self.use_custom_backward:
                attn_backend = Matern12CustomBackwardScanAttention(
                    num_heads=self.num_heads,
                    coord_dim=s.shape[-1],
                    variance=self.variance,
                    kernel_jitter=self.kernel_jitter,
                    alpha_init=self.bias_alpha_init,
                    qs_chunk_size=self.qs_chunk_size,
                    ks_chunk_size=self.ks_chunk_size,
                )
            else:
                attn_backend = BiasedScanAttention(
                    bias={"s": bias},
                    qs_chunk_size=self.qs_chunk_size,
                    ks_chunk_size=self.ks_chunk_size,
                )
            attn = MultiHeadAttention(
                attn=attn_backend,
                num_heads=self.num_heads,
                proj_qs=MLP([D * 2]),
                proj_ks=MLP([D * 2]),
                proj_vs=MLP([D * 2]),
                proj_out=MLP([D]),
            )
            ffn = MLP([D * 4, D])
            x, _ = TransformerEncoderBlock(attn=attn, ffn=ffn)(
                x, mask=mask, training=False, qs_s=bias_meta, ks_s=bias_meta
            )
        return VAEOutput(self.head(x))

    def decode(self, z: Array, conditionals: Array, **kwargs):
        return self(z, conditionals, **kwargs).f_hat


class FixedKernelAttention(nn.Module):
    proj_vs: nn.Module = MLP([64], nn.gelu)

    @nn.compact
    def __call__(self, qs, ks, vs, valid_lens: Optional[Array] = None, **kwargs):
        attn_scores = nn.softmax(kwargs["K"], axis=-1)
        attn_res = jnp.einsum("ij,bjd->bid", attn_scores, self.proj_vs(vs))
        attn_w = self.param("kernel_attn_scale", lambda k: jnp.array(0.1))
        attn_res = attn_w.clip(0.0, 10.0) * attn_res
        return attn_res, attn_scores
