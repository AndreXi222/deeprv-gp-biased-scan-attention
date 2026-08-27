"""Smoke-test dense and scan GP-biased DeepRV backends on synthetic GP data."""

import argparse
import csv
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import optax
from flax.core import FrozenDict
from jax import random
from numpyro import distributions as dist

sys.path.append("benchmarks/vae")

import multi_locations as m  # noqa: E402
from dl4bi.core.mlp import MLP  # noqa: E402
from dl4bi.core.train import TrainState  # noqa: E402
from dl4bi.vae import (  # noqa: E402
    KernelBiasScanTransformerDeepRV,
    KernelBiasTransformerDeepRV,
)
from dl4bi_sps.kernels import matern_1_2  # noqa: E402


@dataclass
class Result:
    backend: str
    locations: int
    batch_size: int
    dim: int
    num_blks: int
    steps: int
    initial_norm_mse: float
    final_norm_mse: float
    compile_plus_first_step_seconds: float
    warmed_seconds_per_step: float
    finite: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locations", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--num-blks", type=int, default=4)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--qs-chunk-size", type=int, default=256)
    parser.add_argument("--ks-chunk-size", type=int, default=256)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def build_models(args: argparse.Namespace):
    common = {
        "num_blks": args.num_blks,
        "dim": args.dim,
        "s_embed": m.RFFEmbed(num_features=512),
        "head": MLP([args.dim * 4, args.dim, args.dim // 2, 1]),
        "max_locations": args.locations,
    }
    return {
        "dense": KernelBiasTransformerDeepRV(**common),
        "scan": KernelBiasScanTransformerDeepRV(
            **common,
            qs_chunk_size=args.qs_chunk_size,
            ks_chunk_size=args.ks_chunk_size,
        ),
    }


def build_batch(args: argparse.Namespace):
    loader = m.gen_dataloader(
        args.locations,
        {"ls": dist.Uniform(1.0, 50.0)},
        matern_1_2,
        50.0,
        args.batch_size,
        min_train_locs=max(1, args.locations // 2),
    )
    return next(loader(random.key(args.seed)))


def run_model(name: str, model, batch: dict, args: argparse.Namespace) -> Result:
    rng_init, rng_step = random.split(random.key(args.seed + 1))
    variables = model.init({"params": rng_init, "extra": rng_init}, **batch)
    params = variables.pop("params")
    state = TrainState.create(
        apply_fn=model.apply,
        params=params,
        kwargs=FrozenDict(variables),
        tx=optax.adam(2.0e-3),
    )
    initial = m.valid_step(rng_step, state, batch)["norm MSE"]
    jax.block_until_ready(initial)

    compile_start = perf_counter()
    rng_i, rng_step = random.split(rng_step)
    state, loss = m.masked_deep_rv_train_step(rng_i, state, batch)
    jax.block_until_ready(loss)
    compile_seconds = perf_counter() - compile_start

    warm_start = perf_counter()
    for _ in range(args.steps - 1):
        rng_i, rng_step = random.split(rng_step)
        state, loss = m.masked_deep_rv_train_step(rng_i, state, batch)
    jax.block_until_ready(loss)
    warm_seconds = perf_counter() - warm_start

    final = m.valid_step(rng_step, state, batch)["norm MSE"]
    jax.block_until_ready(final)
    return Result(
        backend=name,
        locations=args.locations,
        batch_size=args.batch_size,
        dim=args.dim,
        num_blks=args.num_blks,
        steps=args.steps,
        initial_norm_mse=float(initial),
        final_norm_mse=float(final),
        compile_plus_first_step_seconds=compile_seconds,
        warmed_seconds_per_step=warm_seconds / max(1, args.steps - 1),
        finite=bool(jnp.isfinite(final)),
    )


def main() -> None:
    args = parse_args()
    print(f"jax_version={jax.__version__}")
    print(f"default_backend={jax.default_backend()}")
    print(f"devices={jax.devices()}")
    batch = build_batch(args)
    jax.block_until_ready(batch["f"])
    results = [run_model(name, model, batch, args) for name, model in build_models(args).items()]

    rows = [asdict(result) for result in results]
    print("\t".join(rows[0]))
    for row in rows:
        print("\t".join(str(value) for value in row.values()))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
