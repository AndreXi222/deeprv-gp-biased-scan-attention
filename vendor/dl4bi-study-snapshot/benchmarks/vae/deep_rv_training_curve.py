"""Run fixed-batch DeepRV training curves for dense and scan backends.

This is a lightweight follow-up to ``deep_rv_backend_smoke.py``.  It trains
for more steps and records a small curve, while keeping the data fixed by
default so the measurement focuses on model/backend stability rather than GP
data generation cost.
"""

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
class CurveRow:
    backend: str
    locations: int
    batch_size: int
    dim: int
    num_blks: int
    step: int
    train_loss: float | None
    train_norm_mse: float
    valid_norm_mse: float
    elapsed_seconds: float
    finite: bool


@dataclass
class SummaryRow:
    backend: str
    locations: int
    batch_size: int
    dim: int
    num_blks: int
    steps: int
    learning_rate: float
    initial_train_norm_mse: float
    final_train_norm_mse: float
    initial_valid_norm_mse: float
    final_valid_norm_mse: float
    final_train_loss: float
    compile_plus_first_step_seconds: float
    warmed_seconds_per_step: float
    finite: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locations", type=int, default=1024)
    parser.add_argument(
        "--backends", nargs="+", choices=["dense", "scan"], default=["dense", "scan"]
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--num-blks", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--qs-chunk-size", type=int, default=1024)
    parser.add_argument("--ks-chunk-size", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
    return parser.parse_args()


def build_model(name: str, args: argparse.Namespace):
    common = {
        "num_blks": args.num_blks,
        "dim": args.dim,
        "s_embed": m.RFFEmbed(num_features=512),
        "head": MLP([args.dim * 4, args.dim, args.dim // 2, 1]),
        "max_locations": args.locations,
    }
    if name == "dense":
        return KernelBiasTransformerDeepRV(**common)
    return KernelBiasScanTransformerDeepRV(
        **common,
        qs_chunk_size=args.qs_chunk_size,
        ks_chunk_size=args.ks_chunk_size,
    )


def build_batch(seed: int, args: argparse.Namespace):
    loader = m.gen_dataloader(
        args.locations,
        {"ls": dist.Uniform(1.0, 50.0)},
        matern_1_2,
        50.0,
        args.batch_size,
        min_train_locs=max(1, args.locations // 2),
    )
    batch = next(loader(random.key(seed)))
    jax.block_until_ready(batch["f"])
    return batch


def create_state(name: str, model, batch: dict, args: argparse.Namespace):
    rng_init = random.key(args.seed + 17)
    variables = model.init({"params": rng_init, "extra": rng_init}, **batch)
    params = variables.pop("params")
    return TrainState.create(
        apply_fn=model.apply,
        params=params,
        kwargs=FrozenDict(variables),
        tx=optax.adam(args.learning_rate),
    )


def norm_mse(rng, state, batch: dict) -> float:
    value = m.valid_step(rng, state, batch)["norm MSE"]
    jax.block_until_ready(value)
    return float(value)


def run_backend(name: str, args: argparse.Namespace) -> tuple[list[CurveRow], SummaryRow]:
    train_batch = build_batch(args.seed, args)
    valid_batch = build_batch(args.seed + 10_000, args)
    model = build_model(name, args)
    state = create_state(name, model, train_batch, args)
    rng = random.key(args.seed + 100)

    curve_rows: list[CurveRow] = []
    step_times: list[float] = []
    last_loss = jnp.asarray(jnp.nan)
    start = perf_counter()

    initial_train = norm_mse(rng, state, train_batch)
    initial_valid = norm_mse(rng, state, valid_batch)
    curve_rows.append(
        CurveRow(
            backend=name,
            locations=args.locations,
            batch_size=args.batch_size,
            dim=args.dim,
            num_blks=args.num_blks,
            step=0,
            train_loss=None,
            train_norm_mse=initial_train,
            valid_norm_mse=initial_valid,
            elapsed_seconds=0.0,
            finite=bool(jnp.isfinite(initial_train) & jnp.isfinite(initial_valid)),
        )
    )

    for step in range(1, args.steps + 1):
        rng, rng_step = random.split(rng)
        step_start = perf_counter()
        state, last_loss = m.masked_deep_rv_train_step(rng_step, state, train_batch)
        jax.block_until_ready(last_loss)
        step_times.append(perf_counter() - step_start)

        should_eval = (
            step == 1 or step == args.steps or step % args.eval_interval == 0
        )
        if should_eval:
            train_mse = norm_mse(rng, state, train_batch)
            valid_mse = norm_mse(rng, state, valid_batch)
            finite = bool(
                jnp.isfinite(last_loss)
                & jnp.isfinite(train_mse)
                & jnp.isfinite(valid_mse)
            )
            curve_rows.append(
                CurveRow(
                    backend=name,
                    locations=args.locations,
                    batch_size=args.batch_size,
                    dim=args.dim,
                    num_blks=args.num_blks,
                    step=step,
                    train_loss=float(last_loss),
                    train_norm_mse=train_mse,
                    valid_norm_mse=valid_mse,
                    elapsed_seconds=perf_counter() - start,
                    finite=finite,
                )
            )

    final = curve_rows[-1]
    compile_first = step_times[0] if step_times else 0.0
    warmed = (
        sum(step_times[1:]) / max(1, len(step_times) - 1)
        if len(step_times) > 1
        else 0.0
    )
    summary = SummaryRow(
        backend=name,
        locations=args.locations,
        batch_size=args.batch_size,
        dim=args.dim,
        num_blks=args.num_blks,
        steps=args.steps,
        learning_rate=args.learning_rate,
        initial_train_norm_mse=initial_train,
        final_train_norm_mse=final.train_norm_mse,
        initial_valid_norm_mse=initial_valid,
        final_valid_norm_mse=final.valid_norm_mse,
        final_train_loss=float(last_loss),
        compile_plus_first_step_seconds=compile_first,
        warmed_seconds_per_step=warmed,
        finite=all(row.finite for row in curve_rows),
    )
    return curve_rows, summary


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    print(f"jax_version={jax.__version__}")
    print(f"default_backend={jax.default_backend()}")
    print(f"devices={jax.devices()}")
    all_curve_rows: list[CurveRow] = []
    summary_rows: list[SummaryRow] = []
    for backend in args.backends:
        print(f"running backend={backend} locations={args.locations}", flush=True)
        curve_rows, summary = run_backend(backend, args)
        all_curve_rows.extend(curve_rows)
        summary_rows.append(summary)
        print(asdict(summary), flush=True)

    curve_dicts = [asdict(row) for row in all_curve_rows]
    summary_dicts = [asdict(row) for row in summary_rows]

    if curve_dicts:
        print("\ncurve")
        print("\t".join(curve_dicts[0]))
        for row in curve_dicts:
            print("\t".join(str(value) for value in row.values()))
    if summary_dicts:
        print("\nsummary")
        print("\t".join(summary_dicts[0]))
        for row in summary_dicts:
            print("\t".join(str(value) for value in row.values()))

    if args.output is not None:
        write_rows(args.output, curve_dicts)
    if args.summary_output is not None:
        write_rows(args.summary_output, summary_dicts)


if __name__ == "__main__":
    main()
