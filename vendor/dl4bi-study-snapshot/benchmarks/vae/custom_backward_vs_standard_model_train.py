"""Compare standard scan and custom-backward scan inside DeepRV training.

This is a model-level fixed-batch benchmark. It runs the same synthetic GP-like
batch through ``KernelBiasScanTransformerDeepRV`` with:

1. the existing standard scan backend; and
2. the custom-backward scan backend.

The aim is to compare preliminary trainability and compile+run time under the
same small setting. It is not a full DeepRV training or inference experiment.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
from jax import random

from dl4bi.core.mlp import MLP
from dl4bi.vae.deep_rv import KernelBiasScanTransformerDeepRV

from benchmarks.vae.custom_backward_model_smoke import (
    block_until_ready,
    make_batch,
    tree_all_finite,
    tree_l2_norm,
)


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
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--report-every", type=int, default=5)
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--csv-output", type=Path, default=None)
    return parser.parse_args()


def build_model(
    args: argparse.Namespace,
    *,
    use_custom_backward: bool,
) -> KernelBiasScanTransformerDeepRV:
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
        use_custom_backward=use_custom_backward,
    )


def sgd_update(params: Any, grads: Any, learning_rate: float) -> Any:
    return jax.tree_util.tree_map(lambda p, g: p - learning_rate * g, params, grads)


def run_backend(
    args: argparse.Namespace,
    batch: dict[str, jax.Array],
    *,
    backend_name: str,
    use_custom_backward: bool,
) -> dict[str, Any]:
    model = build_model(args, use_custom_backward=use_custom_backward)
    rng_init = random.key(args.seed + 1)
    result = {
        "backend": backend_name,
        "use_custom_backward": use_custom_backward,
        "success": False,
        "error": "",
    }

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

        loss_and_grad = jax.jit(jax.value_and_grad(forward_loss))
        history = []
        all_losses_finite = True
        all_grads_finite = True
        start = perf_counter()

        for step in range(args.steps + 1):
            loss, grads = block_until_ready(loss_and_grad(params))
            loss_finite = bool(jnp.isfinite(loss))
            grad_finite = tree_all_finite(grads)
            all_losses_finite = all_losses_finite and loss_finite
            all_grads_finite = all_grads_finite and grad_finite

            if step == 0 or step == args.steps or step % args.report_every == 0:
                history.append(
                    {
                        "backend": backend_name,
                        "step": step,
                        "loss": float(loss),
                        "grad_l2_norm": tree_l2_norm(grads),
                        "loss_finite": loss_finite,
                        "grad_finite": grad_finite,
                    }
                )

            if step < args.steps:
                params = sgd_update(params, grads, args.learning_rate)

        elapsed = perf_counter() - start
        initial_loss = history[0]["loss"]
        final_loss = history[-1]["loss"]
        result.update(
            {
                "history": history,
                "initial_loss": initial_loss,
                "final_loss": final_loss,
                "loss_ratio": final_loss / initial_loss,
                "loss_decreased": final_loss < initial_loss,
                "all_losses_finite": all_losses_finite,
                "all_grads_finite": all_grads_finite,
                "train_compile_plus_run_seconds": elapsed,
                "success": (final_loss < initial_loss)
                and all_losses_finite
                and all_grads_finite,
            }
        )
    except Exception as exc:  # noqa: BLE001 - benchmark records failures.
        result.update(
            {
                "history": [],
                "error": repr(exc),
            }
        )
    return result


def run_comparison(args: argparse.Namespace) -> dict[str, Any]:
    batch = make_batch(args)
    results = [
        run_backend(
            args,
            batch,
            backend_name="standard_scan",
            use_custom_backward=False,
        ),
        run_backend(
            args,
            batch,
            backend_name="custom_backward_scan",
            use_custom_backward=True,
        ),
    ]
    return {
        "locations": args.locations,
        "batch_size": args.batch_size,
        "dim": args.dim,
        "num_blks": args.num_blks,
        "num_heads": args.num_heads,
        "qs_chunk_size": args.qs_chunk_size,
        "ks_chunk_size": args.ks_chunk_size,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "results": results,
    }


def write_outputs(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2))
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.csv_output is not None:
        rows = []
        for result in payload["results"]:
            rows.extend(result.get("history", []))
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        if rows:
            with args.csv_output.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def main() -> None:
    args = parse_args()
    print(f"jax_version={jax.__version__}")
    print(f"default_backend={jax.default_backend()}")
    print(f"devices={jax.devices()}")
    write_outputs(args, run_comparison(args))


if __name__ == "__main__":
    main()
