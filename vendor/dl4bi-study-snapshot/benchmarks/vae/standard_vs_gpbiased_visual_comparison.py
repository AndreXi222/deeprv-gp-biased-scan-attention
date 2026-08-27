"""Compare standard Transformer and GP-biased DeepRV variants visually.

This experiment is for learning-task interpretation. It keeps the synthetic GP
batch, model size, optimiser, and training steps fixed, and compares:

1. ``StandardTransformerDeepRV``: standard attention, no GP kernel bias;
2. ``KernelBiasTransformerDeepRV``: dense GP-biased attention;
3. ``KernelBiasScanTransformerDeepRV``: blockwise/scan GP-biased attention.

It saves simulated truth, model predictions, residual maps, predicted-vs-true
scatter plots, training curves, and raw CSV/JSON outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jax import random

from benchmarks.vae.custom_backward_model_smoke import (
    block_until_ready,
    make_batch,
    tree_all_finite,
    tree_l2_norm,
)
from benchmarks.vae.custom_backward_vs_standard_model_train import sgd_update
from dl4bi.core.mlp import MLP
from dl4bi.vae.deep_rv import (
    KernelBiasScanTransformerDeepRV,
    KernelBiasTransformerDeepRV,
    StandardTransformerDeepRV,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locations", type=int, default=4096)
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
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--report-every", type=int, default=20)
    parser.add_argument("--scan-custom-backward", action="store_true")
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["standard_transformer", "dense_gp_biased", "scan_gp_biased"],
        default=["standard_transformer", "dense_gp_biased", "scan_gp_biased"],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/standard_vs_gpbiased_visual_comparison"),
    )
    return parser.parse_args()


def build_model(args: argparse.Namespace, backend: str):
    head = MLP([args.dim * 2, args.dim, 1])
    if backend == "standard_transformer":
        return StandardTransformerDeepRV(
            max_locations=args.locations,
            dim=args.dim,
            num_blks=args.num_blks,
            num_heads=args.num_heads,
            head=head,
        )
    if backend == "dense_gp_biased":
        return KernelBiasTransformerDeepRV(
            max_locations=args.locations,
            dim=args.dim,
            num_blks=args.num_blks,
            head=head,
        )
    if backend == "scan_gp_biased":
        return KernelBiasScanTransformerDeepRV(
            max_locations=args.locations,
            dim=args.dim,
            num_blks=args.num_blks,
            num_heads=args.num_heads,
            head=head,
            lengthscale_idx=0,
            variance=args.variance,
            kernel_jitter=args.kernel_jitter,
            bias_alpha_init=-1.0,
            qs_chunk_size=args.qs_chunk_size,
            ks_chunk_size=args.ks_chunk_size,
            use_custom_backward=args.scan_custom_backward,
        )
    raise ValueError(f"Unknown backend: {backend}")


def mse_on_mask(pred: jax.Array, truth: jax.Array, mask: jax.Array) -> jax.Array:
    diff = (pred - truth) * mask
    return jnp.sum(diff * diff) / jnp.sum(mask)


def train_backend(
    args: argparse.Namespace,
    batch: dict[str, jax.Array],
    backend: str,
) -> dict[str, Any]:
    model = build_model(args, backend)
    rng_init = random.key(args.seed + 1)
    variables = model.init(
        {"params": rng_init, "extra": rng_init},
        batch["z"],
        batch["conditionals"],
        batch["s"],
        K=batch["K"],
        mask=batch["mask"],
    )
    params = variables["params"]

    def forward_pred(p: Any) -> jax.Array:
        out = model.apply(
            {"params": p},
            batch["z"],
            batch["conditionals"],
            batch["s"],
            K=batch["K"],
            mask=batch["mask"],
        )
        return out.f_hat.squeeze(-1)

    def forward_loss(p: Any) -> jax.Array:
        return mse_on_mask(forward_pred(p), batch["f"], batch["mask"])

    loss_and_grad = jax.jit(jax.value_and_grad(forward_loss))
    pred_jit = jax.jit(forward_pred)
    history: list[dict[str, Any]] = []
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
                    "backend": backend,
                    "step": step,
                    "loss": float(loss),
                    "grad_l2_norm": tree_l2_norm(grads),
                    "loss_finite": loss_finite,
                    "grad_finite": grad_finite,
                }
            )

        if step < args.steps:
            params = sgd_update(params, grads, args.learning_rate)

    pred = block_until_ready(pred_jit(params))
    elapsed = perf_counter() - start
    truth = np.asarray(batch["f"][0])
    pred_np = np.asarray(pred[0])
    residual = pred_np - truth
    corr = float(np.corrcoef(truth, pred_np)[0, 1])
    truth_std = float(np.std(truth))
    pred_std = float(np.std(pred_np))
    initial_loss = history[0]["loss"]
    final_loss = history[-1]["loss"]
    return {
        "backend": backend,
        "history": history,
        "prediction": pred_np,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_ratio": final_loss / initial_loss,
        "corr_pred_truth": corr,
        "truth_std": truth_std,
        "prediction_std": pred_std,
        "prediction_std_ratio": pred_std / truth_std if truth_std else np.nan,
        "residual_std": float(np.std(residual)),
        "loss_decreased": final_loss < initial_loss,
        "all_losses_finite": all_losses_finite,
        "all_grads_finite": all_grads_finite,
        "train_compile_plus_run_seconds": elapsed,
        "error": "",
        "success": bool(
            (final_loss < initial_loss) and all_losses_finite and all_grads_finite
        ),
    }


def display_name(backend: str) -> str:
    return {
        "standard_transformer": "standard Transformer\n(no GP bias)",
        "dense_gp_biased": "dense GP-biased\nDeepRV",
        "scan_gp_biased": "scan GP-biased\nDeepRV",
    }.get(backend, backend.replace("_", " "))


def scatter_field(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    title: str,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "viridis",
) -> None:
    sc = ax.scatter(
        x,
        y,
        c=values,
        s=9,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.0,
    )
    ax.set_title(title)
    ax.set_xlabel("spatial x")
    ax.set_ylabel("spatial y")
    ax.set_aspect("equal", adjustable="box")
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)


def plot_visual_comparison(
    prediction_df: pd.DataFrame,
    summary_rows: list[dict[str, Any]],
    path: Path,
) -> None:
    if prediction_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(0.05, 0.8, "No backend produced predictions.", fontsize=14)
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        return

    available = set(prediction_df["backend"].unique())
    backends = [row["backend"] for row in summary_rows if row["backend"] in available]
    first = prediction_df[prediction_df["backend"] == backends[0]]
    x = first["x"].to_numpy()
    y = first["y"].to_numpy()
    truth = first["truth"].to_numpy()
    pred_cols = {
        backend: prediction_df[prediction_df["backend"] == backend][
            "prediction"
        ].to_numpy()
        for backend in backends
    }
    residuals = {backend: pred_cols[backend] - truth for backend in backends}
    all_field_values = np.concatenate([truth, *pred_cols.values()])
    field_vmin = float(np.percentile(all_field_values, 1.0))
    field_vmax = float(np.percentile(all_field_values, 99.0))
    resid_abs = max(float(np.max(np.abs(resid))) for resid in residuals.values())

    fig, axes = plt.subplots(1 + len(backends), 3, figsize=(15, 4.5 * (1 + len(backends))))
    scatter_field(
        axes[0, 0],
        x,
        y,
        truth,
        "Simulated GP truth: f(s)",
        vmin=field_vmin,
        vmax=field_vmax,
    )
    axes[0, 1].hist(truth, bins=50, color="#4c72b0", alpha=0.85)
    axes[0, 1].set_title("Truth value distribution")
    axes[0, 1].set_xlabel("f(s)")
    axes[0, 1].set_ylabel("count")
    axes[0, 2].axis("off")
    axes[0, 2].text(
        0.0,
        0.9,
        "Same synthetic GP realisation for all models.\n"
        "Standard Transformer removes the GP kernel-bias term.\n"
        "Dense and scan DeepRV keep the GP-biased attention target.",
        va="top",
        fontsize=12,
    )

    for row_idx, backend in enumerate(backends, start=1):
        summary = next(row for row in summary_rows if row["backend"] == backend)
        pred = pred_cols[backend]
        resid = residuals[backend]
        label = display_name(backend)
        scatter_field(
            axes[row_idx, 0],
            x,
            y,
            pred,
            f"Prediction: {label}\nMSE={summary['final_loss']:.4g}, corr={summary['corr_pred_truth']:.3f}",
            vmin=field_vmin,
            vmax=field_vmax,
        )
        scatter_field(
            axes[row_idx, 1],
            x,
            y,
            resid,
            f"Residual: prediction - truth\n{label}",
            vmin=-resid_abs,
            vmax=resid_abs,
            cmap="coolwarm",
        )
        axes[row_idx, 2].scatter(truth, pred, s=6, alpha=0.45)
        lo = min(float(truth.min()), float(pred.min()))
        hi = max(float(truth.max()), float(pred.max()))
        axes[row_idx, 2].plot([lo, hi], [lo, hi], color="black", linestyle="--", lw=1)
        axes[row_idx, 2].set_title(f"Predicted vs true\n{label}")
        axes[row_idx, 2].set_xlabel("truth f(s)")
        axes[row_idx, 2].set_ylabel("prediction")
        axes[row_idx, 2].grid(alpha=0.3)

    fig.suptitle("Standard Transformer vs GP-biased DeepRV visual comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_training_history(history: pd.DataFrame, path: Path, locations: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    if history.empty:
        for ax in axes:
            ax.axis("off")
            ax.text(0.05, 0.8, "No successful training history.", fontsize=13)
    else:
        for backend, g in history.groupby("backend"):
            label = display_name(backend).replace("\n", " ")
            axes[0].plot(g["step"], g["loss"], marker="o", label=label)
            axes[1].plot(g["step"], g["grad_l2_norm"], marker="o", label=label)
    axes[0].set_title("Fixed-batch reconstruction loss")
    axes[0].set_xlabel("training step")
    axes[0].set_ylabel("MSE loss")
    axes[1].set_title("Gradient norm")
    axes[1].set_xlabel("training step")
    axes[1].set_ylabel("L2 norm")
    for ax in axes:
        ax.grid(alpha=0.3)
        if not history.empty:
            ax.legend()
    fig.suptitle(f"Training curves for visual comparison task (N={locations})")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    print(f"jax_version={jax.__version__}")
    print(f"default_backend={jax.default_backend()}")
    print(f"devices={jax.devices()}")
    print(
        "running standard-vs-GP-biased visual comparison: "
        f"N={args.locations}, backends={args.backends}, steps={args.steps}"
    )

    batch = make_batch(args)
    results = []
    for backend in args.backends:
        print(f"\nRunning backend={backend}")
        try:
            results.append(train_backend(args, batch, backend))
        except Exception as exc:  # Keep the rest of the benchmark usable.
            print(f"Backend failed: {backend}: {exc!r}")
            results.append(
                {
                    "backend": backend,
                    "history": [],
                    "prediction": None,
                    "initial_loss": np.nan,
                    "final_loss": np.nan,
                    "loss_ratio": np.nan,
                    "corr_pred_truth": np.nan,
                    "truth_std": np.nan,
                    "prediction_std": np.nan,
                    "prediction_std_ratio": np.nan,
                    "residual_std": np.nan,
                    "loss_decreased": False,
                    "all_losses_finite": False,
                    "all_grads_finite": False,
                    "train_compile_plus_run_seconds": np.nan,
                    "success": False,
                    "error": repr(exc),
                }
            )
    s = np.asarray(batch["s"])
    truth = np.asarray(batch["f"][0])
    mask = np.asarray(batch["mask"][0]).astype(bool)

    prediction_rows: list[dict[str, Any]] = []
    for result in results:
        pred = result["prediction"]
        if pred is None:
            continue
        residual = pred - truth
        for i in range(args.locations):
            if not mask[i]:
                continue
            prediction_rows.append(
                {
                    "backend": result["backend"],
                    "location_index": i,
                    "x": float(s[i, 0]),
                    "y": float(s[i, 1]),
                    "truth": float(truth[i]),
                    "prediction": float(pred[i]),
                    "residual": float(residual[i]),
                }
            )

    history_rows = [row for result in results for row in result["history"]]
    summary_rows = [
        {
            key: result[key]
            for key in [
                "backend",
                "initial_loss",
                "final_loss",
                "loss_ratio",
                "corr_pred_truth",
                "truth_std",
                "prediction_std",
                "prediction_std_ratio",
                "residual_std",
                "loss_decreased",
                "all_losses_finite",
                "all_grads_finite",
                "train_compile_plus_run_seconds",
                "success",
                "error",
            ]
        }
        | {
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
        }
        for result in results
    ]

    pred_df = pd.DataFrame(prediction_rows)
    hist_df = pd.DataFrame(history_rows)
    summary_df = pd.DataFrame(summary_rows)

    pred_csv = out / f"standard_vs_gpbiased_N{args.locations}_predictions.csv"
    hist_csv = out / f"standard_vs_gpbiased_N{args.locations}_history.csv"
    summary_csv = out / f"standard_vs_gpbiased_N{args.locations}_summary.csv"
    summary_json = out / f"standard_vs_gpbiased_N{args.locations}_summary.json"
    main_png = out / f"standard_vs_gpbiased_N{args.locations}_visual_comparison.png"
    history_png = out / f"standard_vs_gpbiased_N{args.locations}_training_history.png"

    pred_df.to_csv(pred_csv, index=False)
    hist_df.to_csv(hist_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    summary_json.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    plot_visual_comparison(pred_df, summary_rows, main_png)
    plot_training_history(hist_df, history_png, args.locations)

    readme = out / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Standard Transformer vs GP-biased DeepRV visual comparison",
                "",
                "Purpose: compare a standard Transformer baseline against dense and",
                "scan GP-biased DeepRV on the same synthetic GP reconstruction task.",
                "",
                "Interpretation boundary: this is a fixed-batch visual reconstruction",
                "diagnostic, not full posterior inference, HMC, real-data validation,",
                "or a multi-seed generalisation result.",
                "",
                "Files:",
                f"- `{main_png.name}`",
                f"- `{history_png.name}`",
                f"- `{pred_csv.name}`",
                f"- `{hist_csv.name}`",
                f"- `{summary_csv.name}`",
                f"- `{summary_json.name}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print("\nSummary:")
    print(summary_df)
    print("\nSaved outputs:")
    for path in [main_png, history_png, pred_csv, hist_csv, summary_csv, summary_json, readme]:
        print(path)


if __name__ == "__main__":
    main()
