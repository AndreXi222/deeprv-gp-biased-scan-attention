"""Whole-model memory benchmark for dense vs scan GP-biased DeepRV.

The parent process launches a fresh worker for each backend/location setting.
This avoids comparing backends inside one JAX process, where compilation caches
and allocator state can hide the real peak-memory boundary.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


MIB = 1024**2
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["dense_gp_biased", "scan_gp_biased"],
        default=["dense_gp_biased", "scan_gp_biased"],
    )
    parser.add_argument("--locations", nargs="+", type=int, default=[512, 1024])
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
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument(
        "--batch-mode",
        choices=["full_gp", "capacity"],
        default="full_gp",
        help=(
            "full_gp reproduces the original Cholesky-generated GP batch. "
            "capacity avoids a full target covariance/Cholesky; only the dense "
            "backend materialises the kernel matrix required by its attention."
        ),
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--scan-custom-backward", action="store_true")
    parser.add_argument("--sample-interval", type=float, default=0.05)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--nvidia-smi", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--plot-output", type=Path, default=None)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument(
        "--backend",
        choices=["dense_gp_biased", "scan_gp_biased"],
        default=None,
    )
    parser.add_argument("--location", type=int, default=None)
    return parser.parse_args()


def process_memory_mib(pid: int) -> dict[str, float | None]:
    """Return current and peak working-set/RSS memory for a process."""
    if os.name == "nt":
        return windows_process_memory_mib(pid)
    return procfs_process_memory_mib(pid)


def windows_process_memory_mib(pid: int) -> dict[str, float | None]:
    """Query process memory on Windows via psapi."""

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    process_query_information = 0x0400
    process_vm_read = 0x0010
    handle = ctypes.windll.kernel32.OpenProcess(
        process_query_information | process_vm_read,
        False,
        pid,
    )
    if not handle:
        return {"rss_mib": None, "peak_rss_mib": None}
    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            handle,
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            return {"rss_mib": None, "peak_rss_mib": None}
        return {
            "rss_mib": counters.WorkingSetSize / MIB,
            "peak_rss_mib": counters.PeakWorkingSetSize / MIB,
        }
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


def procfs_process_memory_mib(pid: int) -> dict[str, float | None]:
    """Query process RSS on Linux through /proc."""
    status = Path(f"/proc/{pid}/status")
    if not status.exists():
        return {"rss_mib": None, "peak_rss_mib": None}
    rss_kib = None
    peak_kib = None
    for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("VmRSS:"):
            rss_kib = float(line.split()[1])
        elif line.startswith("VmHWM:"):
            peak_kib = float(line.split()[1])
    return {
        "rss_mib": None if rss_kib is None else rss_kib / 1024.0,
        "peak_rss_mib": None if peak_kib is None else peak_kib / 1024.0,
    }


def current_process_memory_mib() -> dict[str, float | None]:
    return process_memory_mib(os.getpid())


def find_nvidia_smi(path: Path | None) -> str | None:
    if path is not None and path.exists():
        return str(path)
    candidates = [
        "/usr/lib/wsl/lib/nvidia-smi",
        "nvidia-smi",
        r"C:\Windows\System32\nvidia-smi.exe",
    ]
    for candidate in candidates:
        try:
            subprocess.run(
                [
                    candidate,
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return candidate
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def sample_gpu_memory_mib(nvidia_smi: str | None) -> int | None:
    if nvidia_smi is None:
        return None
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    first = proc.stdout.strip().splitlines()[0]
    return int(first.strip())


def sample_gpu_total_mib(nvidia_smi: str | None) -> int | None:
    if nvidia_smi is None:
        return None
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    first = proc.stdout.strip().splitlines()[0]
    return int(first.strip())


def theoretical_memory(args: argparse.Namespace) -> dict[str, float]:
    n = args.location if args.worker else 0
    q = min(args.qs_chunk_size, n)
    k = min(args.ks_chunk_size, n)
    return {
        "batch_k_mib": n * n * 4 / MIB,
        "dense_gp_bias_mib": args.batch_size * args.num_heads * n * n * 4 / MIB,
        "one_scan_gp_bias_block_mib": args.batch_size * args.num_heads * q * k * 4 / MIB,
    }


def read_jax_memory_stats() -> dict[str, int | None]:
    import jax

    try:
        stats = jax.devices()[0].memory_stats()
    except Exception:  # noqa: BLE001 - backend-dependent diagnostics.
        return {
            "jax_bytes_in_use": None,
            "jax_peak_bytes_in_use": None,
            "jax_bytes_limit": None,
        }
    if stats is None:
        return {
            "jax_bytes_in_use": None,
            "jax_peak_bytes_in_use": None,
            "jax_bytes_limit": None,
        }
    return {
        "jax_bytes_in_use": stats.get("bytes_in_use"),
        "jax_peak_bytes_in_use": stats.get("peak_bytes_in_use"),
        "jax_bytes_limit": stats.get("bytes_limit"),
    }


def snapshot(stage: str) -> dict[str, Any]:
    rss = current_process_memory_mib()
    jax_stats = read_jax_memory_stats()
    return {"stage": stage, **rss, **jax_stats}


def build_model(args: argparse.Namespace):
    from dl4bi.core.mlp import MLP
    from dl4bi.vae.deep_rv import (
        KernelBiasScanTransformerDeepRV,
        KernelBiasTransformerDeepRV,
    )

    if args.backend == "dense_gp_biased":
        if args.num_heads != 4:
            raise ValueError(
                "KernelBiasTransformerDeepRV currently uses the default 4 heads; "
                "--num-heads must be 4 for a fair dense comparison."
            )
        return KernelBiasTransformerDeepRV(
            max_locations=args.location,
            dim=args.dim,
            num_blks=args.num_blks,
            head=MLP([args.dim * 2, args.dim, 1]),
        )
    if args.backend == "scan_gp_biased":
        return KernelBiasScanTransformerDeepRV(
            max_locations=args.location,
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
            use_custom_backward=args.scan_custom_backward,
        )
    raise ValueError(f"Unknown backend: {args.backend}")


def make_capacity_batch(args: argparse.Namespace) -> dict[str, Any]:
    """Build O(N)-sized shared inputs for a backend-capacity benchmark.

    The target is deliberately generated without an N x N covariance matrix so
    that scan capacity is not limited by benchmark-data construction.  Dense
    attention still receives the complete Matérn kernel it requires, whereas
    scan attention evaluates that kernel locally from coordinates.
    """
    import jax.numpy as jnp
    from jax import random

    rng = random.key(args.seed)
    rng_s, rng_z = random.split(rng)
    s = random.uniform(
        rng_s,
        (args.location, args.coord_dim),
        minval=0.0,
        maxval=50.0,
        dtype=jnp.float32,
    )
    z = random.normal(
        rng_z,
        (args.batch_size, args.location),
        dtype=jnp.float32,
    )
    x = s[:, 0]
    y = s[:, 1] if args.coord_dim > 1 else jnp.zeros_like(x)
    base = jnp.sin(x / 6.0) + 0.6 * jnp.cos(y / 7.0) + 0.25 * jnp.sin((x + y) / 5.0)
    f = base[None, :] + 0.1 * z
    f = (f - jnp.mean(f, axis=1, keepdims=True)) / (
        jnp.std(f, axis=1, keepdims=True) + 1.0e-6
    )

    kernel = None
    if args.backend == "dense_gp_biased":
        diff = s[:, None, :] - s[None, :, :]
        dist = jnp.sqrt(jnp.maximum(jnp.sum(diff * diff, axis=-1), 0.0))
        kernel = args.variance * jnp.exp(-dist / args.lengthscale)
        kernel += args.kernel_jitter * jnp.eye(args.location, dtype=s.dtype)

    return {
        "z": z,
        "conditionals": jnp.asarray([args.lengthscale], dtype=jnp.float32),
        "s": s,
        "K": kernel,
        "mask": jnp.ones((args.batch_size, args.location), dtype=bool),
        "f": f,
    }


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    if args.backend is None or args.location is None:
        raise ValueError("--worker requires --backend and --location")
    args.locations = args.location

    import jax
    import jax.numpy as jnp
    import optax
    from jax import random

    from benchmarks.vae.custom_backward_model_smoke import (
        block_until_ready,
        make_batch,
    )

    jax.config.update("jax_default_matmul_precision", "highest")
    if args.require_gpu and jax.default_backend() not in {"gpu", "cuda"}:
        raise RuntimeError(
            f"GPU benchmark requested, but JAX backend is {jax.default_backend()!r}."
        )
    memory_snapshots: list[dict[str, Any]] = [snapshot("start")]

    batch = make_batch(args) if args.batch_mode == "full_gp" else make_capacity_batch(args)
    block_until_ready(batch)
    memory_snapshots.append(snapshot("after_batch"))

    model = build_model(args)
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
    block_until_ready(params)
    memory_snapshots.append(snapshot("after_model_init"))

    if args.optimizer == "adam":
        optimizer = optax.adam(args.learning_rate)
    else:
        optimizer = optax.sgd(args.learning_rate)
    opt_state = optimizer.init(params)
    block_until_ready(opt_state)
    memory_snapshots.append(snapshot("after_optimizer_init"))

    def forward_loss(p: Any) -> jax.Array:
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

    def train_step(p: Any, state: Any):
        loss, grads = jax.value_and_grad(forward_loss)(p)
        grad_leaves = [
            leaf
            for leaf in jax.tree_util.tree_leaves(grads)
            if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.number)
        ]
        grad_sq = sum(jnp.sum(jnp.square(leaf)) for leaf in grad_leaves)
        grad_finite = jnp.asarray(True)
        for leaf in grad_leaves:
            grad_finite = grad_finite & jnp.all(jnp.isfinite(leaf))
        updates, next_state = optimizer.update(grads, state, p)
        next_params = optax.apply_updates(p, updates)
        return next_params, next_state, loss, jnp.sqrt(grad_sq), grad_finite

    train_step_jit = jax.jit(train_step)
    first_loss = None
    final_loss = None
    final_grad_norm = None
    all_finite = True
    step_times: list[float] = []
    train_start = time.perf_counter()
    for step in range(args.steps):
        step_start = time.perf_counter()
        params, opt_state, loss, grad_norm, grad_finite = block_until_ready(
            train_step_jit(params, opt_state)
        )
        step_times.append(time.perf_counter() - step_start)
        loss_value = float(loss)
        first_loss = loss_value if first_loss is None else first_loss
        final_loss = loss_value
        final_grad_norm = float(grad_norm)
        all_finite = all_finite and bool(jnp.isfinite(loss) & grad_finite)
        if step == 0:
            memory_snapshots.append(snapshot("after_first_train_step"))

    memory_snapshots.append(snapshot("after_final_train_step"))
    train_seconds = time.perf_counter() - train_start
    process_peak = current_process_memory_mib()
    return {
        "backend": args.backend,
        "scan_custom_backward": args.scan_custom_backward
        if args.backend == "scan_gp_biased"
        else None,
        "locations": args.location,
        "batch_mode": args.batch_mode,
        "batch_size": args.batch_size,
        "dim": args.dim,
        "num_blks": args.num_blks,
        "num_heads": args.num_heads,
        "qs_chunk_size": args.qs_chunk_size
        if args.backend == "scan_gp_biased"
        else None,
        "ks_chunk_size": args.ks_chunk_size
        if args.backend == "scan_gp_biased"
        else None,
        "steps": args.steps,
        "optimizer": args.optimizer,
        "learning_rate": args.learning_rate,
        "jax_backend": jax.default_backend(),
        "device_kind": jax.devices()[0].device_kind,
        "first_loss": first_loss,
        "final_loss": final_loss,
        "final_grad_l2_norm": final_grad_norm,
        "all_finite": all_finite,
        "train_seconds": train_seconds,
        "first_step_seconds": step_times[0] if step_times else None,
        "warmed_seconds_per_step": (
            sum(step_times[1:]) / max(1, len(step_times) - 1)
            if len(step_times) > 1
            else None
        ),
        **theoretical_memory(args),
        "worker_final_rss_mib": process_peak["rss_mib"],
        "worker_peak_rss_mib": process_peak["peak_rss_mib"],
        **read_jax_memory_stats(),
        "memory_snapshots": memory_snapshots,
    }


def worker_command(args: argparse.Namespace, backend: str, location: int) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--backend",
        backend,
        "--location",
        str(location),
        "--batch-size",
        str(args.batch_size),
        "--dim",
        str(args.dim),
        "--num-blks",
        str(args.num_blks),
        "--num-heads",
        str(args.num_heads),
        "--coord-dim",
        str(args.coord_dim),
        "--lengthscale",
        str(args.lengthscale),
        "--variance",
        str(args.variance),
        "--kernel-jitter",
        str(args.kernel_jitter),
        "--qs-chunk-size",
        str(args.qs_chunk_size),
        "--ks-chunk-size",
        str(args.ks_chunk_size),
        "--seed",
        str(args.seed),
        "--steps",
        str(args.steps),
        "--learning-rate",
        str(args.learning_rate),
        "--optimizer",
        args.optimizer,
        "--batch-mode",
        args.batch_mode,
    ]
    if args.require_gpu:
        cmd.append("--require-gpu")
    if args.scan_custom_backward:
        cmd.append("--scan-custom-backward")
    return cmd


def run_isolated(args: argparse.Namespace, backend: str, location: int) -> dict[str, Any]:
    nvidia_smi = find_nvidia_smi(args.nvidia_smi)
    gpu_baseline_mib = sample_gpu_memory_mib(nvidia_smi)
    gpu_total_mib = sample_gpu_total_mib(nvidia_smi)
    gpu_peak_mib = gpu_baseline_mib
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    start = time.perf_counter()
    proc = subprocess.Popen(
        worker_command(args, backend, location),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    process_first_rss = None
    process_peak_rss = None
    process_peak_hwm = None
    timed_out = False
    while proc.poll() is None:
        if time.perf_counter() - start > args.timeout_seconds:
            timed_out = True
            proc.kill()
            break
        proc_mem = process_memory_mib(proc.pid)
        rss = proc_mem["rss_mib"]
        hwm = proc_mem["peak_rss_mib"]
        if rss is not None:
            process_first_rss = rss if process_first_rss is None else process_first_rss
            process_peak_rss = rss if process_peak_rss is None else max(process_peak_rss, rss)
        if hwm is not None:
            process_peak_hwm = hwm if process_peak_hwm is None else max(process_peak_hwm, hwm)
        sample = sample_gpu_memory_mib(nvidia_smi)
        if sample is not None:
            gpu_peak_mib = sample if gpu_peak_mib is None else max(gpu_peak_mib, sample)
        time.sleep(args.sample_interval)

    stdout, stderr = proc.communicate()
    elapsed = time.perf_counter() - start
    result: dict[str, Any] = {
        "backend": backend,
        "locations": location,
        "success": proc.returncode == 0 and not timed_out,
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "process_elapsed_seconds": elapsed,
        "parent_sampled_first_rss_mib": process_first_rss,
        "parent_sampled_peak_rss_mib": process_peak_rss,
        "parent_sampled_peak_hwm_mib": process_peak_hwm,
        "parent_sampled_rss_delta_mib": None
        if process_first_rss is None or process_peak_rss is None
        else process_peak_rss - process_first_rss,
        "nvidia_smi_baseline_mib": gpu_baseline_mib,
        "nvidia_smi_peak_mib": gpu_peak_mib,
        "gpu_total_mib": gpu_total_mib,
        "nvidia_smi_delta_mib": None
        if gpu_baseline_mib is None or gpu_peak_mib is None
        else gpu_peak_mib - gpu_baseline_mib,
        "stdout": stdout,
        "stderr": stderr,
    }
    if result["success"]:
        try:
            worker_payload = json.loads(stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            result["success"] = False
            result["parse_error"] = "worker stdout did not end with JSON"
        else:
            result.update(worker_payload)
    else:
        result["error_tail"] = "\n".join((stderr or stdout).splitlines()[-40:])
    if result["success"]:
        result["failure_class"] = "success"
    elif timed_out:
        result["failure_class"] = "timeout"
    else:
        failure_text = f"{stdout}\n{stderr}".lower()
        oom_markers = (
            "resource_exhausted",
            "out of memory",
            "cuda_error_out_of_memory",
            "failed to allocate",
        )
        result["failure_class"] = (
            "oom" if any(marker in failure_text for marker in oom_markers) else "error"
        )
    return result


def printable_row(result: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "backend",
        "repeat_index",
        "scan_custom_backward",
        "locations",
        "batch_mode",
        "success",
        "failure_class",
        "timed_out",
        "jax_backend",
        "device_kind",
        "optimizer",
        "steps",
        "dim",
        "num_blks",
        "num_heads",
        "qs_chunk_size",
        "ks_chunk_size",
        "first_loss",
        "final_loss",
        "final_grad_l2_norm",
        "all_finite",
        "train_seconds",
        "first_step_seconds",
        "warmed_seconds_per_step",
        "process_elapsed_seconds",
        "parent_sampled_first_rss_mib",
        "parent_sampled_peak_rss_mib",
        "parent_sampled_peak_hwm_mib",
        "parent_sampled_rss_delta_mib",
        "worker_final_rss_mib",
        "worker_peak_rss_mib",
        "nvidia_smi_baseline_mib",
        "nvidia_smi_peak_mib",
        "gpu_total_mib",
        "nvidia_smi_delta_mib",
        "jax_bytes_in_use",
        "jax_peak_bytes_in_use",
        "jax_bytes_limit",
        "batch_k_mib",
        "dense_gp_bias_mib",
        "one_scan_gp_bias_block_mib",
        "returncode",
        "error_tail",
        "parse_error",
    ]
    return {key: result.get(key) for key in keys}


def write_results(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    rows = [printable_row(result) for result in results]
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.plot_output is not None:
        write_plot(args.plot_output, rows)


def write_plot(path: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = {
        "dense_gp_biased": "dense",
        "scan_gp_biased": "scan",
    }
    colours = {
        "dense_gp_biased": "#355f8d",
        "scan_gp_biased": "#e07a2d",
    }
    numeric_columns = [
        "locations",
        "nvidia_smi_peak_mib",
        "nvidia_smi_delta_mib",
        "gpu_total_mib",
        "jax_peak_bytes_in_use",
        "warmed_seconds_per_step",
    ]
    for column in numeric_columns:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        else:
            frame[column] = float("nan")

    if frame["success"].dtype == object:
        frame["success_bool"] = (
            frame["success"].astype(str).str.lower().map({"true": True, "false": False})
        ).fillna(False)
    else:
        frame["success_bool"] = frame["success"].fillna(False).astype(bool)
    frame["success_numeric"] = frame["success_bool"].astype(float)
    frame["jax_peak_mib"] = frame["jax_peak_bytes_in_use"] / MIB

    successful = frame["success_bool"]
    for column in [
        "nvidia_smi_peak_mib",
        "nvidia_smi_delta_mib",
        "jax_peak_mib",
        "warmed_seconds_per_step",
    ]:
        frame.loc[~successful, column] = float("nan")

    summary = frame.groupby(["backend", "locations"], as_index=False).agg(
        runs=("success_numeric", "size"),
        successes=("success_numeric", "sum"),
        success_rate=("success_numeric", "mean"),
        sampled_peak_mib=("nvidia_smi_peak_mib", "median"),
        sampled_delta_mib=("nvidia_smi_delta_mib", "median"),
        jax_peak_mib=("jax_peak_mib", "median"),
        warmed_seconds=("warmed_seconds_per_step", "median"),
        gpu_total_mib=("gpu_total_mib", "median"),
    )
    failures = (
        frame.loc[~frame["success_bool"]]
        .groupby(["backend", "locations"])["failure_class"]
        .agg(lambda values: ", ".join(sorted(set(str(value) for value in values))))
        .rename("failure")
        .reset_index()
    )
    summary = summary.merge(failures, how="left", on=["backend", "locations"])
    summary["failure"] = summary["failure"].fillna("")
    summary["successes"] = summary["successes"].astype(int)
    summary["runs"] = summary["runs"].astype(int)
    summary_path = path.with_name(f"{path.stem}_summary.csv")
    summary.to_csv(summary_path, index=False)

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    backend_order = [
        backend for backend in ["dense_gp_biased", "scan_gp_biased"]
        if backend in set(summary["backend"])
    ]
    backend_y = {backend: len(backend_order) - index - 1 for index, backend in enumerate(backend_order)}

    for backend in backend_order:
        group = summary.loc[summary["backend"] == backend].sort_values("locations")
        label = labels.get(backend, backend)
        colour = colours.get(backend)
        y_value = backend_y[backend]
        axes[0].plot(
            group["locations"],
            [y_value] * len(group),
            color=colour,
            linewidth=1.3,
            alpha=0.35,
        )
        for _, row in group.iterrows():
            if row["success_rate"] == 1.0:
                marker, marker_colour, marker_size = "o", colour, 75
            elif row["success_rate"] == 0.0:
                marker, marker_colour, marker_size = "X", "#b23a48", 90
            else:
                marker, marker_colour, marker_size = "D", "#d49a00", 75
            axes[0].scatter(
                row["locations"],
                y_value,
                marker=marker,
                s=marker_size,
                color=marker_colour,
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
            status = f"{int(row['successes'])}/{int(row['runs'])}"
            if row["failure"]:
                status = f"{status} {row['failure']}"
            axes[0].annotate(
                status,
                (row["locations"], y_value),
                xytext=(0, 10 if y_value else -16),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#333333",
            )

        axes[1].plot(
            group["locations"],
            group["sampled_peak_mib"],
            marker="o",
            linewidth=2,
            color=colour,
            label=label,
        )
        axes[2].plot(
            group["locations"],
            group["warmed_seconds"],
            marker="o",
            linewidth=2,
            color=colour,
            label=label,
        )

    axes[0].set_title("Full training-step feasibility")
    axes[0].set_yticks([backend_y[backend] for backend in backend_order])
    axes[0].set_yticklabels([labels.get(backend, backend) for backend in backend_order])
    axes[0].set_ylim(-0.55, max(backend_y.values(), default=0) + 0.55)
    axes[0].text(
        0.01,
        0.02,
        "circle: all runs passed   diamond: partial   cross: failed/OOM",
        transform=axes[0].transAxes,
        fontsize=8,
        color="#555555",
    )

    axes[1].set_title("Absolute sampled GPU peak")
    axes[1].set_ylabel("MiB reported by nvidia-smi")
    gpu_totals = summary["gpu_total_mib"].dropna()
    if not gpu_totals.empty:
        gpu_total = float(gpu_totals.median())
        axes[1].axhline(
            gpu_total,
            color="#777777",
            linestyle="--",
            linewidth=1.2,
            label=f"GPU capacity ({gpu_total:.0f} MiB)",
        )

    axes[2].set_title("Warmed full training-step time")
    axes[2].set_ylabel("seconds per step")
    positive_times = summary["warmed_seconds"].dropna()
    positive_times = positive_times.loc[positive_times > 0]
    if not positive_times.empty and positive_times.max() / positive_times.min() > 20:
        axes[2].set_yscale("log")
        axes[2].set_ylabel("seconds per step (log scale)")
    axes[2].text(
        0.01,
        0.02,
        "single-run timing; use repeated runs for throughput claims",
        transform=axes[2].transAxes,
        fontsize=8,
        color="#555555",
    )
    for axis in axes:
        axis.set_xlabel("N spatial locations")
        axis.grid(alpha=0.25)
    axes[1].legend(frameon=False)
    axes[2].legend(frameon=False)

    device_names = [str(value) for value in frame["device_kind"].dropna().unique()]
    device = device_names[0] if len(device_names) == 1 else "one GPU"
    dim = frame["dim"].dropna().iloc[0] if "dim" in frame and frame["dim"].notna().any() else "?"
    heads = (
        frame["num_heads"].dropna().iloc[0]
        if "num_heads" in frame and frame["num_heads"].notna().any()
        else "?"
    )
    blocks = (
        frame["num_blks"].dropna().iloc[0]
        if "num_blks" in frame and frame["num_blks"].notna().any()
        else "?"
    )
    def compact_number(value: Any) -> Any:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return value
        return int(number) if number.is_integer() else number

    fig.suptitle(
        "DeepRV whole-model capacity boundary\n"
        f"{device}; model dimension={compact_number(dim)}, "
        f"heads={compact_number(heads)}, Transformer blocks={compact_number(blocks)}",
        fontsize=14,
        fontweight="semibold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    table_path = path.with_name(f"{path.stem}_table.png")
    write_summary_table(table_path, summary, labels)


def write_summary_table(
    path: Path,
    summary: Any,
    labels: dict[str, str],
) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    table_frame = summary.copy().sort_values(["locations", "backend"])
    display_rows = []
    for _, row in table_frame.iterrows():
        status = f"{int(row['successes'])}/{int(row['runs'])} passed"
        if row["failure"]:
            status += f" ({row['failure']})"
        display_rows.append(
            [
                labels.get(row["backend"], row["backend"]),
                f"{int(row['locations']):,}",
                status,
                "" if pd.isna(row["sampled_peak_mib"]) else f"{row['sampled_peak_mib']:.0f}",
                "" if pd.isna(row["sampled_delta_mib"]) else f"{row['sampled_delta_mib']:.0f}",
                "" if pd.isna(row["jax_peak_mib"]) else f"{row['jax_peak_mib']:.1f}",
                "" if pd.isna(row["warmed_seconds"]) else f"{row['warmed_seconds']:.4f}",
            ]
        )

    columns = [
        "Backend",
        "N",
        "Status",
        "GPU peak\n(MiB)",
        "GPU increase\n(MiB)",
        "JAX peak\n(MiB)",
        "Warmed step\n(s)",
    ]
    height = max(2.6, 0.42 * len(display_rows) + 1.5)
    fig, axis = plt.subplots(figsize=(12.5, height))
    axis.axis("off")
    table = axis.table(
        cellText=display_rows,
        colLabels=columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.12, 0.08, 0.23, 0.13, 0.14, 0.13, 0.14],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.45)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#d7d7d7")
        if row_index == 0:
            cell.set_facecolor("#23395d")
            cell.set_text_props(color="white", fontweight="bold")
        elif row_index % 2 == 0:
            cell.set_facecolor("#f4f6f8")
        if row_index > 0 and column_index == 2:
            cell.set_facecolor(
                "#e6f4ea" if "passed" in display_rows[row_index - 1][2]
                and "(" not in display_rows[row_index - 1][2]
                else "#fce8e6"
            )
    axis.set_title(
        "DeepRV dense versus scan capacity benchmark",
        fontsize=14,
        fontweight="semibold",
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_parent(args: argparse.Namespace) -> None:
    results = []
    for repeat_index in range(args.repeats):
        for location in args.locations:
            for backend in args.backends:
                print(
                    f"running repeat={repeat_index + 1}/{args.repeats} "
                    f"backend={backend} locations={location}",
                    flush=True,
                )
                result = run_isolated(args, backend, location)
                result["repeat_index"] = repeat_index
                results.append(result)
                row = printable_row(result)
                print("\t".join(str(row[key]) for key in row), flush=True)

    rows = [printable_row(result) for result in results]
    print("\nsummary")
    print("\t".join(rows[0]))
    for row in rows:
        print("\t".join(str(value) for value in row.values()))
    write_results(args, results)


def main() -> None:
    args = parse_args()
    if args.worker:
        print(json.dumps(run_worker(args)), flush=True)
    else:
        run_parent(args)


if __name__ == "__main__":
    main()
