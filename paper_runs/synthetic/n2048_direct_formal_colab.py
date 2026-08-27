# Paste this COMPLETE file into ONE fresh Google Colab code cell.
#
# DeepRV N=2048 synthetic Dense-vs-Scan DIRECT FORMAL workflow.
#
# Design:
#   - REUSE the exact frozen 300k Dense GP-biased DeepRV checkpoint from N=512.
#   - DO NOT retrain.
#   - Automatically generate one new N=2048 GP-Poisson inference dataset if absent.
#   - Reuse the already-audited all-block Dense->Scan parameter mapping.
#   - SKIP the experimental preflight and smoke phases, as requested.
#   - Run one full formal NUTS chain: 1000 warmup + 2000 retained samples.
#   - Keep every N=2048 output isolated under N2048_Synthetic_Validation_300k.
#
# Run this same cell four times, changing only METHOD / CHAIN_SLOT:
#   dense, 1
#   dense, 2
#   scan,  1
#   scan,  2
#
# IMPORTANT:
#   - The direct-formal patch bypasses only the original preflight/smoke
#     prerequisites. The inference model, priors, fixed NUTS seeds, target
#     acceptance, tree depth, warmup count and retained-sample count are unchanged.
#   - The source ZIP itself is not modified; runtime patches are applied only
#     after the original source manifest has been verified.

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from importlib import metadata
from pathlib import Path

from google.colab import drive, files


# =============================================================================
# USER CONTROLS — CHANGE ONLY METHOD / CHAIN_SLOT BETWEEN FORMAL RUNS
# =============================================================================

# This launcher intentionally SKIPS experimental preflight/smoke phases.
# It automatically creates the N=2048 synthetic dataset once (if missing), then
# launches one full formal NUTS chain: 1000 warmup + 2000 retained samples.

# Must be "dense" or "scan".
METHOD = "dense"

# Run chain slots 1 and 2 for each method, giving four formal runs in total.
CHAIN_SLOT = 1

# Require an A100 runtime. A100 40GB or 80GB are both accepted and recorded.
REQUIRE_A100 = True

# If the N=2048 inference dataset does not yet exist, generate it automatically.
AUTO_GENERATE_DATASET = True

PHASE = "formal"

print(
    "N2048 DIRECT FORMAL PRESET:",
    {
        "method": METHOD,
        "chain_slot": CHAIN_SLOT,
        "auto_generate_dataset": AUTO_GENERATE_DATASET,
    },
)

if METHOD not in {"dense", "scan"}:
    raise ValueError("METHOD must be 'dense' or 'scan'.")

if CHAIN_SLOT not in {1, 2}:
    raise ValueError("CHAIN_SLOT must be 1 or 2.")


# =============================================================================
# PINNED ENVIRONMENT — SAME AS THE COMPLETED N=512 WORKFLOW
# =============================================================================

PINNED_PACKAGES = [
    "jax[cuda12]==0.8.3",
    "numpyro==0.21.0",
    "flax==0.12.6",
    "optax==0.2.8",
    "orbax-checkpoint==0.11.40",
    "numpy==2.4.6",
    "scipy==1.17.1",
    "pandas==2.3.3",
    "matplotlib==3.10.9",
    "arviz==0.23.4",
    "scikit-learn==1.8.0",
    "dl4bi-sps==0.1.2",
    "einops==0.8.2",
    "hydra-core==1.3.2",
    "jraph==0.0.6.dev0",
    "scoringrules==0.10.0",
    "tqdm==4.67.3",
    "wandb==0.27.0",
    "pillow>=11.1,<12",
]

REQUIRED_DISTRIBUTIONS = {
    "jax": "0.8.3",
    "numpyro": "0.21.0",
    "flax": "0.12.6",
    "optax": "0.2.8",
    "orbax-checkpoint": "0.11.40",
    "numpy": "2.4.6",
}


# =============================================================================
# FIXED INPUT / OUTPUT LOCATIONS
# =============================================================================

SOURCE_ARCHIVE_NAME = "REPLACE_WITH_SOURCE_ARCHIVE.zip"
SOURCE_ARCHIVE_SHA256 = (
    "REPLACE_WITH_SOURCE_ARCHIVE_SHA256"
)

# The exact frozen best checkpoint produced by the completed 300k run.
EXPECTED_FROZEN_CHECKPOINT_SHA256 = (
    "REPLACE_WITH_FROZEN_CHECKPOINT_SHA256"
)

# Completed N=512 experiment: READ-ONLY source/checkpoint donor.
BASE_N512_ROOT = Path(
    "/content/REPLACE_WITH_YOUR_N512_STORAGE_ROOT"
)

# New N=2048 experiment: all new files live here.
DRIVE_ROOT = Path(
    "/content/REPLACE_WITH_YOUR_N2048_STORAGE_ROOT"
)
DRIVE_INPUTS = DRIVE_ROOT / "inputs"
OUTPUT_ROOT = DRIVE_ROOT / "results"

# Fresh runtime extraction directory. It is deleted/recreated every launcher run.
PROJECT_ROOT = Path("/content/deeprv_n2048_experiment")


# =============================================================================
# HELPERS
# =============================================================================


def installed_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_sha256(path: Path, expected: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {path.name}: {actual} != {expected}"
        )
    print(f"Verified {path.name}: {actual}")


def safe_extract(archive: Path, destination: Path) -> None:
    destination_resolved = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for item in handle.infolist():
            target = (destination / item.filename).resolve()
            if (
                destination_resolved != target
                and destination_resolved not in target.parents
            ):
                raise RuntimeError(f"Unsafe ZIP member: {item.filename}")
        handle.extractall(destination)


def verify_source_manifest(project: Path) -> int:
    """Verify the ORIGINAL source bundle before applying runtime patches."""
    manifest = project / "SOURCE_MANIFEST.sha256"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    expected_paths = set()
    checked = 0

    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        expected_hash, relative = line.split("  ", 1)
        relative_path = Path(relative)

        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise RuntimeError(f"Unsafe manifest path: {relative}")

        target = project / relative_path
        require_sha256(target, expected_hash)
        expected_paths.add(relative_path.as_posix())
        checked += 1

    actual_paths = {
        path.relative_to(project).as_posix()
        for path in project.rglob("*")
        if path.is_file()
        and path.name != "SOURCE_MANIFEST.sha256"
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    }

    if actual_paths != expected_paths:
        missing = sorted(expected_paths - actual_paths)
        extra = sorted(actual_paths - expected_paths)
        raise RuntimeError(
            f"Source manifest mismatch; missing={missing[:8]}, extra={extra[:8]}"
        )

    print(f"SOURCE_MANIFEST_OK: {checked} files")
    return checked


def mount_drive() -> None:
    my_drive = Path("/content/drive")
    if my_drive.is_dir():
        print("Google Drive is already mounted.")
        return

    errors = []
    for force in (False, True):
        try:
            drive.mount(
                "/content/drive",
                force_remount=force,
                timeout_ms=180000,
            )
            if my_drive.is_dir():
                print("Google Drive mounted successfully.")
                return
            errors.append(f"force_remount={force}: MyDrive missing")
        except Exception as exc:
            errors.append(
                f"force_remount={force}: {type(exc).__name__}: {exc}"
            )

    raise RuntimeError(
        "Google Drive is required. Mount Drive from the Files panel and rerun. "
        f"Attempts: {errors}"
    )


def find_or_upload(name: str) -> Path:
    """Prefer the already-saved N=512 source ZIP; upload only as fallback."""
    candidates = (
        Path("/content") / name,
        DRIVE_INPUTS / name,
        BASE_N512_ROOT / "inputs" / name,
    )

    for candidate in candidates:
        if candidate.is_file():
            print("Using existing input:", candidate)
            return candidate

    print(f"Please upload: {name}")
    uploaded = files.upload()
    for uploaded_name in uploaded:
        if Path(uploaded_name).name == name:
            return Path("/content") / uploaded_name

    raise FileNotFoundError(f"Required upload was not provided: {name}")


def stream_command(command: list[str], cwd: Path, env: dict[str, str]) -> int:
    print("\nRunning:\n", " ".join(command), flush=True)
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    return process.wait()


def get_gpu_name() -> str:
    try:
        print(subprocess.check_output(["nvidia-smi"], text=True))
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
        ).strip()
    except FileNotFoundError as exc:
        raise RuntimeError(
            "No GPU runtime is attached: 'nvidia-smi' is unavailable. "
            "In Colab choose Runtime -> Change runtime type -> GPU -> A100, "
            "then rerun this cell."
        ) from exc


def copy_and_verify_frozen_checkpoint() -> tuple[Path, dict]:
    """Copy the exact completed N=512 best checkpoint into N=2048 results."""
    src_best = BASE_N512_ROOT / "results" / "training" / "best"
    dst_best = OUTPUT_ROOT / "training" / "best"

    src_ckpt = src_best / "checkpoint.msgpack"
    src_identity_path = src_best / "checkpoint_identity.json"

    if not src_ckpt.is_file() or not src_identity_path.is_file():
        raise FileNotFoundError(
            "The completed N=512 best checkpoint is missing. Expected: "
            f"{src_best}"
        )

    src_identity = json.loads(src_identity_path.read_text(encoding="utf-8"))
    src_hash = sha256(src_ckpt)

    if src_hash != EXPECTED_FROZEN_CHECKPOINT_SHA256:
        raise RuntimeError(
            "Unexpected N=512 checkpoint bytes. "
            f"Found {src_hash}, expected {EXPECTED_FROZEN_CHECKPOINT_SHA256}."
        )

    if src_identity.get("checkpoint_sha256") != src_hash:
        raise RuntimeError(
            "N=512 checkpoint_identity.json does not match checkpoint.msgpack."
        )

    if not dst_best.exists():
        dst_best.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_best, dst_best)
        print("COPIED FROZEN 300k CHECKPOINT:")
        print(src_best)
        print("->")
        print(dst_best)
    else:
        dst_ckpt = dst_best / "checkpoint.msgpack"
        dst_identity_path = dst_best / "checkpoint_identity.json"

        if not dst_ckpt.is_file() or not dst_identity_path.is_file():
            raise RuntimeError(
                "Existing N=2048 training/best directory is incomplete. "
                "Move it aside for audit before rerunning."
            )

        dst_identity = json.loads(dst_identity_path.read_text(encoding="utf-8"))
        dst_hash = sha256(dst_ckpt)

        if dst_hash != src_hash:
            raise RuntimeError(
                "Existing N=2048 checkpoint differs from the frozen N=512 checkpoint."
            )

        if dst_identity.get("checkpoint_sha256") != src_hash:
            raise RuntimeError(
                "Existing N=2048 checkpoint identity does not match its bytes."
            )

        print("FROZEN CHECKPOINT ALREADY PRESENT AND VERIFIED:", dst_best)

    # Final byte-level verification after copy/reuse.
    dst_hash = sha256(dst_best / "checkpoint.msgpack")
    if dst_hash != EXPECTED_FROZEN_CHECKPOINT_SHA256:
        raise RuntimeError("Destination checkpoint SHA verification failed.")

    print("FROZEN CHECKPOINT SHA256:", dst_hash)
    return dst_best, src_identity


def patch_runner_for_n2048_direct_formal(runner: Path) -> dict:
    # Apply the audited Dense->Scan mapping and N=2048 direct-formal patches.
    original_sha = sha256(runner)
    text = runner.read_text(encoding="utf-8")

    # PATCH 1: Dense -> Scan bias mapping across ALL Transformer blocks.
    old_mapping = '''            if path[-1] == "s_bias_a"\n            and "BiasedScanAttention_0" in path\n'''
    new_mapping = '''            if path[-1] == "s_bias_a"\n            and any(\n                str(part).startswith("BiasedScanAttention_")\n                for part in path\n            )\n'''
    if old_mapping not in text:
        raise RuntimeError("Dense->Scan mapping anchor not found in original runner.")
    text = text.replace(old_mapping, new_mapping, 1)
    print("PATCH 1 APPLIED: all Scan attention blocks included")

    # PATCH 2: inference size 512 -> 2048. This remains inside the frozen
    # checkpoint's training-size range [512, 2048]; no retraining is performed.
    old_n = "    inference_locations: int = 512"
    new_n = "    inference_locations: int = 2048"
    if text.count(old_n) != 1:
        raise RuntimeError(
            f"Expected one inference_locations=512 anchor, found {text.count(old_n)}."
        )
    text = text.replace(old_n, new_n, 1)
    print("PATCH 2 APPLIED: inference_locations 512 -> 2048")

    # PATCH 3: distinct N=2048 inference dataset filename.
    old_dataset = '"synthetic_n512_dataset.npz"'
    new_dataset = '"synthetic_n2048_dataset.npz"'
    if text.count(old_dataset) != 2:
        raise RuntimeError(
            "Expected exactly two synthetic_n512_dataset.npz references; "
            f"found {text.count(old_dataset)}."
        )
    text = text.replace(old_dataset, new_dataset)
    print("PATCH 3 APPLIED: synthetic_n2048_dataset.npz")

    # PATCH 4: build the model at N=2048 but validate the frozen checkpoint
    # identity against its ORIGINAL inference_locations=512 configuration.
    load_best_start = text.index("def load_best_dense_state(")
    loader_anchor = '''        expected_cfg=cfg,\n        expected_project_root=Path(__file__).resolve().parents[1],\n'''
    loader_index = text.find(loader_anchor, load_best_start)
    if loader_index < 0:
        raise RuntimeError("Frozen-checkpoint loader anchor not found.")
    loader_replacement = '''        expected_cfg=replace(cfg, inference_locations=512),\n        expected_project_root=Path(__file__).resolve().parents[1],\n'''
    text = (
        text[:loader_index]
        + text[loader_index:].replace(loader_anchor, loader_replacement, 1)
    )
    print(
        "PATCH 4 APPLIED: frozen checkpoint identity checked against "
        "original inference_locations=512 config"
    )

    # PATCH 5: DIRECT FORMAL mode. The original workflow requires numerical
    # preflight and a smoke chain before formal NUTS. The user explicitly asked
    # to skip those test phases for N=2048. Only those prerequisite gates are
    # bypassed; the actual model, priors, NUTS seeds/settings and samples remain
    # unchanged.
    nuts_start = text.index("def run_nuts_chain(")
    gate_start = text.index(
        "    preflight = validate_preflight_contract(project_root, output_root)\n",
        nuts_start,
    )
    dataset_anchor = "    dataset = load_dataset(output_root)\n"
    gate_end = text.index(dataset_anchor, gate_start)
    bypass = '''    # N=2048 direct-formal launcher: prerequisite test gates intentionally bypassed.\n    preflight = {\n        "bypassed": True,\n        "reason": "user requested direct N=2048 formal run without preflight/smoke",\n    }\n'''
    text = text[:gate_start] + bypass + text[gate_end:]
    print("PATCH 5 APPLIED: formal preflight/smoke prerequisites bypassed")

    runner.write_text(text, encoding="utf-8")
    patched_sha = sha256(runner)
    patched = runner.read_text(encoding="utf-8")

    # Defensive invariants: training and formal-NUTS settings remain unchanged.
    assert "max_locations: int = 2048" in patched
    assert "min_train_locations: int = 512" in patched
    assert "training_steps: int = 300_000" in patched
    assert "inference_locations: int = 2048" in patched
    assert '"synthetic_n2048_dataset.npz"' in patched
    assert "expected_cfg=replace(cfg, inference_locations=512)" in patched
    assert 'startswith("BiasedScanAttention_")' in patched
    assert "formal_warmup: int = 1_000" in patched
    assert "formal_samples: int = 2_000" in patched
    assert "target_accept: float = 0.90" in patched
    assert "max_tree_depth: int = 10" in patched
    assert "prerequisite test gates intentionally bypassed" in patched

    print("N2048 DIRECT-FORMAL RUNTIME PATCH VERIFICATION: PASS")
    print("Runner SHA before runtime patches:", original_sha)
    print("Runner SHA after runtime patches: ", patched_sha)

    return {
        "runner_sha_before_runtime_patches": original_sha,
        "runner_sha_after_runtime_patches": patched_sha,
        "dense_to_scan_mapping": "all BiasedScanAttention_* blocks",
        "inference_locations": 2048,
        "dataset_filename": "synthetic_n2048_dataset.npz",
        "checkpoint_expected_config_inference_locations": 512,
        "formal_prerequisite_tests_bypassed": True,
        "formal_warmup": 1000,
        "formal_samples": 2000,
        "target_accept": 0.90,
        "max_tree_depth": 10,
    }


# =============================================================================
# INSTALL PINNED ENVIRONMENT
# =============================================================================
# First execution may intentionally kill/restart Python after installation.
# If Colab reconnects, rerun THIS SAME CELL unchanged.

version_state = {
    name: installed_version(name)
    for name in REQUIRED_DISTRIBUTIONS
}

print("Required environment:", REQUIRED_DISTRIBUTIONS)
print("Current environment:", version_state)

if any(
    version_state[name] != expected
    for name, expected in REQUIRED_DISTRIBUTIONS.items()
):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            *PINNED_PACKAGES,
        ],
        check=True,
    )
    print(
        "Pinned environment installed. Restarting Colab Python now. "
        "After reconnect, rerun this SAME cell.",
        flush=True,
    )
    os.kill(os.getpid(), 9)


# =============================================================================
# PREPARE DRIVE / GPU / SOURCE
# =============================================================================

mount_drive()
DRIVE_INPUTS.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# This N=2048 notebook is intentionally fixed to A100 for consistent runs.
gpu_name = get_gpu_name()
if REQUIRE_A100 and "A100" not in gpu_name:
    raise RuntimeError(
        f"This N=2048 workflow is fixed to an A100 runtime; found {gpu_name!r}."
    )

source_archive = find_or_upload(SOURCE_ARCHIVE_NAME)
require_sha256(source_archive, SOURCE_ARCHIVE_SHA256)

# Keep an N=2048-local copy for audit/reproducibility.
drive_copy = DRIVE_INPUTS / SOURCE_ARCHIVE_NAME
if not drive_copy.exists() or sha256(drive_copy) != SOURCE_ARCHIVE_SHA256:
    shutil.copy2(source_archive, drive_copy)
require_sha256(drive_copy, SOURCE_ARCHIVE_SHA256)

# Fresh extraction every run.
if PROJECT_ROOT.exists():
    shutil.rmtree(PROJECT_ROOT)
PROJECT_ROOT.mkdir(parents=True)
safe_extract(source_archive, PROJECT_ROOT)

# Verify ORIGINAL source bundle BEFORE any runtime modification.
source_file_count = verify_source_manifest(PROJECT_ROOT)

runner = PROJECT_ROOT / "experiments" / "n512_synthetic_validation.py"
if not runner.is_file():
    raise FileNotFoundError(runner)

# Reuse the exact completed 300k checkpoint.
frozen_checkpoint_dir, frozen_checkpoint_identity = (
    copy_and_verify_frozen_checkpoint()
)

# Apply the already-audited N=512 runtime hotfixes + N=2048 inference patch.
patch_info = patch_runner_for_n2048_direct_formal(runner)

# Static syntax check AFTER runtime patches.
python_files = [str(path) for path in PROJECT_ROOT.rglob("*.py")]
subprocess.run(
    [sys.executable, "-m", "py_compile", *python_files],
    check=True,
)
print(f"PY_COMPILE_OK: {len(python_files)} Python files")


# =============================================================================
# RUNTIME ENVIRONMENT
# =============================================================================

env = os.environ.copy()
env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
env["PYTHONUNBUFFERED"] = "1"
env["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
env["WANDB_MODE"] = "disabled"

environment_check = [
    sys.executable,
    "-c",
    (
        "import jax, numpyro, flax, optax; "
        "assert jax.__version__ == '0.8.3'; "
        "assert numpyro.__version__ == '0.21.0'; "
        "assert flax.__version__ == '0.12.6'; "
        "assert optax.__version__ == '0.2.8'; "
        "assert jax.default_backend() in {'gpu','cuda'}; "
        "from dl4bi.vae.deep_rv import "
        "KernelBiasTransformerDeepRV, KernelBiasScanTransformerDeepRV; "
        "print('JAX', jax.__version__); "
        "print('NumPyro', numpyro.__version__); "
        "print('Flax', flax.__version__); "
        "print('Optax', optax.__version__); "
        "print('backend', jax.default_backend()); "
        "print('devices', jax.devices())"
    ),
]

subprocess.run(
    environment_check,
    cwd=PROJECT_ROOT,
    env=env,
    check=True,
)


# =============================================================================
# SAVE DIRECT-FORMAL PROVENANCE
# =============================================================================

provenance_root = OUTPUT_ROOT / "provenance"
provenance_root.mkdir(parents=True, exist_ok=True)

patch_provenance = {
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "experiment": "N2048 synthetic Dense-vs-Scan direct formal NUTS",
    "source_archive": SOURCE_ARCHIVE_NAME,
    "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
    "original_source_manifest_verified_before_patch": True,
    "original_source_manifest_file_count": source_file_count,
    "patch_info": patch_info,
    "frozen_checkpoint_source": str(
        BASE_N512_ROOT / "results" / "training" / "best"
    ),
    "frozen_checkpoint_destination": str(frozen_checkpoint_dir),
    "frozen_checkpoint_sha256": EXPECTED_FROZEN_CHECKPOINT_SHA256,
    "checkpoint_identity_modified": False,
    "training_reused": True,
    "retraining_performed": False,
    "training_active_n_range": [512, 2048],
    "inference_n": 2048,
    "scan_chunks": [256, 256],
    "standard_scan_autodiff": True,
    "custom_backward_for_nuts": False,
    "preflight_skipped": True,
    "smoke_skipped": True,
    "user_requested_direct_formal": True,
}

patch_provenance_path = provenance_root / "N2048_DIRECT_FORMAL_PATCHSET.json"
patch_provenance_path.write_text(
    json.dumps(patch_provenance, indent=2),
    encoding="utf-8",
)
print("N2048 provenance saved:", patch_provenance_path)

launch_config = {
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "phase": "formal",
    "method": METHOD,
    "chain_slot": CHAIN_SLOT,
    "gpu": gpu_name,
    "project_root": str(PROJECT_ROOT),
    "output_root": str(OUTPUT_ROOT),
    "frozen_checkpoint_sha256": EXPECTED_FROZEN_CHECKPOINT_SHA256,
    "runner_sha_after_runtime_patches": patch_info[
        "runner_sha_after_runtime_patches"
    ],
    "formal": "1000 warmup + 2000 retained",
    "chain_seed_label": 2301 if CHAIN_SLOT == 1 else 2302,
    "test_phases_skipped": ["preflight", "smoke"],
}
launch_path = OUTPUT_ROOT / "launch_configs" / f"formal_{METHOD}_chain{CHAIN_SLOT}.json"
launch_path.parent.mkdir(parents=True, exist_ok=True)
launch_path.write_text(
    json.dumps(launch_config, indent=2),
    encoding="utf-8",
)
print("Launch config:", launch_path)


# =============================================================================
# ENSURE N=2048 DATASET EXISTS
# =============================================================================

dataset_dir = OUTPUT_ROOT / "inference_dataset"
dataset_path = dataset_dir / "synthetic_n2048_dataset.npz"
dataset_identity_path = dataset_dir / "dataset_identity.json"


def validate_n2048_dataset() -> dict:
    if not dataset_path.is_file() or not dataset_identity_path.is_file():
        raise FileNotFoundError("N=2048 dataset files are missing.")
    identity = json.loads(dataset_identity_path.read_text(encoding="utf-8"))
    if int(identity.get("n", -1)) != 2048:
        raise RuntimeError(f"Dataset n={identity.get('n')}, expected 2048.")
    if abs(float(identity.get("true_lengthscale", -1)) - 20.0) > 1e-12:
        raise RuntimeError("Unexpected true lengthscale in N=2048 dataset.")
    if abs(float(identity.get("true_beta", -1)) - 1.0) > 1e-12:
        raise RuntimeError("Unexpected true beta in N=2048 dataset.")
    actual_hash = sha256(dataset_path)
    if actual_hash != identity.get("dataset_sha256"):
        raise RuntimeError("N=2048 dataset SHA does not match dataset_identity.json.")
    print("N2048 DATASET READY:", dataset_path)
    print("N2048 DATASET SHA256:", actual_hash)
    return identity


if dataset_path.is_file() and dataset_identity_path.is_file():
    dataset_identity = validate_n2048_dataset()
else:
    if not AUTO_GENERATE_DATASET:
        raise FileNotFoundError(
            "N=2048 dataset is absent and AUTO_GENERATE_DATASET=False."
        )
    print(
        "N=2048 dataset not found; generating it now "
        "(data creation only; no preflight/smoke test)."
    )
    generate_command = [
        sys.executable,
        str(runner),
        "generate",
        "--project-root",
        str(PROJECT_ROOT),
        "--output-root",
        str(OUTPUT_ROOT),
    ]
    started = time.perf_counter()
    rc = stream_command(generate_command, PROJECT_ROOT, env)
    elapsed = time.perf_counter() - started
    print(f"Dataset generation return code: {rc}; wall time: {elapsed:.1f} s")
    if rc != 0:
        raise RuntimeError("N=2048 dataset generation failed.")
    dataset_identity = validate_n2048_dataset()


# =============================================================================
# RUN ONE FULL FORMAL NUTS CHAIN DIRECTLY
# =============================================================================

formal_command = [
    sys.executable,
    str(runner),
    "formal",
    "--project-root",
    str(PROJECT_ROOT),
    "--output-root",
    str(OUTPUT_ROOT),
    "--method",
    METHOD,
    "--chain-slot",
    str(CHAIN_SLOT),
]

started = time.perf_counter()
return_code = stream_command(formal_command, PROJECT_ROOT, env)
elapsed = time.perf_counter() - started

print(
    f"\nFormal {METHOD} chain {CHAIN_SLOT} return code: {return_code}; "
    f"wall time: {elapsed:.1f} s"
)
if return_code != 0:
    raise RuntimeError(
        "N=2048 formal chain stopped. Any persistent Drive outputs were preserved."
    )

run_root = OUTPUT_ROOT / "formal" / METHOD / f"chain_{CHAIN_SLOT}"
summary_path = run_root / "RUN_SUMMARY.json"
posterior_path = run_root / "posterior_samples.npz"
extras_path = run_root / "extra_fields.npz"

if not summary_path.is_file():
    raise FileNotFoundError(summary_path)
summary = json.loads(summary_path.read_text(encoding="utf-8"))
if summary.get("status") != "success":
    raise RuntimeError(f"Formal chain summary is not success: {summary.get('status')}")
if int(summary.get("retained_samples", -1)) != 2000:
    raise RuntimeError("Formal chain did not save 2000 retained samples.")
if not posterior_path.is_file() or not extras_path.is_file():
    raise FileNotFoundError("Formal posterior/extra_fields file is missing.")

print("\n" + "=" * 76)
print(f"N=2048 {METHOD.upper()} FORMAL CHAIN {CHAIN_SLOT} COMPLETE")
print("=" * 76)
print(
    json.dumps(
        {
            "status": summary.get("status"),
            "method": summary.get("method"),
            "chain_slot": summary.get("chain_slot"),
            "warmup": summary.get("warmup"),
            "retained_samples": summary.get("retained_samples"),
            "runtime_seconds": summary.get("runtime_seconds"),
            "final_adapted_step_size": summary.get("final_adapted_step_size"),
            "divergences": summary.get("divergences"),
            "mean_acceptance": summary.get("mean_acceptance"),
            "mean_num_steps": summary.get("mean_num_steps"),
            "max_num_steps": summary.get("max_num_steps"),
            "max_tree_depth_saturation_fraction": summary.get(
                "max_tree_depth_saturation_fraction"
            ),
            "all_samples_finite": summary.get("all_samples_finite"),
            "all_potentials_finite": summary.get("all_potentials_finite"),
            "ls_range": summary.get("ls_range"),
            "beta_range": summary.get("beta_range"),
            "z_mean_coordinate_sd": summary.get("z_mean_coordinate_sd"),
            "gpu": gpu_name,
        },
        indent=2,
    )
)
print("Persistent results:", run_root)
print(
    "\nFor the next chain, change only METHOD and/or CHAIN_SLOT "
    "at the top and rerun."
)
