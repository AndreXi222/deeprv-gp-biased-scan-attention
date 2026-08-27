# Paste this COMPLETE file into ONE fresh Google Colab code cell.
#
# DeepRV N=1024 synthetic Dense-vs-Scan statistical validation workflow.
#
# Design:
#   - REUSE the frozen 300k Dense GP-biased DeepRV checkpoint from N=512.
#   - DO NOT retrain.
#   - Generate a new N=1024 GP-Poisson inference dataset.
#   - Apply the already-audited Dense->Scan mapping/preflight hotfixes.
#   - Run Dense and Scan smoke/formal NUTS with the same fixed chain seeds.
#   - Keep every N=1024 output isolated from the completed N=512 experiment.
#
# Recommended order:
#   verify
#   generate
#   preflight
#   smoke  dense chain 1
#   smoke  scan  chain 1
#   formal dense chain 1
#   formal scan  chain 1
#   formal dense chain 2
#   formal scan  chain 2
#
# IMPORTANT:
#   - The original runner's "evaluate" phase expects Exact GP outputs, so this
#     launcher intentionally does NOT call it. Use the Dense+Scan-only evaluation
#     cell after all four formal runs finish.
#   - The source ZIP itself is NOT modified. Runtime patches are applied only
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
# USER CONTROLS — CHANGE ONLY THESE BETWEEN RUNS
# =============================================================================

# Valid values:
#   "verify"
#   "generate"
#   "preflight"
#   "smoke"
#   "formal"
PHASE = "verify"

# Used only for smoke/formal.
# Must be "dense" or "scan".
METHOD = "scan"

# Used only for smoke/formal.
# Smoke: use 1.
# Formal: run both 1 and 2 for each method.
CHAIN_SLOT = 1

# Keep True for the compute runs so all N=1024 results use A100.
REQUIRE_A100 = True

print(
    "N1024 SYNTHETIC WORKFLOW PRESET:",
    {
        "phase": PHASE,
        "method": METHOD,
        "chain_slot": CHAIN_SLOT,
    },
)

VALID_PHASES = {"verify", "generate", "preflight", "smoke", "formal"}
if PHASE not in VALID_PHASES:
    raise ValueError(f"PHASE must be one of {sorted(VALID_PHASES)}, got {PHASE!r}")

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

# New N=1024 experiment: all new files live here.
DRIVE_ROOT = Path(
    "/content/REPLACE_WITH_YOUR_N1024_STORAGE_ROOT"
)
DRIVE_INPUTS = DRIVE_ROOT / "inputs"
OUTPUT_ROOT = DRIVE_ROOT / "results"

# Fresh runtime extraction directory. It is deleted/recreated every launcher run.
PROJECT_ROOT = Path("/content/deeprv_n1024_experiment")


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
    """Copy the exact completed N=512 best checkpoint into N=1024 results."""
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
                "Existing N=1024 training/best directory is incomplete. "
                "Move it aside for audit before rerunning."
            )

        dst_identity = json.loads(dst_identity_path.read_text(encoding="utf-8"))
        dst_hash = sha256(dst_ckpt)

        if dst_hash != src_hash:
            raise RuntimeError(
                "Existing N=1024 checkpoint differs from the frozen N=512 checkpoint."
            )

        if dst_identity.get("checkpoint_sha256") != src_hash:
            raise RuntimeError(
                "Existing N=1024 checkpoint identity does not match its bytes."
            )

        print("FROZEN CHECKPOINT ALREADY PRESENT AND VERIFIED:", dst_best)

    # Final byte-level verification after copy/reuse.
    dst_hash = sha256(dst_best / "checkpoint.msgpack")
    if dst_hash != EXPECTED_FROZEN_CHECKPOINT_SHA256:
        raise RuntimeError("Destination checkpoint SHA verification failed.")

    print("FROZEN CHECKPOINT SHA256:", dst_hash)
    return dst_best, src_identity


def patch_runner_for_n1024(runner: Path) -> dict:
    """Apply audited N=512 hotfixes + N=1024 inference-only runtime patch."""

    original_text = runner.read_text(encoding="utf-8")
    original_sha = sha256(runner)
    text = original_text

    # -------------------------------------------------------------------------
    # HOTFIX 1 — Dense -> Scan bias mapping across ALL Transformer blocks.
    # -------------------------------------------------------------------------
    old_mapping = '''            if path[-1] == "s_bias_a"\n            and "BiasedScanAttention_0" in path\n'''

    new_mapping = '''            if path[-1] == "s_bias_a"\n            and any(\n                str(part).startswith("BiasedScanAttention_")\n                for part in path\n            )\n'''

    if old_mapping not in text:
        raise RuntimeError("HOTFIX 1 anchor not found in original runner.")

    text = text.replace(old_mapping, new_mapping, 1)
    print("HOTFIX 1 APPLIED: all Scan attention blocks included")

    # -------------------------------------------------------------------------
    # HOTFIX 2 — Keep checkpoint-facing WorkflowConfig defaults unchanged,
    # but use the N=512 audit-based acceptance gates locally in run_preflight.
    # -------------------------------------------------------------------------
    preflight_start = text.index("def run_preflight(")
    preflight_end = text.index("\ndef validate_preflight_contract(", preflight_start)
    preflight_block = text[preflight_start:preflight_end]

    preflight_anchor = "    dataset = load_dataset(output_root)\n"
    local_thresholds = '''    # Audit-based acceptance thresholds. These affect only the numerical\n    # preflight gate; the frozen checkpoint configuration remains unchanged.\n    acceptance_output_rel_l2_max = 5.0e-3\n    acceptance_z_grad_rel_l2_max = 1.0e-2\n    acceptance_potential_z_grad_rel_l2_max = 1.0e-2\n\n'''

    if preflight_anchor not in preflight_block:
        raise RuntimeError("HOTFIX 2 insertion anchor not found.")

    preflight_block = preflight_block.replace(
        preflight_anchor,
        local_thresholds + preflight_anchor,
        1,
    )

    preflight_block = preflight_block.replace(
        "cfg.preflight_output_rel_l2_max",
        "acceptance_output_rel_l2_max",
    )
    preflight_block = preflight_block.replace(
        "cfg.preflight_z_grad_rel_l2_max",
        "acceptance_z_grad_rel_l2_max",
    )
    preflight_block = preflight_block.replace(
        "cfg.preflight_potential_z_grad_rel_l2_max",
        "acceptance_potential_z_grad_rel_l2_max",
    )

    thresholds_anchor = '    result["thresholds"] = {\n'
    threshold_revision = '''    result["threshold_revision_basis"] = {\n        "basis": "N512 15-point deterministic robustness audit",\n        "audit_grid": "5 latent seeds x lengthscales {5,20,45}",\n        "relaxed_only": [\n            "output_relative_l2",\n            "z_gradient_relative_l2",\n            "posterior_z_gradient_relative_l2",\n        ],\n        "not_relaxed": [\n            "lengthscale-gradient criteria",\n            "posterior-potential criterion",\n            "posterior-beta-gradient criterion",\n        ],\n    }\n'''

    if thresholds_anchor not in preflight_block:
        raise RuntimeError("HOTFIX 2 thresholds anchor not found.")

    preflight_block = preflight_block.replace(
        thresholds_anchor,
        threshold_revision + thresholds_anchor,
        1,
    )

    text = text[:preflight_start] + preflight_block + text[preflight_end:]
    print("HOTFIX 2 APPLIED: preflight thresholds decoupled from checkpoint")

    # -------------------------------------------------------------------------
    # N1024 PATCH A — Change inference size only.
    # Training range remains exactly [512, 2048].
    # -------------------------------------------------------------------------
    old_n = "    inference_locations: int = 512"
    new_n = "    inference_locations: int = 1024"

    if text.count(old_n) != 1:
        raise RuntimeError(
            f"Expected one inference_locations=512 anchor, found {text.count(old_n)}."
        )

    text = text.replace(old_n, new_n, 1)
    print("N1024 PATCH A APPLIED: inference_locations 512 -> 1024")

    # -------------------------------------------------------------------------
    # N1024 PATCH B — Give the generated dataset a distinct N=1024 filename.
    # -------------------------------------------------------------------------
    old_dataset = '"synthetic_n512_dataset.npz"'
    new_dataset = '"synthetic_n1024_dataset.npz"'

    if text.count(old_dataset) != 2:
        raise RuntimeError(
            "Expected exactly two synthetic_n512_dataset.npz references; "
            f"found {text.count(old_dataset)}."
        )

    text = text.replace(old_dataset, new_dataset)
    print("N1024 PATCH B APPLIED: synthetic_n1024_dataset.npz")

    # -------------------------------------------------------------------------
    # N1024 PATCH C — The checkpoint identity was written under the original
    # inference_locations=512 WorkflowConfig. Sequence length does not change
    # parameter/optimizer shapes, so construct the model at N=1024 but validate
    # the frozen checkpoint metadata against its ORIGINAL config.
    # -------------------------------------------------------------------------
    load_best_start = text.index("def load_best_dense_state(")
    loader_anchor = '''        expected_cfg=cfg,\n        expected_project_root=Path(__file__).resolve().parents[1],\n'''

    loader_index = text.find(loader_anchor, load_best_start)
    if loader_index < 0:
        raise RuntimeError("N1024 checkpoint-loader anchor not found.")

    loader_replacement = '''        expected_cfg=replace(cfg, inference_locations=512),\n        expected_project_root=Path(__file__).resolve().parents[1],\n'''

    text = (
        text[:loader_index]
        + text[loader_index:].replace(loader_anchor, loader_replacement, 1)
    )

    print(
        "N1024 PATCH C APPLIED: frozen checkpoint identity checked against "
        "original inference_locations=512 config"
    )

    # Write patched runtime source.
    runner.write_text(text, encoding="utf-8")
    patched_sha = sha256(runner)

    # -------------------------------------------------------------------------
    # Defensive verification.
    # -------------------------------------------------------------------------
    patched = runner.read_text(encoding="utf-8")

    # Training design MUST stay unchanged.
    assert "max_locations: int = 2048" in patched
    assert "min_train_locations: int = 512" in patched
    assert "training_steps: int = 300_000" in patched

    # N=1024 inference design.
    assert "inference_locations: int = 1024" in patched
    assert '"synthetic_n1024_dataset.npz"' in patched

    # Checkpoint metadata still checked against the original N=512 config.
    assert "expected_cfg=replace(cfg, inference_locations=512)" in patched

    # Dataclass defaults MUST remain the original checkpoint-facing values.
    assert "preflight_output_rel_l2_max: float = 2.0e-3" in patched
    assert "preflight_z_grad_rel_l2_max: float = 5.0e-3" in patched
    assert "preflight_potential_z_grad_rel_l2_max: float = 5.0e-3" in patched

    # Runtime-only preflight gates must be present.
    assert "acceptance_output_rel_l2_max = 5.0e-3" in patched
    assert "acceptance_z_grad_rel_l2_max = 1.0e-2" in patched
    assert "acceptance_potential_z_grad_rel_l2_max = 1.0e-2" in patched

    # Mapping hotfix must be present.
    assert 'startswith("BiasedScanAttention_")' in patched

    print("RUNTIME HOTFIX VERIFICATION: PASS")
    print("N1024 RUNTIME PATCH VERIFICATION: PASS")
    print("Runner SHA before runtime patches:", original_sha)
    print("Runner SHA after runtime patches: ", patched_sha)

    return {
        "runner_sha_before_runtime_patches": original_sha,
        "runner_sha_after_runtime_patches": patched_sha,
        "hotfix_1": "all BiasedScanAttention_* blocks included in bias mapping",
        "hotfix_2": {
            "output_relative_l2_max": 5.0e-3,
            "z_gradient_relative_l2_max": 1.0e-2,
            "posterior_z_gradient_relative_l2_max": 1.0e-2,
            "lengthscale_and_beta_gates_relaxed": False,
        },
        "inference_locations": 1024,
        "dataset_filename": "synthetic_n1024_dataset.npz",
        "checkpoint_expected_config_inference_locations": 512,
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

# This N=1024 notebook is intentionally fixed to A100 for consistent runs.
gpu_name = get_gpu_name()
if REQUIRE_A100 and "A100" not in gpu_name:
    raise RuntimeError(
        f"This N=1024 workflow is fixed to an A100 runtime; found {gpu_name!r}."
    )

source_archive = find_or_upload(SOURCE_ARCHIVE_NAME)
require_sha256(source_archive, SOURCE_ARCHIVE_SHA256)

# Keep an N=1024-local copy for audit/reproducibility.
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

# Apply the already-audited N=512 runtime hotfixes + N=1024 inference patch.
patch_info = patch_runner_for_n1024(runner)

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
# SAVE LAUNCH / PATCH PROVENANCE
# =============================================================================

provenance_root = OUTPUT_ROOT / "provenance"
provenance_root.mkdir(parents=True, exist_ok=True)

patch_provenance = {
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "experiment": "N1024 synthetic Dense-vs-Scan statistical validation",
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
    "inference_n": 1024,
    "scan_chunks": [256, 256],
    "standard_scan_autodiff": True,
    "custom_backward_for_nuts": False,
}

patch_provenance_path = provenance_root / "N1024_RUNTIME_PATCHSET.json"
patch_provenance_path.write_text(
    json.dumps(patch_provenance, indent=2),
    encoding="utf-8",
)
print("N1024 provenance saved:", patch_provenance_path)

workflow_config = {
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "phase": PHASE,
    "method": METHOD,
    "chain_slot": CHAIN_SLOT,
    "source_archive": SOURCE_ARCHIVE_NAME,
    "source_sha256": SOURCE_ARCHIVE_SHA256,
    "gpu": gpu_name,
    "project_root": str(PROJECT_ROOT),
    "output_root": str(OUTPUT_ROOT),
    "frozen_checkpoint_sha256": EXPECTED_FROZEN_CHECKPOINT_SHA256,
    "runner_sha_after_runtime_patches": patch_info[
        "runner_sha_after_runtime_patches"
    ],
    "plan": {
        "pretraining": (
            "reuse frozen 300k Dense GP-biased DeepRV checkpoint from the "
            "completed N=512 workflow; no retraining"
        ),
        "dataset": (
            "N=1024 Matern-1/2 GP-Poisson inference dataset; true ls=20, "
            "beta=1, variance fixed=1; independent from pretraining"
        ),
        "backends": ["dense", "scan"],
        "formal_per_chain": (
            "1000 warmup + 2000 retained; chain slots 1 and 2"
        ),
        "seed_policy": (
            "master synthetic seed 23; fixed NUTS chain seeds 2301 and 2302; "
            "no seed screening"
        ),
        "preflight_policy": (
            "reuse the N=512 audit-based gates; do not relax them in response "
            "to N=1024 results"
        ),
    },
}

launch_suffix = (
    f"{PHASE}_{METHOD}_chain{CHAIN_SLOT}"
    if PHASE in {"smoke", "formal"}
    else PHASE
)
launch_config_path = OUTPUT_ROOT / "launch_configs" / f"{launch_suffix}.json"
launch_config_path.parent.mkdir(parents=True, exist_ok=True)
launch_config_path.write_text(
    json.dumps(workflow_config, indent=2),
    encoding="utf-8",
)
print("Launch config:", launch_config_path)


# =============================================================================
# RUN SELECTED PHASE
# =============================================================================

if PHASE == "verify":
    # Do NOT call the original runner's verify phase after runtime patching,
    # because its verify routine correctly expects the unmodified source bundle.
    # We already verified the original bundle before patching, then py-compiled
    # and runtime-checked the patched source above.
    verify_report = {
        "status": "verified",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "experiment": "N1024 synthetic Dense-vs-Scan statistical validation",
        "gpu": gpu_name,
        "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "source_manifest_verified_before_runtime_patch": True,
        "source_file_count": source_file_count,
        "patched_runner_sha256": patch_info[
            "runner_sha_after_runtime_patches"
        ],
        "frozen_checkpoint_sha256": EXPECTED_FROZEN_CHECKPOINT_SHA256,
        "inference_locations": 1024,
        "training_active_n_range": [512, 2048],
        "retraining": False,
        "allowed_compute_phases": [
            "generate",
            "preflight",
            "smoke",
            "formal",
        ],
    }

    verify_report_path = OUTPUT_ROOT / "N1024_VERIFY_REPORT.json"
    verify_report_path.write_text(
        json.dumps(verify_report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(verify_report, indent=2))
    print("VERIFY_ONLY_COMPLETE: no dataset generation or NUTS was started.")
    print("Next phase: PHASE='generate'.")

else:
    command = [
        sys.executable,
        str(runner),
        PHASE,
        "--project-root",
        str(PROJECT_ROOT),
        "--output-root",
        str(OUTPUT_ROOT),
    ]

    if PHASE in {"smoke", "formal"}:
        command.extend(
            [
                "--method",
                METHOD,
                "--chain-slot",
                str(CHAIN_SLOT),
            ]
        )

    started = time.perf_counter()
    return_code = stream_command(command, PROJECT_ROOT, env)
    elapsed = time.perf_counter() - started

    print(
        f"\nPhase {PHASE!r} return code: {return_code}; "
        f"wall time: {elapsed:.1f} s"
    )

    if return_code != 0:
        raise RuntimeError(
            f"Phase {PHASE!r} stopped. Persistent N=1024 Drive outputs were preserved."
        )

    # Phase-specific post-run checks.
    if PHASE == "generate":
        dataset_path = (
            OUTPUT_ROOT
            / "inference_dataset"
            / "synthetic_n1024_dataset.npz"
        )
        identity_path = (
            OUTPUT_ROOT
            / "inference_dataset"
            / "dataset_identity.json"
        )

        if not dataset_path.is_file() or not identity_path.is_file():
            raise FileNotFoundError(
                "N=1024 dataset generation returned success but expected files are missing."
            )

        dataset_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if int(dataset_identity.get("n", -1)) != 1024:
            raise RuntimeError(
                f"Dataset identity n is {dataset_identity.get('n')}, expected 1024."
            )
        if abs(float(dataset_identity.get("true_lengthscale", -1)) - 20.0) > 1e-12:
            raise RuntimeError("Unexpected true lengthscale in N=1024 dataset identity.")
        if abs(float(dataset_identity.get("true_beta", -1)) - 1.0) > 1e-12:
            raise RuntimeError("Unexpected true beta in N=1024 dataset identity.")
        if sha256(dataset_path) != dataset_identity.get("dataset_sha256"):
            raise RuntimeError("N=1024 dataset SHA does not match dataset identity.")

        print("N1024 DATASET CHECK: PASS")
        print(json.dumps(dataset_identity, indent=2))
        print("Next phase: PHASE='preflight'.")

    elif PHASE == "preflight":
        preflight_path = OUTPUT_ROOT / "preflight" / "dense_scan_preflight.json"
        if not preflight_path.is_file():
            raise FileNotFoundError(preflight_path)

        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
        print("N1024 PREFLIGHT SUMMARY:")
        print(
            json.dumps(
                {
                    "passed": preflight.get("passed"),
                    "output_relative_l2": preflight.get("output_relative_l2"),
                    "z_gradient_relative_l2": preflight.get(
                        "z_gradient_relative_l2"
                    ),
                    "ls_gradient_relative_difference": preflight.get(
                        "ls_gradient_relative_difference"
                    ),
                    "posterior_potential_relative_difference": preflight.get(
                        "posterior_potential_relative_difference"
                    ),
                    "posterior_z_gradient_relative_l2": preflight.get(
                        "posterior_z_gradient_relative_l2"
                    ),
                    "posterior_ls_gradient_relative_difference": preflight.get(
                        "posterior_ls_gradient_relative_difference"
                    ),
                    "posterior_beta_gradient_relative_difference": preflight.get(
                        "posterior_beta_gradient_relative_difference"
                    ),
                    "thresholds": preflight.get("thresholds"),
                    "threshold_revision_basis": preflight.get(
                        "threshold_revision_basis"
                    ),
                },
                indent=2,
            )
        )
        print(
            "STOP HERE and inspect the preflight result before running smoke/formal."
        )

    elif PHASE == "smoke":
        print(
            "Smoke completed. Inspect RUN_SUMMARY.json before starting formal."
        )

    elif PHASE == "formal":
        print(
            "Formal chain completed. Preserve this result; run the remaining "
            "method/chain-slot combinations without overwriting it."
        )

print("DONE. Persistent N=1024 results:", OUTPUT_ROOT)
