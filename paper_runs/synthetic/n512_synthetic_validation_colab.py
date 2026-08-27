# Paste this complete file into ONE fresh Google Colab code cell.
#
# DeepRV N=512 synthetic statistical validation workflow:
#   - truncated 300k arbitrary-location dense GP-biased pretraining;
#   - fresh GP draws, active N in [512, 2048];
#   - independent N=512 GP-Poisson inference data;
#   - Exact GP, Dense DeepRV and Standard Scan DeepRV NUTS;
#   - same numerical checkpoint for Dense and Scan;
#   - chain-aware diagnostics and posterior predictive evaluation.
#
# The default PHASE is "verify" and DOES NOT start training or NUTS.
# Change only the USER CONTROLS section between runs.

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
# USER CONTROLS
# =============================================================================
# Valid phases, in recommended order:
#   verify
#   resume_test
#   benchmark
#   pretrain
#   generate
#   preflight
#   smoke       (set METHOD; CHAIN_SLOT=1 is enough)
#   formal      (run METHOD x CHAIN_SLOT separately: 3 methods x 2 chains)
#   evaluate
#   package
PHASE = "verify"

# Used only for smoke/formal: "exact", "dense", or "scan".
METHOD = "scan"

# Used only for smoke/formal. Formal requires both 1 and 2 for each method.
CHAIN_SLOT = 1

# The benchmark/pretrain workflow estimates the 300k runtime. If the estimate
# exceeds 30 hours, pretraining pauses unless this is True.
FORCE_CONTINUE = False

# Training and NUTS are intended for an A100 40 GB Colab runtime.
REQUIRE_A100 = True

print(
    "N512 SYNTHETIC WORKFLOW PRESET:",
    {
        "phase": PHASE,
        "method": METHOD,
        "chain_slot": CHAIN_SLOT,
        "force_continue": FORCE_CONTINUE,
    },
)


# =============================================================================
# PINNED ENVIRONMENT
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

SOURCE_ARCHIVE_NAME = "REPLACE_WITH_SOURCE_ARCHIVE.zip"
SOURCE_ARCHIVE_SHA256 = "REPLACE_WITH_SOURCE_ARCHIVE_SHA256"

PROJECT_ROOT = Path("/content/deeprv_n512_experiment")
DRIVE_ROOT = Path("/content/REPLACE_WITH_YOUR_N512_STORAGE_ROOT")
DRIVE_INPUTS = DRIVE_ROOT / "inputs"
OUTPUT_ROOT = DRIVE_ROOT / "results"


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
        raise RuntimeError(f"SHA-256 mismatch for {path.name}: {actual} != {expected}")
    print(f"Verified {path.name}: {actual}")


def safe_extract(archive: Path, destination: Path) -> None:
    destination_resolved = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for item in handle.infolist():
            target = (destination / item.filename).resolve()
            if destination_resolved != target and destination_resolved not in target.parents:
                raise RuntimeError(f"Unsafe ZIP member: {item.filename}")
        handle.extractall(destination)


def verify_source_manifest(project: Path) -> int:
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
            drive.mount("/content/drive", force_remount=force, timeout_ms=180000)
            if my_drive.is_dir():
                print("Google Drive mounted successfully.")
                return
            errors.append(f"force_remount={force}: MyDrive missing")
        except Exception as exc:
            errors.append(f"force_remount={force}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "Google Drive is required for resumable training and chain outputs. "
        "Mount Drive from the Files panel and rerun this cell. "
        f"Attempts: {errors}"
    )


def find_or_upload(name: str) -> Path:
    for candidate in (Path("/content") / name, DRIVE_INPUTS / name):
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


# Install before importing JAX/NumPyro. The first execution intentionally
# restarts the Python process. Rerun this SAME cell after Colab reconnects.
version_state = {name: installed_version(name) for name in REQUIRED_DISTRIBUTIONS}
print("Required environment:", REQUIRED_DISTRIBUTIONS)
print("Current environment:", version_state)
if any(version_state[name] != expected for name, expected in REQUIRED_DISTRIBUTIONS.items()):
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *PINNED_PACKAGES],
        check=True,
    )
    print("Pinned environment installed. Restarting Colab Python now.", flush=True)
    os.kill(os.getpid(), 9)


# =============================================================================
# PREPARE DRIVE, GPU, SOURCE
# =============================================================================
mount_drive()
DRIVE_INPUTS.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

print(subprocess.check_output(["nvidia-smi"], text=True))
gpu_name = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
).strip()
compute_phases = {"benchmark", "pretrain", "generate", "preflight", "smoke", "formal", "evaluate"}
if REQUIRE_A100 and PHASE in compute_phases and "A100" not in gpu_name:
    raise RuntimeError(f"This compute phase is fixed to a Colab A100; found {gpu_name!r}.")

source_archive = find_or_upload(SOURCE_ARCHIVE_NAME)
require_sha256(source_archive, SOURCE_ARCHIVE_SHA256)
drive_copy = DRIVE_INPUTS / source_archive.name
if not drive_copy.exists() or sha256(drive_copy) != sha256(source_archive):
    shutil.copy2(source_archive, drive_copy)

if PROJECT_ROOT.exists():
    shutil.rmtree(PROJECT_ROOT)
PROJECT_ROOT.mkdir(parents=True)
safe_extract(source_archive, PROJECT_ROOT)
verify_source_manifest(PROJECT_ROOT)

runner = PROJECT_ROOT / "experiments" / "n512_synthetic_validation.py"
resume_runner = PROJECT_ROOT / "colab_tools" / "resume_regression.py"
if not runner.is_file() or not resume_runner.is_file():
    raise FileNotFoundError(
        f"Source archive incomplete: runner={runner.is_file()}, resume={resume_runner.is_file()}"
    )

# Static syntax verification before any long phase.
python_files = [str(path) for path in PROJECT_ROOT.rglob("*.py")]
subprocess.run([sys.executable, "-m", "py_compile", *python_files], check=True)
print(f"PY_COMPILE_OK: {len(python_files)} Python files")

env = os.environ.copy()
env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
env["PYTHONUNBUFFERED"] = "1"
env["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
env["WANDB_MODE"] = "disabled"

# Import/runtime check in a short-lived process.
environment_check = [
    sys.executable,
    "-c",
    (
        "import jax, numpyro, flax, optax; "
        "assert jax.__version__ == '0.8.3'; "
        "assert numpyro.__version__ == '0.21.0'; assert jax.default_backend() in {'gpu','cuda'}; "
        "from dl4bi.vae.deep_rv import "
        "KernelBiasTransformerDeepRV, KernelBiasScanTransformerDeepRV; "
        "print('JAX', jax.__version__); "
        "print('NumPyro', numpyro.__version__); "
        "print('backend', jax.default_backend()); "
        "print('devices', jax.devices())"
    ),
]
subprocess.run(environment_check, cwd=PROJECT_ROOT, env=env, check=True)

workflow_config = {
    "phase": PHASE,
    "method": METHOD,
    "chain_slot": CHAIN_SLOT,
    "force_continue": FORCE_CONTINUE,
    "source_archive": source_archive.name,
    "source_sha256": sha256(source_archive),
    "gpu": gpu_name,
    "project_root": str(PROJECT_ROOT),
    "output_root": str(OUTPUT_ROOT),
    "plan": {
        "pretraining": "dense GP-biased DeepRV, max 300k steps, best checkpoint by fixed validation MSE",
        "dataset": "independent N=512 Matern-1/2 GP-Poisson, true ls=20, beta=1, variance fixed=1",
        "backends": ["exact", "dense", "scan"],
        "formal_per_chain": "1000 warmup + 2000 retained; chain slots 1 and 2",
        "seed_policy": "master pretraining/data seed 23; fixed chain seeds 2301 and 2302; no seed screening",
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
    json.dumps(workflow_config, indent=2), encoding="utf-8"
)
print("Launch config:", launch_config_path)


# =============================================================================
# RUN SELECTED PHASE
# =============================================================================
if PHASE == "resume_test":
    command = [
        sys.executable,
        str(resume_runner),
        "controller",
        "--project-root",
        str(PROJECT_ROOT),
        "--output-root",
        str(OUTPUT_ROOT / "provenance"),
    ]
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
        command.extend(["--method", METHOD, "--chain-slot", str(CHAIN_SLOT)])
    if PHASE == "pretrain" and FORCE_CONTINUE:
        command.append("--force-continue")

started = time.perf_counter()
return_code = stream_command(command, PROJECT_ROOT, env)
elapsed = time.perf_counter() - started
print(f"\nPhase {PHASE!r} return code: {return_code}; wall time: {elapsed:.1f} s")
if return_code != 0:
    raise RuntimeError(
        f"Phase {PHASE!r} stopped. Persistent Drive outputs were preserved."
    )

if PHASE == "package":
    final_zip = OUTPUT_ROOT / "DeepRV_N512_Synthetic_Validation_Results.zip"
    if not final_zip.is_file():
        raise FileNotFoundError(final_zip)
    print("Final ZIP SHA-256:", sha256(final_zip))
    files.download(str(final_zip))

print("DONE. Persistent results:", OUTPUT_ROOT)
