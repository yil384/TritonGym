"""Environment identity and evidence-file helpers shared by diagnostic tools."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess

import torch

from benchmark.taskpacks import core


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_identity():
    """Commit and dirty flag of the checkout; unknown values stay ``None``."""
    def run(*args):
        try:
            completed = subprocess.run(["git", "-C", str(core.REPO_ROOT), *args], capture_output=True,
                                       text=True, timeout=30, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return completed.stdout.strip() if completed.returncode == 0 else None
    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "tracked_changes": None if status is None else bool(status)}


def _driver_version():
    """Query the NVIDIA driver version only; never launches GPU work."""
    try:
        completed = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    versions = sorted({line.strip() for line in completed.stdout.splitlines() if line.strip()})
    return versions[0] if completed.returncode == 0 and len(versions) == 1 else (versions or None)


def physical_device_identity(props):
    """UUID and PCI location of the visible device; ``None`` when the runtime does not expose them."""
    uuid = getattr(props, "uuid", None)
    bus = [getattr(props, name, None) for name in ("pci_domain_id", "pci_bus_id", "pci_device_id")]
    return {"gpu_uuid": None if uuid is None else str(uuid),
            "gpu_pci_bus_id": None if None in bus else "{:04x}:{:02x}:{:02x}".format(*bus)}


def environment(cuda_available):
    """Runtime facts. Device facts are read only when CUDA is available."""
    result = {"python": platform.python_version(), "torch": str(torch.__version__),
              "cuda_runtime": torch.version.cuda, "cuda_available": bool(cuda_available),
              # Device selection is by CUDA_VISIBLE_DEVICES only; ordinal 0 of
              # the visible set is used. The value is a device list, not a secret.
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        result["triton"] = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        result["triton"] = None
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        result.update(gpu=props.name, compute_capability=[props.major, props.minor],
                      gpu_memory_bytes=props.total_memory, driver_version=_driver_version(),
                      **physical_device_identity(props))
    return result


def write_json(path, value):
    """Atomic JSON write; NaN/Infinity are rejected rather than serialized."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def fresh_output_dir(path):
    """Return ``(path, None)`` for a new/empty directory; refuse to overwrite evidence."""
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        return None, f"output directory {path} exists and is not empty; choose a new path"
    path.mkdir(parents=True, exist_ok=True)
    return path, None
