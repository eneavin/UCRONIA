"""Helpers shared by the experiment scripts."""

from __future__ import annotations

import json
import os
import pathlib
import platform
import socket
import subprocess
import sys
import tempfile
from importlib import metadata

ROOT = pathlib.Path(__file__).resolve().parents[1]


def environment(backend) -> dict:
    def ver(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None

    env = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--", ".", ":(exclude)results", ":(exclude)logs", ":(exclude)requirements-lock-gpu.txt")),  # run outputs and the generated server lock file do not count
        "packages": {p: ver(p) for p in ("torch", "transformers", "vllm", "numpy")},
        "backend_id": backend.backend_id,
        "VLLM_BATCH_INVARIANT": os.environ.get("VLLM_BATCH_INVARIANT"),
    }
    try:
        import torch

        env["device"] = getattr(backend, "device", None)
        env["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            env["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            env["compute_capability"] = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    return env


def write_json(path: pathlib.Path, obj) -> None:
    """Atomic JSON write (temporary file in the same directory, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1, default=list)
    os.replace(tmp, path)
