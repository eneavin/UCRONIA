#!/usr/bin/env bash
# Server: print the facts the M0 environment report needs.
set -u
section() { printf '\n== %s ==\n' "$1"; }
section "host";   hostname; uname -a; cat /etc/os-release 2>/dev/null | head -4
section "cpu/ram"; nproc 2>/dev/null; free -h 2>/dev/null | head -2
section "disk";   df -h "$HOME" /data /scratch /raid /tmp 2>/dev/null
section "quota";  quota -s 2>/dev/null || echo "quota: n/a"
section "gpu"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv
  nvidia-smi | head -4 | tail -2
else
  echo "nvidia-smi: not found"
fi
section "cuda";   (command -v nvcc >/dev/null && nvcc --version | tail -2) || echo "nvcc: not found"
section "python"
for p in python3 python3.11 python3.12 python3.13; do command -v "$p" >/dev/null && echo "$p: $($p --version 2>&1) ($(command -v $p))"; done
command -v conda >/dev/null && echo "conda: $(conda --version)"
command -v uv >/dev/null && echo "uv: $(uv --version)"
command -v module >/dev/null && echo "environment modules: available"
section "tools"
for t in tmux screen nohup git rsync; do printf '%-7s %s\n' "$t" "$(command -v $t || echo 'not found')"; done
section "venv"
if [ -x "${UCRONIA_VENV:-$HOME/venvs/ucronia}/bin/python" ]; then
  "${UCRONIA_VENV:-$HOME/venvs/ucronia}/bin/python" - <<'PY'
import importlib.metadata as md
for pkg in ("torch", "transformers", "vllm", "duckdb", "numpy"):
    try:
        print(f"{pkg}: {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"{pkg}: not installed")
try:
    import torch
    print("torch.cuda:", torch.cuda.is_available(), torch.version.cuda,
          [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())])
except Exception as e:
    print("torch check failed:", e)
PY
else
  echo "venv not created yet (scripts/gpu/setup.sh)"
fi
