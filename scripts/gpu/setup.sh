#!/usr/bin/env bash
# Server: create/update the persistent venv and install UCRONIA.
#   scripts/gpu/setup.sh            core + dev (tests, mock backend)
#   scripts/gpu/setup.sh --hf       + torch, transformers
#   scripts/gpu/setup.sh --vllm     + vllm (pulls its own torch)
#   --system-torch                    create the venv with --system-site-packages, so
#                                     the image's torch (built for this GPU) is reused
# Writes the resolved versions to requirements-lock-gpu.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gpu/env.sh
venv_flags=""
for a in "$@"; do [ "$a" = "--system-torch" ] && venv_flags="--system-site-packages"; done
PY=${PYTHON:-}
if [ -z "$PY" ]; then
  # Need >= 3.11 with a working venv module; with --system-torch also an importable torch.
  for p in python3 python3.11 python3.12 python3.13; do
    command -v "$p" >/dev/null || continue
    "$p" -c 'import sys, ensurepip; sys.exit(sys.version_info < (3, 11))' 2>/dev/null || continue
    if [ -n "$venv_flags" ] && ! "$p" -c 'import torch' 2>/dev/null; then continue; fi
    PY=$p; break
  done
fi
[ -n "$PY" ] || { echo "no Python >= 3.11 found; set PYTHON=/path/to/python3.11+"; exit 1; }
if ! "$UCRONIA_VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  rm -rf "$UCRONIA_VENV"  # missing or left incomplete by a failed attempt
  "$PY" -m venv $venv_flags "$UCRONIA_VENV"
fi
source "$UCRONIA_VENV/bin/activate"
python -m pip install -q --upgrade pip
extras="dev"
for a in "$@"; do
  case "$a" in
    --hf) extras="$extras,hf" ;;
    --vllm) extras="$extras,vllm" ;;
    --system-torch) ;;
    *) echo "unknown option $a"; exit 1 ;;
  esac
done
python -m pip install -e ".[$extras]"
python -m pip freeze --exclude-editable > requirements-lock-gpu.txt
python scripts/gpu/gpu_check.py || true
echo "venv: $UCRONIA_VENV (python $(python --version 2>&1)); extras: $extras"
