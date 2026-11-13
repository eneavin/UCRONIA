# Server: source this file (not executed) to set up the environment.
export UCRONIA_VENV=${UCRONIA_VENV:-$HOME/venvs/ucronia}
export UCRONIA_DATA=${UCRONIA_DATA:-$HOME/ucronia_data}
export HF_HOME=${HF_HOME:-$HOME/hf_cache}
mkdir -p "$UCRONIA_DATA" "$HF_HOME"
if [ -f "$UCRONIA_VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  . "$UCRONIA_VENV/bin/activate"
fi
