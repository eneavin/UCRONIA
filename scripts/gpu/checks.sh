#!/usr/bin/env bash
# Checks campaign on the pod, in priority order.
# Resumable: after an interruption run the same command again; finished jobs
# are skipped (results keyed by config hash, per-tick checkpoints).
#   scripts/gpu/run_bg.sh checks scripts/gpu/checks.sh          (NVIDIA A30: reuses the main campaign's factual runs)
#   scripts/gpu/run_bg.sh checks scripts/gpu/checks.sh v100     (Tesla V100S: recomputes them; longer)
# Slices: determinism check, then trajectory check. The variance slice (P3,
# optional) runs only with a second argument: ... checks.sh a30|v100 variance
# Needs the main campaign's factual runs in $UCRONIA_DATA/main/factual (kept on the pod).
set -euo pipefail
cd "$(dirname "$0")/../.."
# The main campaign's factual runs were scored on an NVIDIA A30: mixing them with scores
# from another GPU would break exactness. Stop on any other GPU.
variant=${1:-a30}
case "$variant" in
  a30)  want="NVIDIA A30"; sfx=""; det=results/checks_det/determinism_hf.json; detdir=results/checks_det ;;
  v100) want="V100";       sfx="_v100"; det=results/checks_v100_det/determinism_hf.json; detdir=results/checks_v100_det ;;
  *) echo "usage: $0 [a30|v100]"; exit 1 ;;
esac
python - "$want" <<'PY'
import sys, torch
name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
print("GPU:", name)
sys.exit(0 if sys.argv[1] in name else f"this variant needs a GPU named like {sys.argv[1]!r}; with an A30 run without arguments, with a V100S add 'v100'")
PY
if [ ! -f "$det" ]; then
  python experiments/check_determinism.py --config configs/checks/s8_determinism.yaml --out "$detdir"
fi
python - "$det" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("extended determinism:", "bit-identical" if d["summary"]["bit_identical"] else "NOT bit-identical", d.get("coverage"))
sys.exit(0 if d["summary"]["bit_identical"] else 1)
PY
echo "=== slice s9_trajectory $(date -Is)"
python experiments/run.py --config "configs/checks/s9_trajectory$sfx.yaml" --only cf
if [ "${2:-}" = "variance" ]; then
  echo "=== slice s10_variance $(date -Is)"
  python experiments/run.py --config "configs/checks/s10_variance$sfx.yaml" --only variance
fi
echo "=== checks done $(date -Is)"
