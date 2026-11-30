#!/usr/bin/env bash
# main campaign on the pod, in priority order.
# Resumable: after an interruption run the same command again; finished jobs
# are skipped (results keyed by config hash, per-tick checkpoints).
#   scripts/gpu/run_bg.sh main scripts/gpu/main.sh
# Step 0 checks determinism of the 8x64 shape first and stops the campaign if
# scores are not bit-identical.
set -euo pipefail
cd "$(dirname "$0")/../.."
det=results/gpu_v100_b8/determinism_hf.json
if [ ! -f "$det" ]; then
  python experiments/check_determinism.py --config configs/backend_hf_gpu_b8.yaml --out results/gpu_v100_b8
fi
python - "$det" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
ok = d["summary"]["bit_identical"] if "summary" in d else d["bit_identical"]
print("determinism 8x64:", "bit-identical" if ok else "NOT bit-identical")
sys.exit(0 if ok else 1)
PY
for s in s1_n100 s2_n300 s3_n1000_commute s3_n1000_opinion s3_n1000_market s3_n1000_hello \
         s3_n1000_memory_m50 s5_approx s4_memory_sweep; do
  echo "=== slice $s $(date -Is)"
  python experiments/run.py --config "configs/main/$s.yaml" --only cf
done
echo "=== slice s6_variance $(date -Is)"
python experiments/run.py --config configs/main/s6_variance.yaml --only variance
echo "=== main campaign done $(date -Is)"
