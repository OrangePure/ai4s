#!/bin/bash
# NPU measurements on the Lead-assigned physical chip 12.
# Canary + occupancy are recorded next to every measured run.
# 1) end-to-end episodes (warmup 1 + 7)
# 2) single-step latency (9 repeats)
# 3) validity run (larger beam/steps) -> molecules + SDF/SMILES
# 4) CPU<->NPU fixed-input alignment
# 5) forward-level optimization bench (fp32 / bf16 / compile / npugraph_ex)
set -uo pipefail
S=/root/npu-migration-lab/runs/pocket2mol
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
export ASCEND_RT_VISIBLE_DEVICES=12
cd "$S/scripts"
mkdir -p "$S/baseline" "$S/migration/logs" "$S/migration/align" "$S/optimize"
LOG="$S/migration/logs/npu_baseline.log"
{
  echo "=== host ==="; hostname; nproc; uptime
  echo "=== start $(date -Iseconds) visible=$ASCEND_RT_VISIBLE_DEVICES ==="
} | tee "$LOG"

echo "### occupancy + canary $(date -Iseconds)" | tee -a "$LOG"
bash npu_occupancy.sh 12 "$S/migration/logs/occupancy_npu_baseline.json" | tee -a "$LOG"
python3 -u - <<'PY' 2>&1 | tee -a "$LOG"
import rdkit.Chem
import torch, torch_npu
d = torch.device('npu:0')
a = torch.randn(256, 256, device=d); b = a @ a
torch.npu.synchronize()
print("canary matmul OK", flush=True)
PY
echo "canary exit=$?" | tee -a "$LOG"

echo "### NPU episodes (warmup 1 + 7) $(date -Iseconds)" | tee -a "$LOG"
timeout 1200 python3 -u run_sampling.py --device npu --mode episodes --runs 7 --warmup 1 \
  --num-samples 2 --beam-size 2 --max-steps 4 \
  --out "$S/baseline/baseline_npu_episodes.json" --tag npu_baseline_phy12 \
  2>&1 | tee -a "$LOG"
bash npu_occupancy.sh 12 "$S/migration/logs/occupancy_after_npu_episodes.json" | tee -a "$LOG"

echo "### NPU single_step $(date -Iseconds)" | tee -a "$LOG"
timeout 900 python3 -u run_sampling.py --device npu --mode single_step --repeats 9 \
  --num-samples 2 --beam-size 2 --max-steps 2 \
  --out "$S/baseline/baseline_npu_single_step.json" --tag npu_single_step_phy12 \
  2>&1 | tee -a "$LOG"

echo "### NPU validity run $(date -Iseconds)" | tee -a "$LOG"
timeout 1800 python3 -u run_sampling.py --device npu --mode validity \
  --num-samples 8 --beam-size 8 --max-steps 25 \
  --sdf-dir "$S/baseline/sdf_npu" \
  --out "$S/baseline/validity_npu.json" --tag npu_validity_phy12 \
  2>&1 | tee -a "$LOG"

echo "### CPU<->NPU alignment $(date -Iseconds)" | tee -a "$LOG"
timeout 900 python3 -u align_cpu_npu.py 2>&1 | tee -a "$LOG"

echo "### optimization forward bench $(date -Iseconds)" | tee -a "$LOG"
timeout 1800 python3 -u bench_opt.py 2>&1 | tee -a "$LOG"

bash npu_occupancy.sh 12 "$S/migration/logs/occupancy_final.json" | tee -a "$LOG"
echo "### done $(date -Iseconds)" | tee -a "$LOG"
