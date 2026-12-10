#!/bin/bash
# CPU baseline (pinned single core, threads=1) + threads=16 control.
# Runnable standalone; writes JSONs under runs/pocket2mol/.
set -uo pipefail
S=/root/npu-migration-lab/runs/pocket2mol
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
cd "$S/scripts"
mkdir -p "$S/baseline" "$S/migration/logs"
LOG="$S/migration/logs/cpu_baseline.log"
{
  echo "=== host ==="; hostname; nproc; uptime
  echo "=== start $(date -Iseconds) ==="
} | tee "$LOG"

# 1) end-to-end episodes: warmup 1 + 7 measured
echo "### CPU episodes threads=1 $(date -Iseconds)" | tee -a "$LOG"
bash run_one.sh cpu --mode episodes --runs 7 --warmup 1 \
  --num-samples 2 --beam-size 2 --max-steps 4 \
  --out "$S/baseline/baseline_cpu_episodes.json" --tag cpu_baseline_chip-none \
  2>&1 | tee -a "$LOG"

# 2) single-step latency
echo "### CPU single_step threads=1 $(date -Iseconds)" | tee -a "$LOG"
bash run_one.sh cpu --mode single_step --repeats 5 \
  --num-samples 2 --beam-size 2 --max-steps 2 \
  --out "$S/baseline/baseline_cpu_single_step.json" --tag cpu_single_step \
  2>&1 | tee -a "$LOG"

# 3) threads=16 control (documents thread oversubscription effect)
echo "### CPU episodes threads=16 $(date -Iseconds)" | tee -a "$LOG"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
python3 -u run_sampling.py --device cpu --threads 16 --mode episodes --runs 3 --warmup 1 \
  --num-samples 2 --beam-size 2 --max-steps 4 \
  --out "$S/baseline/baseline_cpu_threads16.json" --tag cpu_threads16 \
  2>&1 | tee -a "$LOG"

echo "### done $(date -Iseconds)" | tee -a "$LOG"
