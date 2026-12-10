#!/bin/bash
# Thin wrapper: set up the right environment for a CPU or NPU run and exec the
# benchmark with all remaining args.
# Usage: bash run_one.sh <cpu|npu> <run_sampling.py args...>
set -uo pipefail
DEV="$1"; shift
SCRIPTS=/root/npu-migration-lab/runs/pocket2mol/scripts
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
cd "$SCRIPTS"

if [ "$DEV" = "cpu" ]; then
  # Pure CPU torch: do not auto-load the NPU backend, pin to a single core
  # (repo README recommends `taskset -c 0`; keeps the CPU baseline comparable).
  export TORCH_DEVICE_BACKEND_AUTOLOAD=0
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  exec taskset -c 0 python3 -u run_sampling.py --device cpu --threads 1 "$@"
else
  # Lead-assigned device: npu-smi Phy-ID 12 is 1:1 with visible device 12 and
  # was confirmed idle (AICore=0) at assignment time. Re-check with
  # scripts/npu_occupancy.sh before every timed measurement.
  export ASCEND_RT_VISIBLE_DEVICES=12
  exec python3 -u run_sampling.py --device npu "$@"
fi
