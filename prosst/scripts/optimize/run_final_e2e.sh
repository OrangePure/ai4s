#!/usr/bin/env bash
set -u
LAB=/root/npu-migration-lab
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
source $LAB/venv/bin/activate
export PYTHONPATH=$LAB/repos/ProSST:${PYTHONPATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DEV=${DEV:-8}
export ASCEND_RT_VISIBLE_DEVICES=$DEV
echo "===== final e2e start $(date -Is) device=$DEV"
npu-smi info 2>/dev/null | grep -E "^[|] [0-9]+ +$DEV +0000" | head -1
python $LAB/scripts/probe_final_e2e.py > $LAB/verify/final_e2e.log 2>&1
echo "rc=$?"
tail -20 $LAB/verify/final_e2e.log
echo "===== final e2e done $(date -Is)"
