#!/usr/bin/env bash
set -u
LAB=/root/npu-migration-lab
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
source $LAB/venv/bin/activate
export PYTHONPATH=$LAB/repos/ProSST:${PYTHONPATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DEV=${DEV:-8}
export ASCEND_RT_VISIBLE_DEVICES=$DEV
echo "===== e2e graph-fwd probe start $(date -Is) device=$DEV"
npu-smi info 2>/dev/null | grep -E "^[|] [0-9]+ +$DEV +0000" | head -1
python $LAB/scripts/probe_e2e_graph_fwd.py > $LAB/verify/e2e_graph_fwd.log 2>&1
echo "rc=$?"
grep -E "^\[e2e3\]" $LAB/verify/e2e_graph_fwd.log | tail -20
echo "===== e2e graph-fwd probe done $(date -Is)"
