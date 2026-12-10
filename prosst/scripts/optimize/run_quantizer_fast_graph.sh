#!/usr/bin/env bash
set -u
LAB=/root/npu-migration-lab
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
source $LAB/venv/bin/activate
export PYTHONPATH=$LAB/repos/ProSST:${PYTHONPATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DEV=${DEV:-8}
export ASCEND_RT_VISIBLE_DEVICES=$DEV
echo "===== quantizer fast-graph probe start $(date -Is) device=$DEV"
npu-smi info 2>/dev/null | grep -E "^[|] [0-9]+ +$DEV +0000" | head -1
python $LAB/scripts/probe_quantizer_fast_graph.py > $LAB/verify/quantizer_fast_graph.log 2>&1
echo "rc=$?"
grep -E "^\[graph\]" $LAB/verify/quantizer_fast_graph.log | tail -30
echo "===== quantizer fast-graph probe done $(date -Is)"
