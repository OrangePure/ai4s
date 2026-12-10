#!/usr/bin/env bash
# Deploy and run the quantizer->NPU probe on a free device.
set -u
LAB=/root/npu-migration-lab
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
source $LAB/venv/bin/activate
export PYTHONPATH=$LAB/repos/ProSST:${PYTHONPATH:-}

DEV=${DEV:-8}
echo "===== quantizer probe start $(date -Is) device=$DEV"
export ASCEND_RT_VISIBLE_DEVICES=$DEV
npu-smi info 2>/dev/null | grep -E "^[|] [0-9]+ +$DEV +0000" | head -1

mkdir -p $LAB/scripts $LAB/verify
python $LAB/scripts/probe_quantizer_npu.py > $LAB/verify/quantizer_npu_probe.log 2>&1
echo "probe rc=$?"
tail -30 $LAB/verify/quantizer_npu_probe.log
echo "===== quantizer probe done $(date -Is)"
