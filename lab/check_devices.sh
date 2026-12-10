#!/usr/bin/env bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
echo "=== full npu-smi info (HBM per die) ==="
npu-smi info 2>/dev/null
echo
echo "=== processes per chip ==="
for i in 0 1 2 3 4 5 6 7; do
  out=$(npu-smi info -t proc-mem -i $i 2>/dev/null)
  cnt=$(echo "$out" | grep -c "Process id")
  echo "chip $i: procs=$cnt"
  echo "$out" | grep "Process id" | head -4
done
