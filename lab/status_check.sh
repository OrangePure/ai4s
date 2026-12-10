#!/usr/bin/env bash
set +e
echo "=== our procs:"
ps -eo pid,stat,etime,pcpu,cmd | grep -E "npu-migration-lab" | grep -v grep | awk 'NR<=8'
echo "=== runs (recent 20):"
find /root/npu-migration-lab/runs -type f -newermt "-20 minutes" 2>/dev/null | grep -v __pycache__ | awk 'NR<=25'
echo "=== prosst align log tail:"
tail -c 3000 /root/npu-migration-lab/runs/prosst/logs/npu_align.log 2>/dev/null
echo
echo "=== p2m recent json (names only):"
find /root/npu-migration-lab/runs/pocket2mol -name "*.json" -newermt "-40 minutes" 2>/dev/null | awk 'NR<=15'
echo "=== newest plog tail:"
f=$(ls -t /root/ascend/log/debug/plog/*.log 2>/dev/null | head -1)
echo "$f"
tail -c 1500 "$f" 2>/dev/null
