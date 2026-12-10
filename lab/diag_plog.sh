#!/usr/bin/env bash
set +e
echo "=== recent plog files (last 100 min) with NPU errors:"
for f in $(find /root/ascend/log/debug/plog -name "*.log" -newermt "-100 minutes" 2>/dev/null); do
  hits=$(grep -c -E "vector core timeout|aicore|Aicore|ERROR.*507|device.*exception" "$f" 2>/dev/null)
  if [ "$hits" -gt 0 ]; then
    echo "--- $f  hits=$hits  pid=$(basename $f | sed 's/plog-//;s/_.*//')"
    grep -E "vector core timeout|aicore error|Aicore|ERROR" "$f" 2>/dev/null | tail -6
  fi
done
echo
echo "=== our pids:"
ps -eo pid,etime,cmd | grep npu-migration-lab | grep -v grep | awk '{print $1, $2}'
echo
echo "=== per-our-pid plog:"
for pid in $(ps -eo pid,cmd | grep npu-migration-lab | grep -v grep | awk '{print $1}'); do
  f=$(ls /root/ascend/log/debug/plog/plog-${pid}_*.log 2>/dev/null | tail -1)
  echo "pid $pid -> ${f:-none}"
  [ -n "$f" ] && grep -E "vector core timeout|aicore|ERROR" "$f" 2>/dev/null | tail -4
done
