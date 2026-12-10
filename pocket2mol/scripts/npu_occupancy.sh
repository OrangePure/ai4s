#!/bin/bash
# Record the occupancy of the measurement device at the moment of measurement.
# Usage: bash npu_occupancy.sh [phy_id=12] [out_json]
PHY="${1:-12}"
OUT="${2:-}"
TS=$(date -Iseconds)
RAW=$(npu-smi info 2>/dev/null | grep -E "^\| *[0-9]+ +${PHY} +\|" | head -1)
# Row layout: | <chip> <phy-id> | <bus-id> | <AICore> <mem> / <mem> <HBMused> / <HBMtotal> |
PARSED=$(printf '%s\n' "$RAW" | awk -F'|' '{
  gsub(/^[ \t]+|[ \t]+$/, "", $2); gsub(/[ \t]+/, " ", $2);
  n = split($2, a, " ");
  gsub(/^[ \t]+|[ \t]+$/, "", $4); gsub(/[ \t]+/, " ", $4);
  m = split($4, b, " ");
  printf "chip=%s phy=%s bus=%s aicore_pct=%s mem_used=%s mem_total=%s hbm_used=%s hbm_total=%s", a[1], a[2], $3, b[1], b[2], b[4], b[5], b[7];
}')
# JSON from key=value pairs
JSON=$(printf '%s\n' "$PARSED" | awk '{
  n = split($0, kv, " ");
  printf "{";
  for (i = 1; i <= n; i++) { split(kv[i], p, "="); printf "%s\"%s\":\"%s\"", (i>1?",":""), p[1], p[2]; }
  printf "}";
}')
FULL=$(printf '{"timestamp":"%s","phy_id":%s,"env_ASCEND_RT_VISIBLE_DEVICES":"%s","parsed":%s,"raw_row":"%s"}' \
  "$TS" "$PHY" "$ASCEND_RT_VISIBLE_DEVICES" "$JSON" "$(printf '%s' "$RAW" | sed 's/"/\\"/g')")
echo "$FULL"
if [ -n "$OUT" ]; then echo "$FULL" > "$OUT"; fi
