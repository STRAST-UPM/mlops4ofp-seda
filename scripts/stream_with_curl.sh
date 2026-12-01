#!/usr/bin/env bash
# ============================================================
# MLOps4OFP — P07 demo: stream raw measurements to the prediction service with curl,
# as the sensors of the microgrid would, and save every request and response.
#
# Usage (on the computer, with `make serve7 VARIANT=v701` running in a container
# opened with `docker compose run --rm --service-ports mlops`):
#
#   scripts/stream_with_curl.sh <rows.csv> [url] [seconds_per_row] [log] [rows_per_request]
#
#   rows.csv          raw rows "time,value1,…" (a header line is skipped), e.g. the file
#                     executions/07_deployrun/<variant>/07_deployrun_replay_rows.csv written by
#                     make script7-run, or a slice of data/raw.csv:
#                       sed -n '/^2022-08-01/,/^2022-08-08/p' data/raw.csv > rows.csv
#   url               default http://localhost:8000
#   seconds_per_row   pause between rows (the time scale of Tu), default 0.01
#   log               default replay_log.jsonl: one line per request {"rows": [...], "response": {...}}
#   rows_per_request  default 1 (a real sensor stream)
#
# Then, inside the container:  make evaluate7 VARIANT=v701 LOG=replay_log.jsonl
# ============================================================
set -euo pipefail

ROWS=${1:?"give the file of raw rows"}
URL=${2:-http://localhost:8000}
PAUSE=${3:-0.01}
LOG=${4:-replay_log.jsonl}
CHUNK=${5:-1}

curl -s -X POST "$URL/reset" > /dev/null
: > "$LOG"
n=0
batch=()
send() {
  local body json_rows
  body=$(printf '%s\n' "${batch[@]}")
  json_rows=$(printf '"%s",' "${batch[@]}")
  response=$(curl -s -X POST -H "Content-Type: text/csv" --data-binary "$body" "$URL/predict?detail=1")
  printf '{"rows": [%s], "response": %s}\n' "${json_rows%,}" "$response" >> "$LOG"
  batch=()
}
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in Timestamp*|"") continue ;; esac
  batch+=("$line")
  if [ "${#batch[@]}" -ge "$CHUNK" ]; then
    send
    n=$((n + CHUNK))
    if [ $((n % 1000)) -lt "$CHUNK" ]; then echo "  $n rows sent"; fi
    sleep "$(awk "BEGIN {print $PAUSE * $CHUNK}")"
  fi
done < "$ROWS"
if [ "${#batch[@]}" -gt 0 ]; then send; fi
echo "[OK] Done. Requests and responses in $LOG"
