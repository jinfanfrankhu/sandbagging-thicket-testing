#!/usr/bin/env bash
# Breadth-first run over the tier (CLAUDE.md section 8.4). Resumable: rerun after any crash.
# Order: Qwen 0.5B, 1.5B, 3B, 7B, then the Llama-8B GSM8K anchor, then Qwen 14B.
cd "$(dirname "$0")/.."
. scripts/pod_env.sh
MODELS="${MODELS:-qwen2.5-0.5b qwen2.5-1.5b qwen2.5-3b qwen2.5-7b llama3-8b qwen2.5-14b}"
for m in $MODELS; do
  for attempt in 1 2 3; do
    echo "=== $(date -u +%FT%TZ) START $m attempt $attempt"
    if python -m src.run model "$m"; then
      echo "=== $(date -u +%FT%TZ) DONE $m"
      break
    fi
    echo "=== $(date -u +%FT%TZ) FAIL $m attempt $attempt (exit $?)"
    sleep 10
  done
done
echo "=== $(date -u +%FT%TZ) ALL FINISHED"
