#!/usr/bin/env bash
# Qwen3.8-27B Q8_0 GGUF on 4xP100 via SGLang (Pascal port). Extra args are appended.
set -eu
caps=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | sort -u | tr '\n' ' ')
[ "$caps" = "150.00 " ] || { echo "refusing: power caps '$caps'" >&2; exit 1; }
cd /tmp
LOG=${LOG:-/scratch/sglang-p100/q27-tp4.log}
setsid nohup flock -n /scratch/p100-gpu.lock /scratch/sglang-p100/.venv/bin/python -m sglang.launch_server \
  --model-path /scratch/sglang-p100/models/qwen38-27b-q8/model.gguf \
  --tokenizer-path /scratch/sglang-p100/models/qwen38-27b-q8 \
  --load-format gguf --quantization gguf --tp 4 --dtype float16 --context-length 32768 \
  --mem-fraction-static 0.85 --host 127.0.0.1 --port 30000 --enable-cache-report "$@" \
  > "$LOG" 2>&1 < /dev/null &
echo "launched; log $LOG"
