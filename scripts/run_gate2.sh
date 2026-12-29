#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/workspace/rd_quant/hf TOKENIZERS_PARALLELISM=false
cd /workspace/rd_quant/scripts
for m in qwen3 lfm3; do python -u collect_rd_stats.py $m; done
