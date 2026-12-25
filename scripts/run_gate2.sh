#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/workspace/ee127_rd_quant/hf TOKENIZERS_PARALLELISM=false
cd /workspace/ee127_rd_quant/scripts
for m in qwen3 lfm3; do python -u collect_rd_stats.py $m; done
