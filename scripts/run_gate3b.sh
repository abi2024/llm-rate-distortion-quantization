#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/workspace/ee127_rd_quant/hf TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/ee127_rd_quant/scripts
python -u collect_fisher.py qwen3 --smoke
for m in qwen3 lfm3; do python -u collect_fisher.py $m; done
for m in qwen3 lfm3; do python -u run_rd_sweep.py $m --suffix _fisher; done
sha256sum -c <(sed 's#  #  /workspace/ee127_rd_quant/results/#' ../results/baseline.sha256)
