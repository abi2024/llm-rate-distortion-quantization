#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/workspace/ee127_rd_quant/hf TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
cd /workspace/ee127_rd_quant/scripts
for m in qwen3 lfm3; do
  test -f ../artifacts/rd_stats_$m.awqgrid.pt || cp ../artifacts/rd_stats_$m.pt ../artifacts/rd_stats_$m.awqgrid.pt
  python -u collect_rd_stats.py $m
done
python -u report_ratios.py
for m in qwen3 lfm3; do python -u run_rd_sweep.py $m; done
