#!/usr/bin/env bash
# Phase B: every step gets two tries (first offline from cache, then online); a failed step never blocks the next one.
export HF_HOME=/workspace/ee127_rd_quant/hf TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/ee127_rd_quant/scripts
FAILED=0
step() {
  local name=$1; shift
  for try in 1 2; do
    echo "STEP_START $name try $try $(date -u +%FT%TZ)"
    if [ $try = 1 ]; then HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$@"; else "$@"; fi
    if [ $? = 0 ]; then echo "STEP_OK $name $(date -u +%FT%TZ)"; return 0; fi
    echo "STEP_ERROR $name try $try"; sleep 5
  done
  echo "STEP_FAILED $name"; FAILED=$((FAILED+1)); return 1
}
step B1_qwen3 python -u run_phase_b.py entropy qwen3
step B1_lfm3 python -u run_phase_b.py entropy lfm3
step B2_qwen3 python -u run_phase_b.py hadamard qwen3
step B2_lfm3 python -u run_phase_b.py hadamard lfm3
step B4_plots_early python -u generate_plots.py
step B3_lm_eval python -u run_lm_eval.py
step B4_plots_final python -u generate_plots.py
sha256sum -c <(sed 's#  #  /workspace/ee127_rd_quant/results/#' ../results/baseline.sha256)
echo "PHASE_B_DONE failed_steps=$FAILED $(date -u +%FT%TZ)"
