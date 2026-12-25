#!/usr/bin/env bash
# Phase C. Waits for the smoke test; starts the full run only if every smoke task finished. Each step gets two tries and resumes from saved results.
export HF_HOME=/workspace/ee127_rd_quant/hf TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/ee127_rd_quant/scripts
until grep -q '^EXIT' ../logs/smokec.log; do sleep 3; done
for i in 1 2 3 4; do grep -q "^C$i"_DONE ../logs/smokec.log || { echo "SMOKE_FAILED C$i, full run not started"; exit 1; }; done
echo "SMOKE_OK $(date -u +%FT%TZ)"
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
step C1 python -u phase_c1.py
step C2 python -u phase_c2.py
step C3 python -u phase_c3.py
step C4 python -u phase_c4.py
step PLOTS python -u generate_plots_c.py
step REPORT python -u report_phase_c.py
(sha256sum -c ../logs/before_phase_c.sha256 | grep -v ': OK$') && echo "EARLIER_FILES_CHANGED" || echo "EARLIER_FILES_UNCHANGED"
echo "PHASE_C_DONE failed_steps=$FAILED $(date -u +%FT%TZ)"
