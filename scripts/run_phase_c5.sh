#!/usr/bin/env bash
# Waits for the Phase C launcher to finish, runs the Hadamard + uniform control, then rebuilds the report.
export HF_HOME=/workspace/ee127_rd_quant/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/ee127_rd_quant/scripts
until grep -q '^PHASE_C_DONE' ../phase_c.log; do sleep 3; done
for try in 1 2; do echo "STEP_START C5 try $try $(date -u +%FT%TZ)"; python -u phase_c5.py && { echo "STEP_OK C5 $(date -u +%FT%TZ)"; break; }; echo "STEP_ERROR C5"; sleep 5; done
python -u report_phase_c.py && echo REPORT2_OK || echo REPORT2_ERROR
(sha256sum -c ../logs/before_phase_c.sha256 | grep -v ': OK$') && echo EARLIER_FILES_CHANGED || echo EARLIER_FILES_UNCHANGED
echo "CONTROL_DONE $(date -u +%FT%TZ)"
