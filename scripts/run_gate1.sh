#!/usr/bin/env bash
# Install dependencies and run the Gate 1 smoke test.
set -euo pipefail
export HF_HOME=/workspace/ee127_rd_quant/hf TOKENIZERS_PARALLELISM=false
cd /workspace/ee127_rd_quant/scripts
pip list 2>/dev/null | grep -qi lm.eval || pip install -U "transformers>=5.20.2" datasets accelerate "constriction~=0.5.0" matplotlib seaborn tqdm lm-eval
pip freeze > ../results/pip_freeze.txt
python smoke_test.py
