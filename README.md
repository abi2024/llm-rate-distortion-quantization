# Rate-distortion bit allocation for LLM quantization

Given a fixed average number of bits per weight, how should they be split across the layers of a language model? This project takes the textbook answer, reverse water-filling, and tests it on two 1.7B base models: Qwen3 (a transformer) and LFM3 (a convolution/attention hybrid).

None of the components is new; [reports/prior_work.md](reports/prior_work.md) lists the closest papers. The contribution is a controlled test on two architectures.

**Slides:** [PDF](slides/who_gets_the_bits.pdf) · [PowerPoint](slides/who_gets_the_bits.pptx)

## Method

Each layer `l` gets a bit-width `b` from {2, 3, 4, 5, 6, 8} by minimising `D_l(b) + lambda * n_l * b`, where `n_l` is its number of weights. `lambda` is found by bisection so the average meets the budget. The distortion is a Fisher-weighted output error, a second-order approximation to the KL divergence between the original and quantized model:

```
D_l(b) = 1/2 * sum_j F_lj * (E_l H_l E_l^T)_jj
```

`E_l` is the rounding error of the weights, `H_l` the second moment of the layer's inputs, and `F_lj` the Fisher information of output `j`. The quantizer is symmetric round-to-nearest in groups of 128. Reported sizes are after rANS entropy coding and include scales and probability tables.

## Results

WikiText-2 perplexity at nearly equal file size (full precision: Qwen3 9.05, LFM3 10.23):

| Model | Budget | Size (bits/weight) | Uniform | Fisher allocation | Change [95% CI] |
|---|---|---|---|---|---|
| Qwen3 | 3 bits | about 2.47 | 49.07 | 45.28 | -7.7% [-10.3, -5.0] |
| Qwen3 | 4 bits | about 3.53 | 12.17 | 10.54 | -13.4% [-14.0, -12.8] |
| LFM3 | 3 bits | about 2.47 | 18.08 | 16.81 | -7.0% [-8.7, -5.6] |
| LFM3 | 4 bits | about 3.54 | 11.21 | 11.03 | -1.6% [-2.0, -1.3] |

ARC-Easy accuracy moves in opposite directions (%, zero-shot):

| Model | Budget | Uniform | Fisher | Hadamard + Fisher | Fisher - uniform, points [95% CI] |
|---|---|---|---|---|---|
| Qwen3 | 3 bits | 51.6 | 42.2 | 52.0 | -9.4 [-11.5, -7.4] |
| Qwen3 | 4 bits | 64.7 | 57.7 | 68.6 | -7.1 [-8.7, -5.4] |
| LFM3 | 3 bits | 39.6 | 53.5 | 58.0 | +13.9 [+12.0, +15.9] |
| LFM3 | 4 bits | 63.8 | 64.1 | 65.3 | +0.3 [-1.0, +1.5] |

- The Qwen3 drop survives different calibration text, true instead of empirical Fisher, and GPTQ rounding.
- It goes away at 4 bits when MLP layers are kept at 4 bits or more, and at both budgets when weights are Hadamard-rotated before allocation. The rotated files are about 0.05 bits/weight larger.
- Allocating on entropy instead of bit-width gives no gain at matched file size.

![Perplexity against file size](plots/phase_c/plot3_rd_frontier.png)

Full tables: [Phase C](reports/phase_c_results.md) (final) and [Phase B](reports/phase_b_results.md).

**Limits.** One run per configuration, one calibration sample, no correction for multiple comparisons. The MLP floor was chosen after seeing the 4-bit allocation.

## Repository

| Path | Contents |
|---|---|
| `slides/` | Final presentation |
| `reports/` | Result tables and prior-work notes |
| `scripts/` | All experiment, plotting and report code |
| `artifacts/phase_c/` | Phase C results as JSON, including per-question correctness |
| `plots/phase_c/` | Plots 1 to 5, PNG and SVG |
| `logs/` | Phase C run logs, progress bars removed |

Not included: the calibration statistics (`.pt` files) and the raw JSON from the gates and Phase B. The Phase C, plotting and report scripts read those files, so rerunning them means starting from Gate 1.

## Running it

The runs used one RTX 4090 (24 GB) rented on RunPod. `/workspace` is where RunPod mounts its persistent storage, and `ee127_rd_quant` was the project folder there. The scripts have that full path written into them, so either clone to the same location, as below, or replace `/workspace/ee127_rd_quant` in `scripts/` with your own folder.

```bash
git clone https://github.com/abi2024/llm-rate-distortion-quantization /workspace/ee127_rd_quant
cd /workspace/ee127_rd_quant && mkdir -p results artifacts plots logs
pip install -r requirements.txt
```

| Step | Script | What it does |
|---|---|---|
| Gate 1 | `run_gate1.sh` | Environment check, full-precision perplexity, layer census |
| Gates 2, 3 | `run_gate2.sh`, `run_gate3.sh` | Input statistics; allocation sweep with plain output error |
| Gate 3B | `run_gate3b.sh` | Fisher statistics and the Fisher allocation sweep |
| Phase B | `run_phase_b.sh` | Entropy-rate and Hadamard sweeps, lm-eval, plots |
| Phase C | `phase_c1.py` to `phase_c5.py` | ARC-Easy diagnosis, matched sizes, GPTQ, drift and bootstrap, Hadamard control |

`run_gate3b.sh` and `run_phase_b.sh` end with a checksum of the original baseline files, and `run_phase_c.sh` waits for a smoke-test log. On a fresh run, start the Phase C scripts directly. LFM3 loads with `trust_remote_code=True`; both model revisions are pinned in `scripts/rdq_common.py`.

## Context

Built as a final project for an information theory course at Tufts University, Fall 2026.
