# Rate-distortion bit allocation for LLM quantization (simulated, two 1.7B base models)

**Question.** At a fixed average bit-width, does giving each layer its own bit-width from a Fisher-weighted
distortion beat giving every layer the same bits?

**Answer.** On perplexity, yes, on both models. On downstream accuracy it depends on the model: it hurts
Qwen3 and helps LFM3.

| Model | Config | Size after rANS (bits/weight) | WikiText-2 PPL | ARC-Easy % | 4-task mean % |
|---|---|---|---|---|---|
| Qwen3-1.7B-Base | FP16 | n/a | 9.05 | 68.48 | 68.74 |
| | Uniform 3-bit | 2.476 | 49.07 | 51.60 | 53.79 |
| | Fisher 3-bit | 2.467 | 45.28 | 42.17 | 49.48 |
| | Uniform 4-bit | 3.546 | 12.17 | 64.73 | 66.38 |
| | Fisher 4-bit | 3.529 | 10.54 | 57.66 | 64.18 |
| LFM3-1.7B-Base | FP16 | n/a | 10.23 | 66.37 | 63.15 |
| | Uniform 3-bit | 2.476 | 18.08 | 39.60 | 50.52 |
| | Fisher 3-bit | 2.471 | 16.81 | 53.54 | 55.77 |
| | Uniform 4-bit | 3.547 | 11.21 | 63.80 | 61.25 |
| | Fisher 4-bit | 3.537 | 11.03 | 64.06 | 62.20 |

Fisher minus uniform at 3 bits, 95% intervals: perplexity -7.7% [-10.3, -5.0] on Qwen3 and -7.0% [-8.7, -5.6]
on LFM3; ARC-Easy -9.4 points [-11.5, -7.4] on Qwen3 and +13.9 [+12.0, +15.9] on LFM3. The LFM3 gain is a
partial recovery: Fisher 3-bit is still 12.8 points below FP16. With GPTQ rounding on both sides the signs
hold and the sizes shrink (-5.1 and +5.6).

None of the components is new; [reports/prior_work.md](reports/prior_work.md) lists the closest papers. The contribution is a controlled test on two architectures.

**Slides:** [PDF](slides/who_gets_the_bits.pdf) · [PowerPoint](slides/who_gets_the_bits.pptx)

## Setup

- **Models:** `Qwen/Qwen3-1.7B-Base` (a transformer) and `LiquidAI/LFM3-1.7B-Base` (a convolution/attention hybrid),
  revisions pinned in `scripts/rdq_common.py`.
- **Quantized:** weights of the `nn.Linear` layers in the block stack (196 on Qwen3, 153 on LFM3). Embeddings,
  output head, norms and LFM3's convolution kernels stay FP16 and are not counted in bits/weight.
- **Quantizer:** symmetric round-to-nearest, one FP16 scale per group of 128 weights, no zero-point.
- **Allocation:** one bit-width `b` per layer `l` from {2, 3, 4, 5, 6, 8}, minimising `sum D_l(b) + lambda * n_l * b`,
  with `D_l(b) = 1/2 * sum_j F_lj * (E_l H_l E_l^T)_jj`. `n_l` is the layer's number of weights, `E_l` the rounding
  error of its weights, `H_l` the second moment of its inputs and `F_lj` the Fisher information of output `j`.
  `lambda` is found by bisection so the average meets the budget.
- **Calibration:** WikiText-2 train. `H` from 128 x 2,048 tokens, diagonal empirical Fisher from 64 x 2,048.
- **Sizes:** the budget counts fixed bits. Reported sizes add 0.125 bits/weight for scales and, after rANS,
  a 16-bit probability table per layer. Every stream was decoded and matched.
- **Evaluation:** perplexity on 64 non-overlapping 2,048-token chunks of WikiText-2 test, no BOS. lm-eval
  zero-shot PIQA, ARC-Easy (2,376 questions, length-normalised accuracy), HellaSwag, WinoGrande.

## Limitations / what failed

- **Simulated quantization only.** Rounded weights are written back into FP16 tensors. There are no packed
  weights and no GPU memory or latency measurements.
- **Weak baseline.** Uniform 3-bit round-to-nearest already has 5.4x the FP16 perplexity on Qwen3; GPTQ alone
  brings it from 49.07 to 18.12.
- **The objective does not track the task on Qwen3.** Perplexity improves while ARC-Easy, PIQA and HellaSwag
  fall. The cause at 3 bits is not identified, and the 4-bit MLP floor was chosen after seeing the allocation.
- **What failed.** Closed-form Gaussian reverse water-filling gave 1.83x the perplexity of the measured-distortion
  allocation on Qwen3 at 3 bits. Entropy-rate allocation gave no gain at matched size. Uniform 2-bit GPTQ
  collapsed on both models (perplexity above 2,000).
- **Scope.** Two 1.7B models, one calibration sample, one run per configuration, no correction across dozens of
  intervals, four multiple-choice tasks and no generative one. ARC-Easy is the largest of the four effects.
- **Not in the repo.** Per-question outputs for the ten rows above and the calibration statistics.

## Detailed results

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
- At 4 bits, keeping MLP layers at 4 bits or more returns Qwen3 ARC-Easy to 64.5%, level with uniform.
- On Hadamard-rotated weights the sign reverses on Qwen3: Fisher beats rotated uniform by 18.3 points
  [+16.1, +20.5] at 3 bits and 3.3 [+1.7, +4.9] at 4 bits. Rotated uniform is itself badly damaged at 3 bits
  (ARC-Easy 33.7%, perplexity 253.5), so Hadamard + Fisher ends near plain uniform, not above it. The rotated
  files are about 0.05 bits/weight larger.
- Allocating on entropy instead of bit-width gives no gain at matched file size.

![Perplexity against file size](plots/phase_c/plot3_rd_frontier.png)

Full tables: [Phase C](reports/phase_c_results.md) (final) and [Phase B](reports/phase_b_results.md).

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
