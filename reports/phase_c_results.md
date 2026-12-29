# Phase C results

## Verdict on the Qwen3 ARC-Easy drop

Written after review of the tables below. Every number is from those tables. FP16 Qwen3 scores 68.48% on ARC-Easy.

**What the drop is.** With plain rounding, Fisher allocation lowers perplexity against uniform at both rates (WT2 -7.7% at R = 3, -13.4% at R = 4) but lowers ARC-Easy by 9.4 points [-11.5, -7.4] at R = 3 and 7.1 points [-8.7, -5.4] at R = 4.

**Ruled out as the main cause.**
- *2-bit starvation at R = 4.* The R = 4 allocation has no 2-bit layer, so the b >= 3 floor planned for this phase changes nothing.
- *Calibration text.* Fisher and H from C4 instead of WT2 leave ARC-Easy 9.8 points below uniform at R = 3 and 4.9 below at R = 4. Against WT2 Fisher that is a recovery of 2.2 points [+1.2, +3.2] at R = 4 and none at R = 3.
- *Empirical instead of true Fisher.* True Fisher is 9.0 points below uniform at R = 3 and 5.9 below at R = 4.
- *The rounding method.* With GPTQ on both sides, Fisher allocation is still 5.1 points [-7.0, -3.1] below uniform at R = 3 and 7.1 points [-8.6, -5.5] below at R = 4, while its perplexity is 20.1% and 5.2% lower.

**What removes it.**
- *R = 4, MLP layers kept at 4 bits or more* (my substitute for the planned b >= 3 floor, added after seeing the allocation): ARC-Easy returns to 64.52%, level with uniform (-0.2 [-1.8, +1.4]), for 1.2% higher WT2 perplexity than unconstrained Fisher. Unconstrained Fisher gives MLP layers 3.85 bits on average and attention 4.43; the floor gives 4.07 and 3.76. At R = 4 the drop therefore follows bits being taken from MLP layers.
- *R = 3, the same floor does not help:* ARC-Easy stays 9.0 points below uniform and WT2 perplexity doubles (93.99 against 45.28).
- *Hadamard rotation before allocation, both rates.* On rotated weights, Fisher allocation raises ARC-Easy over uniform: +18.3 points [+16.1, +20.5] at R = 3 and +3.3 [+1.7, +4.9] at R = 4. Rotation alone, with uniform bits, is -17.9 [-20.2, -15.6] at R = 3 (WT2 perplexity 253.5) and +0.6 [-1.2, +2.4] at R = 4. Hadamard + Fisher therefore ends level with plain uniform at R = 3 (+0.4 [-1.7, +2.5]) and 3.9 points above it at R = 4, at 0.04 to 0.05 bpp larger rANS size than plain uniform.

**Verdict.** The drop is an effect of Fisher bit allocation in the original weight basis of Qwen3. It survives a change of calibration text, of Fisher estimator and of rounding method, and it does not appear when the same allocation is done on Hadamard-rotated weights. At R = 4 it is tied to MLP layers falling below 4 bits. At R = 3 its mechanism is not identified by these runs. In every plain-basis case the allocation objective (next-token KL on calibration text) and perplexity improve while ARC-Easy falls, so that objective does not track this task on Qwen3.

**Limits.** One run per configuration, one calibration sample, no correction for multiple comparisons. The MLP floor was chosen after seeing the R = 4 histogram. Plain Fisher also lowers HellaSwag (-4.0 at R = 3, -1.0 at R = 4) and PIQA (-4.0 at R = 3) on Qwen3, so the effect is not only ARC-Easy. LFM3 shows a small drop of its own under GPTQ at R = 4 (-1.5 [-2.6, -0.4]).

## Other answers

- **Hadamard, rotation against allocation (LFM3).** Rotation alone: ARC-Easy +7.2 [+5.3, +9.1] at 3 bits, -1.2 [-2.6, +0.2] at 4. Allocation on rotated weights: +11.2 [+9.3, +13.1] at R = 3, +2.7 [+1.5, +3.9] at R = 4. The control reproduces the Phase B perplexities and sizes exactly.
- **Entropy-rate allocation at matched size.** All six points are within 0.003 bpp of plain Fisher's rANS size. No gain on either model: Qwen3 WT2 +6.8% at 2.47 bpp and 0.0% at 3.00 and 3.53; LFM3 +0.7%, +0.1%, 0.0%. The Phase B gain came from larger files.
- **Does R-D still beat uniform under GPTQ?** On perplexity, yes: Qwen3 -20.1% [-21.1, -19.1] at R = 3 and -5.2% [-5.5, -4.8] at R = 4 (WT2); LFM3 -1.5% [-2.9, -0.3] and -0.3% [-0.6, -0.1]. On accuracy it is mixed (tables in C3).
- **Does GPTQ rescue R = 2.5?** Not on Qwen3 (WT2 perplexity 316 at 1.93 bpp). On LFM3 it gives 22.3 at 1.92 bpp, against 10.2 for FP16 and 18.1 for plain uniform 3-bit at 2.48 bpp. Uniform 2-bit GPTQ fails on both models.
- **GPTQ itself.** Fisher-weighted error is 0.16 to 0.26 of round-to-nearest on Qwen3 at 2 to 5 bits and 0.42 to 0.47 on LFM3, and no layer is worse than round-to-nearest.
- **Drift by depth (plot 5).** Median-token drift at the last block: Qwen3 uniform 3-bit 0.60, Fisher R = 3 0.55, R = 4 0.22, R = 2.5 0.96; LFM3 0.55, 0.51, 0.23, 0.86. On Qwen3 the Frobenius measure falls sharply after block 1 while the median token does not, so a few high-norm tokens dominate it; the plot shows both.

Plots are in plots/phase_c (plots 1 to 5, PNG at 300 dpi and SVG). Earlier Gate and Phase B files are unchanged (checksums verified).

Accuracy is in %, zero-shot (acc_norm; WinoGrande acc). Differences are accuracy points, paired by question, with 95% intervals; bold excludes zero. No correction for multiple comparisons. All sizes include 0.125 bpp for scales.

## C1. Qwen3 ARC-Easy diagnosis

| Model, run | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|
| qwen3/empirical_rd_3.0 | 22 | 119 | 37 | 16 | 2 | 0 |
| qwen3/empirical_rd_4.0 | 0 | 27 | 113 | 26 | 28 | 2 |
| lfm3/empirical_rd_3.0 | 11 | 97 | 29 | 16 | 0 | 0 |
| lfm3/empirical_rd_4.0 | 1 | 11 | 90 | 34 | 17 | 0 |

- **qwen3/empirical_rd_3.0, 2-bit layers (22):** 0.mlp.gate_proj, 0.mlp.up_proj, 1.self_attn.q_proj, 11.mlp.gate_proj, 11.mlp.down_proj, 12.mlp.gate_proj, 12.mlp.down_proj, 13.mlp.gate_proj, 13.mlp.up_proj, 13.mlp.down_proj, 14.mlp.gate_proj, 14.mlp.up_proj, 14.mlp.down_proj, 15.mlp.gate_proj, 15.mlp.up_proj, 15.mlp.down_proj, 16.mlp.gate_proj, 17.mlp.gate_proj, 18.mlp.gate_proj, 23.self_attn.o_proj, 25.self_attn.o_proj, 27.self_attn.q_proj
- **qwen3/empirical_rd_4.0, 2-bit layers (0):** none
- **lfm3/empirical_rd_3.0, 2-bit layers (11):** 7.feed_forward.w1, 8.feed_forward.w1, 9.feed_forward.w1, 10.feed_forward.w1, 11.feed_forward.w1, 12.feed_forward.w1, 15.feed_forward.w1, 16.self_attn.q_proj, 18.self_attn.k_proj, 18.self_attn.o_proj, 20.self_attn.q_proj
- **lfm3/empirical_rd_4.0, 2-bit layers (1):** 18.self_attn.k_proj

Floor b ≥ 3 at R = 4 gives the same allocation as no floor: **True**. The floor tested instead keeps every MLP layer at ≥ R bits.

### R = 3

| Run | WT2 PPL | C4 PPL | Fixed bpp | Huffman | rANS | PIQA | ARC-Easy | HellaSwag | WinoGrande | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| plain_fp16 | 9.049 | 14.578 | – | – | – | 75.73 | 68.48 | 66.52 | 64.25 | 68.74 |
| plain_uniform_3 | 49.071 | 79.050 | 3.125 | 2.534 | 2.476 | 65.34 | 51.60 | 46.29 | 51.93 | 53.79 |
| plain_empirical_rd_3.0 | 45.279 | 60.921 | 3.125 | 2.553 | 2.467 | 61.32 | 42.17 | 42.25 | 52.17 | 49.48 |
| c1a_mlp_floor_3.0 | 93.992 | 117.092 | 3.124 | 2.545 | 2.469 | 61.59 | 42.59 | 41.09 | 49.88 | 48.79 |
| c1b_c4_fisher_3.0 | 42.803 | 58.349 | 3.118 | 2.546 | 2.459 | 62.51 | 41.75 | 40.65 | 52.64 | 49.39 |
| c1c_true_fisher_3.0 | 43.847 | 61.430 | 3.124 | 2.551 | 2.466 | 62.40 | 42.55 | 40.36 | 50.36 | 48.92 |
| hadamard_rd_3.0 | 30.770 | 43.450 | 3.122 | 2.597 | 2.518 | 66.00 | 51.98 | 43.98 | 53.43 | 53.85 |
| gptq_rd_3.0 | 14.476 | 29.868 | 3.119 | 2.546 | 2.469 | 65.29 | 44.36 | 50.94 | 54.22 | 53.70 |

| Comparison | piqa | arc_easy | hellaswag | winogrande |
|---|---|---|---|---|
| plain_empirical_rd_3.0 − plain_uniform_3 | **-4.0 [-6.1, -2.0]** | **-9.4 [-11.5, -7.4]** | **-4.0 [-4.9, -3.1]** | +0.2 [-3.4, +3.8] |
| c1a_mlp_floor_3.0 − plain_uniform_3 | **-3.8 [-5.9, -1.6]** | **-9.0 [-11.1, -6.9]** | **-5.2 [-6.1, -4.3]** | -2.1 [-5.6, +1.5] |
| c1b_c4_fisher_3.0 − plain_uniform_3 | **-2.8 [-4.8, -0.8]** | **-9.8 [-11.9, -7.8]** | **-5.6 [-6.5, -4.8]** | +0.7 [-2.9, +4.3] |
| c1c_true_fisher_3.0 − plain_uniform_3 | **-2.9 [-5.0, -0.9]** | **-9.0 [-11.1, -7.0]** | **-5.9 [-6.8, -5.0]** | -1.6 [-5.2, +2.0] |
| hadamard_rd_3.0 − plain_uniform_3 | +0.7 [-1.5, +2.8] | +0.4 [-1.7, +2.5] | **-2.3 [-3.2, -1.4]** | +1.5 [-2.1, +5.1] |
| gptq_rd_3.0 − gptq_uniform_3 | -0.1 [-2.1, +2.0] | **-5.1 [-7.0, -3.1]** | **+3.9 [+3.2, +4.7]** | -0.1 [-3.5, +3.4] |

Average bits: plain_empirical_rd_3.0: gqa_attn 3.36, mlp 2.88; c1a_mlp_floor_3.0: gqa_attn 2.78, mlp 3.07; c1b_c4_fisher_3.0: gqa_attn 3.36, mlp 2.87; c1c_true_fisher_3.0: gqa_attn 3.35, mlp 2.88

### R = 4

| Run | WT2 PPL | C4 PPL | Fixed bpp | Huffman | rANS | PIQA | ARC-Easy | HellaSwag | WinoGrande | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| plain_fp16 | 9.049 | 14.578 | – | – | – | 75.73 | 68.48 | 66.52 | 64.25 | 68.74 |
| plain_uniform_4 | 12.171 | 19.945 | 4.125 | 3.582 | 3.546 | 74.43 | 64.73 | 63.44 | 62.90 | 66.38 |
| plain_empirical_rd_4.0 | 10.542 | 16.865 | 4.118 | 3.569 | 3.529 | 73.99 | 57.66 | 62.47 | 62.59 | 64.18 |
| c1a_mlp_floor_4.0 | 10.671 | 17.155 | 4.119 | 3.572 | 3.534 | 73.67 | 64.52 | 63.03 | 61.64 | 65.71 |
| c1b_c4_fisher_4.0 | 10.484 | 16.811 | 4.125 | 3.576 | 3.537 | 74.27 | 59.85 | 62.26 | 63.38 | 64.94 |
| c1c_true_fisher_4.0 | 10.491 | 16.841 | 4.122 | 3.574 | 3.534 | 74.32 | 58.80 | 61.89 | 62.98 | 64.50 |
| hadamard_rd_4.0 | 10.135 | 16.333 | 4.125 | 3.625 | 3.595 | 73.56 | 68.64 | 63.13 | 61.96 | 66.82 |
| gptq_rd_4.0 | 9.646 | 15.932 | 4.119 | 3.573 | 3.535 | 74.43 | 59.22 | 63.90 | 63.61 | 65.29 |

| Comparison | piqa | arc_easy | hellaswag | winogrande |
|---|---|---|---|---|
| plain_empirical_rd_4.0 − plain_uniform_4 | -0.4 [-1.8, +0.9] | **-7.1 [-8.7, -5.4]** | **-1.0 [-1.6, -0.4]** | -0.3 [-2.7, +2.1] |
| c1a_mlp_floor_4.0 − plain_uniform_4 | -0.8 [-2.1, +0.6] | -0.2 [-1.8, +1.4] | -0.4 [-1.1, +0.2] | -1.3 [-3.8, +1.3] |
| c1b_c4_fisher_4.0 − plain_uniform_4 | -0.2 [-1.5, +1.1] | **-4.9 [-6.5, -3.3]** | **-1.2 [-1.8, -0.6]** | +0.5 [-1.9, +2.8] |
| c1c_true_fisher_4.0 − plain_uniform_4 | -0.1 [-1.4, +1.2] | **-5.9 [-7.6, -4.3]** | **-1.6 [-2.2, -0.9]** | +0.1 [-2.4, +2.5] |
| hadamard_rd_4.0 − plain_uniform_4 | -0.9 [-2.3, +0.6] | **+3.9 [+2.3, +5.5]** | -0.3 [-1.0, +0.3] | -0.9 [-3.5, +1.6] |
| gptq_rd_4.0 − gptq_uniform_4 | +0.7 [-0.6, +1.9] | **-7.1 [-8.6, -5.5]** | **+0.6 [+0.1, +1.1]** | -0.6 [-2.9, +1.6] |

Average bits: plain_empirical_rd_4.0: gqa_attn 4.43, mlp 3.85; c1a_mlp_floor_4.0: gqa_attn 3.76, mlp 4.07; c1b_c4_fisher_4.0: gqa_attn 4.43, mlp 3.86; c1c_true_fisher_4.0: gqa_attn 4.38, mlp 3.87

Fisher comparison: {"c4fisher/3": {"spearman": 0.991457418578521, "total": 1.868356877542782, "total_wt2_empirical": 2.1086474851199983}, "c4fisher/4": {"spearman": 0.9921937380965664, "total": 0.5191554132415562, "total_wt2_empirical": 0.5825306625433803}, "truefisher/3": {"spearman": 0.9213205938369101, "total": 1.3840219860584322, "total_wt2_empirical": 2.1086474851199983}, "truefisher/4": {"spearman": 0.9354301970690659, "total": 0.380979327381784, "total_wt2_empirical": 0.5825306625433803}}

## C2. Hadamard accuracy and size-matched entropy-rate

### Qwen3

| Run | WT2 PPL | C4 PPL | Fixed bpp | Huffman | rANS | PIQA | ARC-Easy | HellaSwag | WinoGrande | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| plain_fp16 | 9.049 | 14.578 | – | – | – | 75.73 | 68.48 | 66.52 | 64.25 | 68.74 |
| plain_uniform_3 | 49.071 | 79.050 | 3.125 | 2.534 | 2.476 | 65.34 | 51.60 | 46.29 | 51.93 | 53.79 |
| hadamard_uniform_3 | 253.534 | 356.335 | 3.125 | 2.577 | 2.531 | 59.25 | 33.67 | 33.54 | 50.51 | 44.24 |
| plain_empirical_rd_3.0 | 45.279 | 60.921 | 3.125 | 2.553 | 2.467 | 61.32 | 42.17 | 42.25 | 52.17 | 49.48 |
| hadamard_rd_3.0 | 30.770 | 43.450 | 3.122 | 2.597 | 2.518 | 66.00 | 51.98 | 43.98 | 53.43 | 53.85 |
| plain_uniform_4 | 12.171 | 19.945 | 4.125 | 3.582 | 3.546 | 74.43 | 64.73 | 63.44 | 62.90 | 66.38 |
| hadamard_uniform_4 | 12.711 | 21.066 | 4.125 | 3.631 | 3.605 | 71.38 | 65.36 | 59.41 | 62.27 | 64.61 |
| plain_empirical_rd_4.0 | 10.542 | 16.865 | 4.118 | 3.569 | 3.529 | 73.99 | 57.66 | 62.47 | 62.59 | 64.18 |
| hadamard_rd_4.0 | 10.135 | 16.333 | 4.125 | 3.625 | 3.595 | 73.56 | 68.64 | 63.13 | 61.96 | 66.82 |

| Comparison | piqa | arc_easy | hellaswag | winogrande |
|---|---|---|---|---|
| hadamard_uniform_3 − plain_uniform_3 | **-6.1 [-8.6, -3.6]** | **-17.9 [-20.2, -15.6]** | **-12.7 [-13.8, -11.7]** | -1.4 [-5.2, +2.4] |
| hadamard_rd_3.0 − hadamard_uniform_3 | **+6.7 [+4.3, +9.1]** | **+18.3 [+16.1, +20.5]** | **+10.4 [+9.5, +11.4]** | +2.9 [-0.9, +6.7] |
| hadamard_uniform_4 − plain_uniform_4 | **-3.0 [-4.7, -1.4]** | +0.6 [-1.2, +2.4] | **-4.0 [-4.8, -3.3]** | -0.6 [-3.4, +2.2] |
| hadamard_rd_4.0 − hadamard_uniform_4 | **+2.2 [+0.7, +3.6]** | **+3.3 [+1.7, +4.9]** | **+3.7 [+3.1, +4.4]** | -0.3 [-2.9, +2.3] |

| Target rANS bpp | Entropy-rate rANS bpp | Plain WT2 | Entropy WT2 | Change | Plain C4 | Entropy C4 | Change |
|---|---|---|---|---|---|---|---|
| 2.4674 | 2.4671 | 45.279 | 48.340 | +6.8% | 60.921 | 63.933 | +4.9% |
| 3.0009 | 3.0009 | 13.575 | 13.575 | +0.0% | 21.248 | 21.248 | +0.0% |
| 3.5289 | 3.5272 | 10.542 | 10.539 | -0.0% | 16.865 | 16.872 | +0.0% |

| Run | WT2 PPL | C4 PPL | Fixed bpp | Huffman | rANS | PIQA | ARC-Easy | HellaSwag | WinoGrande | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| entropy_matched_3.0 | 48.340 | 63.933 | 3.126 | 2.556 | 2.467 | 60.61 | 41.62 | 41.77 | 51.70 | 48.93 |
| entropy_matched_3.5 | 13.575 | 21.248 | 3.622 | 3.050 | 3.001 | 70.95 | 54.38 | 57.70 | 58.64 | 60.42 |

| Comparison | piqa | arc_easy | hellaswag | winogrande |
|---|---|---|---|---|
| hadamard_rd_3.0 − plain_uniform_3 | +0.7 [-1.5, +2.8] | +0.4 [-1.7, +2.5] | **-2.3 [-3.2, -1.4]** | +1.5 [-2.1, +5.1] |
| hadamard_rd_4.0 − plain_uniform_4 | -0.9 [-2.3, +0.6] | **+3.9 [+2.3, +5.5]** | -0.3 [-1.0, +0.3] | -0.9 [-3.5, +1.6] |
| hadamard_rd_3.0 − plain_empirical_rd_3.0 | **+4.7 [+2.5, +6.9]** | **+9.8 [+7.7, +11.9]** | **+1.7 [+0.9, +2.6]** | +1.3 [-2.3, +4.9] |
| hadamard_rd_4.0 − plain_empirical_rd_4.0 | -0.4 [-1.8, +0.9] | **+11.0 [+9.3, +12.7]** | **+0.7 [+0.1, +1.3]** | -0.6 [-3.2, +2.0] |
| entropy_matched_3.0 − plain_empirical_rd_3.0 | -0.7 [-1.9, +0.5] | -0.5 [-1.7, +0.6] | **-0.5 [-1.0, -0.0]** | -0.5 [-2.4, +1.5] |
| entropy_matched_3.0 − plain_uniform_3 | **-4.7 [-6.8, -2.7]** | **-10.0 [-12.0, -7.9]** | **-4.5 [-5.4, -3.6]** | -0.2 [-3.8, +3.3] |

### LFM3

| Run | WT2 PPL | C4 PPL | Fixed bpp | Huffman | rANS | PIQA | ARC-Easy | HellaSwag | WinoGrande | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| plain_fp16 | 10.227 | 18.048 | – | – | – | 68.50 | 66.37 | 59.07 | 58.64 | 63.15 |
| plain_uniform_3 | 18.082 | 29.198 | 3.125 | 2.533 | 2.476 | 58.81 | 39.60 | 48.95 | 54.70 | 50.52 |
| hadamard_uniform_3 | 15.647 | 25.977 | 3.125 | 2.578 | 2.532 | 62.40 | 46.80 | 50.51 | 56.43 | 54.04 |
| plain_empirical_rd_3.0 | 16.814 | 27.591 | 3.123 | 2.540 | 2.471 | 64.53 | 53.54 | 50.15 | 54.85 | 55.77 |
| hadamard_rd_3.0 | 14.386 | 24.316 | 3.122 | 2.585 | 2.527 | 65.83 | 58.04 | 51.74 | 56.91 | 58.13 |
| plain_uniform_4 | 11.214 | 19.597 | 4.125 | 3.583 | 3.547 | 66.92 | 63.80 | 56.59 | 57.70 | 61.25 |
| hadamard_uniform_4 | 11.046 | 19.084 | 4.125 | 3.631 | 3.606 | 67.08 | 62.63 | 57.25 | 58.64 | 61.40 |
| plain_empirical_rd_4.0 | 11.032 | 19.334 | 4.119 | 3.574 | 3.537 | 67.63 | 64.06 | 57.20 | 59.91 | 62.20 |
| hadamard_rd_4.0 | 10.874 | 18.997 | 4.123 | 3.627 | 3.600 | 68.12 | 65.32 | 57.64 | 58.80 | 62.47 |

| Comparison | piqa | arc_easy | hellaswag | winogrande |
|---|---|---|---|---|
| hadamard_uniform_3 − plain_uniform_3 | **+3.6 [+1.6, +5.6]** | **+7.2 [+5.3, +9.1]** | **+1.6 [+0.8, +2.3]** | +1.7 [-1.4, +4.9] |
| hadamard_rd_3.0 − hadamard_uniform_3 | **+3.4 [+1.6, +5.2]** | **+11.2 [+9.3, +13.1]** | **+1.2 [+0.7, +1.8]** | +0.5 [-2.1, +3.1] |
| hadamard_uniform_4 − plain_uniform_4 | +0.2 [-1.3, +1.6] | -1.2 [-2.6, +0.2] | **+0.7 [+0.1, +1.2]** | +0.9 [-1.4, +3.3] |
| hadamard_rd_4.0 − hadamard_uniform_4 | +1.0 [-0.1, +2.1] | **+2.7 [+1.5, +3.9]** | +0.4 [-0.0, +0.8] | +0.2 [-1.6, +2.0] |

| Target rANS bpp | Entropy-rate rANS bpp | Plain WT2 | Entropy WT2 | Change | Plain C4 | Entropy C4 | Change |
|---|---|---|---|---|---|---|---|
| 2.4705 | 2.4686 | 16.814 | 16.938 | +0.7% | 27.591 | 27.815 | +0.8% |
| 3.0033 | 3.0002 | 12.416 | 12.432 | +0.1% | 21.426 | 21.470 | +0.2% |
| 3.5368 | 3.5368 | 11.032 | 11.032 | +0.0% | 19.334 | 19.334 | +0.0% |

| Run | WT2 PPL | C4 PPL | Fixed bpp | Huffman | rANS | PIQA | ARC-Easy | HellaSwag | WinoGrande | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| entropy_matched_3.0 | 16.938 | 27.815 | 3.121 | 2.540 | 2.469 | 64.58 | 53.54 | 49.89 | 55.64 | 55.91 |
| entropy_matched_3.5 | 12.432 | 21.470 | 3.616 | 3.047 | 3.000 | 66.70 | 60.69 | 54.58 | 56.20 | 59.54 |

| Comparison | piqa | arc_easy | hellaswag | winogrande |
|---|---|---|---|---|
| hadamard_rd_3.0 − plain_uniform_3 | **+7.0 [+4.8, +9.2]** | **+18.4 [+16.3, +20.6]** | **+2.8 [+2.0, +3.5]** | +2.2 [-1.0, +5.4] |
| hadamard_rd_4.0 − plain_uniform_4 | +1.2 [-0.1, +2.5] | **+1.5 [+0.2, +2.9]** | **+1.0 [+0.5, +1.6]** | +1.1 [-1.2, +3.4] |
| hadamard_rd_3.0 − plain_empirical_rd_3.0 | +1.3 [-0.5, +3.2] | **+4.5 [+2.6, +6.4]** | **+1.6 [+0.8, +2.3]** | +2.1 [-1.2, +5.3] |
| hadamard_rd_4.0 − plain_empirical_rd_4.0 | +0.5 [-0.9, +1.9] | +1.3 [-0.1, +2.6] | +0.4 [-0.1, +0.9] | -1.1 [-3.4, +1.2] |
| entropy_matched_3.0 − plain_empirical_rd_3.0 | +0.1 [-1.2, +1.3] | +0.0 [-1.2, +1.2] | -0.3 [-0.7, +0.2] | +0.8 [-1.4, +3.0] |
| entropy_matched_3.0 − plain_uniform_3 | **+5.8 [+3.6, +7.9]** | **+13.9 [+12.0, +15.9]** | **+0.9 [+0.3, +1.6]** | +0.9 [-2.0, +3.9] |

## C3. GPTQ

### Qwen3

| Run | WT2 PPL | C4 PPL | Fixed bpp | Huffman | rANS | PIQA | ARC-Easy | HellaSwag | WinoGrande | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| plain_fp16 | 9.049 | 14.578 | – | – | – | 75.73 | 68.48 | 66.52 | 64.25 | 68.74 |
| gptq_uniform_2 | 5529786.361 | 6886375.600 | 2.125 | 1.614 | 1.379 | – | – | – | – | – |
| gptq_uniform_3 | 18.116 | 37.372 | 3.125 | 2.536 | 2.479 | 65.34 | 49.45 | 46.99 | 54.30 | 54.02 |
| gptq_uniform_4 | 10.170 | 16.834 | 4.125 | 3.583 | 3.547 | 73.78 | 66.29 | 63.30 | 64.25 | 66.90 |
| gptq_rd_2.5 | 316.384 | 1605.397 | 2.622 | 2.083 | 1.926 | – | – | – | – | – |
| gptq_rd_3.0 | 14.476 | 29.868 | 3.119 | 2.546 | 2.469 | 65.29 | 44.36 | 50.94 | 54.22 | 53.70 |
| gptq_rd_3.5 | 10.459 | 17.842 | 3.624 | 3.056 | 3.008 | – | – | – | – | – |
| gptq_rd_4.0 | 9.646 | 15.932 | 4.119 | 3.573 | 3.535 | 74.43 | 59.22 | 63.90 | 63.61 | 65.29 |

| Comparison | piqa | arc_easy | hellaswag | winogrande |
|---|---|---|---|---|
| gptq_rd_3.0 − gptq_uniform_3 | -0.1 [-2.1, +2.0] | **-5.1 [-7.0, -3.1]** | **+3.9 [+3.2, +4.7]** | -0.1 [-3.5, +3.4] |
| gptq_rd_4.0 − gptq_uniform_4 | +0.7 [-0.6, +1.9] | **-7.1 [-8.6, -5.5]** | **+0.6 [+0.1, +1.1]** | -0.6 [-2.9, +1.6] |
| gptq_uniform_3 − plain_uniform_3 | +0.0 [-2.1, +2.1] | **-2.1 [-4.2, -0.1]** | +0.7 [-0.2, +1.6] | +2.4 [-1.2, +5.9] |
| gptq_uniform_4 − plain_uniform_4 | -0.7 [-2.1, +0.8] | +1.6 [-0.1, +3.2] | -0.1 [-0.8, +0.5] | +1.3 [-1.3, +4.0] |

GPTQ distortion ÷ round-to-nearest:

| Bits | Raw output error | Fisher/KL | GPTQ entropy (bits) | Layers worse than RTN |
|---|---|---|---|---|
| 2 | 0.302 | 0.256 | 1.254 | 0 |
| 3 | 0.207 | 0.200 | 2.354 | 0 |
| 4 | 0.160 | 0.163 | 3.422 | 0 |
| 5 | 0.157 | 0.157 | 4.459 | 0 |
| 6 | 0.158 | 0.132 | 5.476 | 0 |
| 8 | 0.152 | 0.083 | 7.481 | 0 |

### LFM3

| Run | WT2 PPL | C4 PPL | Fixed bpp | Huffman | rANS | PIQA | ARC-Easy | HellaSwag | WinoGrande | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| plain_fp16 | 10.227 | 18.048 | – | – | – | 68.50 | 66.37 | 59.07 | 58.64 | 63.15 |
| gptq_uniform_2 | 2036.101 | 4931.666 | 2.125 | 1.616 | 1.381 | – | – | – | – | – |
| gptq_uniform_3 | 12.815 | 23.342 | 3.125 | 2.535 | 2.479 | 63.87 | 50.13 | 51.50 | 56.20 | 55.42 |
| gptq_uniform_4 | 10.615 | 18.872 | 4.125 | 3.583 | 3.547 | 68.61 | 68.73 | 57.75 | 58.72 | 63.45 |
| gptq_rd_2.5 | 22.340 | 45.950 | 2.618 | 2.071 | 1.922 | – | – | – | – | – |
| gptq_rd_3.0 | 12.624 | 22.919 | 3.120 | 2.537 | 2.472 | 64.42 | 55.68 | 52.08 | 55.17 | 56.84 |
| gptq_rd_3.5 | 11.160 | 19.985 | 3.624 | 3.057 | 3.011 | – | – | – | – | – |
| gptq_rd_4.0 | 10.582 | 18.833 | 4.116 | 3.573 | 3.535 | 69.42 | 67.21 | 57.99 | 58.80 | 63.36 |

| Comparison | piqa | arc_easy | hellaswag | winogrande |
|---|---|---|---|---|
| gptq_rd_3.0 − gptq_uniform_3 | +0.5 [-0.9, +2.0] | **+5.6 [+4.1, +7.0]** | **+0.6 [+0.1, +1.1]** | -1.0 [-3.3, +1.2] |
| gptq_rd_4.0 − gptq_uniform_4 | +0.8 [-0.2, +1.8] | **-1.5 [-2.6, -0.4]** | +0.2 [-0.1, +0.6] | +0.1 [-1.4, +1.6] |
| gptq_uniform_3 − plain_uniform_3 | **+5.1 [+3.0, +7.1]** | **+10.5 [+8.5, +12.5]** | **+2.5 [+1.9, +3.2]** | +1.5 [-1.6, +4.6] |
| gptq_uniform_4 − plain_uniform_4 | **+1.7 [+0.3, +3.1]** | **+4.9 [+3.5, +6.3]** | **+1.2 [+0.6, +1.7]** | +1.0 [-1.2, +3.2] |

GPTQ distortion ÷ round-to-nearest:

| Bits | Raw output error | Fisher/KL | GPTQ entropy (bits) | Layers worse than RTN |
|---|---|---|---|---|
| 2 | 0.530 | 0.468 | 1.256 | 0 |
| 3 | 0.485 | 0.434 | 2.354 | 0 |
| 4 | 0.476 | 0.420 | 3.422 | 0 |
| 5 | 0.475 | 0.423 | 4.460 | 0 |
| 6 | 0.474 | 0.420 | 5.477 | 0 |
| 8 | 0.475 | 0.420 | 7.481 | 0 |

## C4. Drift by depth and bootstrap intervals

Relative hidden-state change after the first, middle and last block (8 WT2 test chunks).

| Model | Run | Frobenius first | middle | last | Median token first | middle | last |
|---|---|---|---|---|---|---|---|
| qwen3 | uniform_3 | 0.294 | 0.326 | 0.617 | 0.285 | 0.615 | 0.595 |
| qwen3 | empirical_rd_2.5 | 0.318 | 0.575 | 0.952 | 0.305 | 1.124 | 0.960 |
| qwen3 | empirical_rd_3.0 | 0.318 | 0.357 | 0.585 | 0.305 | 0.683 | 0.547 |
| qwen3 | empirical_rd_4.0 | 0.135 | 0.151 | 0.240 | 0.130 | 0.297 | 0.215 |
| lfm3 | uniform_3 | 0.248 | 0.557 | 0.568 | 0.233 | 0.557 | 0.548 |
| lfm3 | empirical_rd_2.5 | 0.201 | 0.929 | 0.872 | 0.189 | 0.940 | 0.864 |
| lfm3 | empirical_rd_3.0 | 0.154 | 0.581 | 0.536 | 0.140 | 0.583 | 0.513 |
| lfm3 | empirical_rd_4.0 | 0.072 | 0.254 | 0.242 | 0.065 | 0.253 | 0.228 |

Paired bootstrap on per-chunk NLL (64 chunks, 10,000 resamples). Negative means the first run is better.

| Model | Comparison | Data | PPL change | 95% interval | Excludes zero | Chunks better |
|---|---|---|---|---|---|---|
| Qwen3 | plain_empirical_rd_3.0 − plain_uniform_3 | WT2 | -7.73% | [-10.26%, -4.96%] | yes | 51/64 |
| Qwen3 | plain_empirical_rd_3.0 − plain_uniform_3 | C4 | -22.93% | [-24.81%, -20.89%] | yes | 61/64 |
| Qwen3 | gptq_rd_3.0 − gptq_uniform_3 | WT2 | -20.09% | [-21.07%, -19.13%] | yes | 64/64 |
| Qwen3 | gptq_rd_3.0 − gptq_uniform_3 | C4 | -20.08% | [-21.80%, -18.37%] | yes | 63/64 |
| Qwen3 | gptq_uniform_3 − plain_uniform_3 | WT2 | -63.08% | [-63.96%, -62.18%] | yes | 64/64 |
| Qwen3 | gptq_uniform_3 − plain_uniform_3 | C4 | -52.72% | [-54.01%, -51.37%] | yes | 64/64 |
| Qwen3 | hadamard_rd_3.0 − plain_empirical_rd_3.0 | WT2 | -32.04% | [-33.52%, -30.51%] | yes | 64/64 |
| Qwen3 | hadamard_rd_3.0 − plain_empirical_rd_3.0 | C4 | -28.68% | [-29.96%, -27.37%] | yes | 64/64 |
| Qwen3 | entropy_matched_3.0 − plain_empirical_rd_3.0 | WT2 | +6.76% | [+6.11%, +7.50%] | yes | 0/64 |
| Qwen3 | entropy_matched_3.0 − plain_empirical_rd_3.0 | C4 | +4.95% | [+4.37%, +5.53%] | yes | 0/64 |
| Qwen3 | c1a_mlp_floor_3.0 − plain_uniform_3 | WT2 | +91.54% | [+84.32%, +99.33%] | yes | 0/64 |
| Qwen3 | c1a_mlp_floor_3.0 − plain_uniform_3 | C4 | +48.13% | [+44.23%, +52.27%] | yes | 0/64 |
| Qwen3 | c1a_mlp_floor_3.0 − plain_empirical_rd_3.0 | WT2 | +107.58% | [+101.55%, +114.15%] | yes | 0/64 |
| Qwen3 | c1a_mlp_floor_3.0 − plain_empirical_rd_3.0 | C4 | +92.21% | [+86.85%, +97.79%] | yes | 0/64 |
| Qwen3 | c1b_c4_fisher_3.0 − plain_uniform_3 | WT2 | -12.77% | [-14.87%, -10.54%] | yes | 57/64 |
| Qwen3 | c1b_c4_fisher_3.0 − plain_uniform_3 | C4 | -26.19% | [-27.97%, -24.22%] | yes | 64/64 |
| Qwen3 | c1b_c4_fisher_3.0 − plain_empirical_rd_3.0 | WT2 | -5.47% | [-6.58%, -4.38%] | yes | 56/64 |
| Qwen3 | c1b_c4_fisher_3.0 − plain_empirical_rd_3.0 | C4 | -4.22% | [-4.97%, -3.47%] | yes | 58/64 |
| Qwen3 | c1c_true_fisher_3.0 − plain_uniform_3 | WT2 | -10.64% | [-13.10%, -8.13%] | yes | 54/64 |
| Qwen3 | c1c_true_fisher_3.0 − plain_uniform_3 | C4 | -22.29% | [-24.21%, -20.36%] | yes | 64/64 |
| Qwen3 | c1c_true_fisher_3.0 − plain_empirical_rd_3.0 | WT2 | -3.16% | [-4.94%, -1.34%] | yes | 45/64 |
| Qwen3 | c1c_true_fisher_3.0 − plain_empirical_rd_3.0 | C4 | +0.84% | [-0.77%, +2.47%] | no | 30/64 |
| Qwen3 | plain_empirical_rd_4.0 − plain_uniform_4 | WT2 | -13.39% | [-14.00%, -12.77%] | yes | 64/64 |
| Qwen3 | plain_empirical_rd_4.0 − plain_uniform_4 | C4 | -15.44% | [-16.06%, -14.82%] | yes | 64/64 |
| Qwen3 | gptq_rd_4.0 − gptq_uniform_4 | WT2 | -5.15% | [-5.50%, -4.81%] | yes | 64/64 |
| Qwen3 | gptq_rd_4.0 − gptq_uniform_4 | C4 | -5.36% | [-5.81%, -4.97%] | yes | 64/64 |
| Qwen3 | gptq_uniform_4 − plain_uniform_4 | WT2 | -16.44% | [-17.11%, -15.76%] | yes | 64/64 |
| Qwen3 | gptq_uniform_4 − plain_uniform_4 | C4 | -15.60% | [-16.38%, -14.73%] | yes | 63/64 |
| Qwen3 | hadamard_rd_4.0 − plain_empirical_rd_4.0 | WT2 | -3.86% | [-4.31%, -3.43%] | yes | 63/64 |
| Qwen3 | hadamard_rd_4.0 − plain_empirical_rd_4.0 | C4 | -3.16% | [-3.62%, -2.71%] | yes | 63/64 |
| Qwen3 | entropy_matched_4.0 − plain_empirical_rd_4.0 | WT2 | -0.03% | [-0.06%, +0.00%] | no | 36/64 |
| Qwen3 | entropy_matched_4.0 − plain_empirical_rd_4.0 | C4 | +0.04% | [+0.00%, +0.07%] | yes | 28/64 |
| Qwen3 | c1a_mlp_floor_4.0 − plain_uniform_4 | WT2 | -12.33% | [-12.98%, -11.67%] | yes | 64/64 |
| Qwen3 | c1a_mlp_floor_4.0 − plain_uniform_4 | C4 | -13.99% | [-14.54%, -13.44%] | yes | 64/64 |
| Qwen3 | c1a_mlp_floor_4.0 − plain_empirical_rd_4.0 | WT2 | +1.22% | [+0.80%, +1.63%] | yes | 15/64 |
| Qwen3 | c1a_mlp_floor_4.0 − plain_empirical_rd_4.0 | C4 | +1.72% | [+1.36%, +2.07%] | yes | 8/64 |
| Qwen3 | c1b_c4_fisher_4.0 − plain_uniform_4 | WT2 | -13.86% | [-14.46%, -13.25%] | yes | 64/64 |
| Qwen3 | c1b_c4_fisher_4.0 − plain_uniform_4 | C4 | -15.71% | [-16.32%, -15.13%] | yes | 64/64 |
| Qwen3 | c1b_c4_fisher_4.0 − plain_empirical_rd_4.0 | WT2 | -0.54% | [-0.66%, -0.44%] | yes | 56/64 |
| Qwen3 | c1b_c4_fisher_4.0 − plain_empirical_rd_4.0 | C4 | -0.32% | [-0.42%, -0.22%] | yes | 51/64 |
| Qwen3 | c1c_true_fisher_4.0 − plain_uniform_4 | WT2 | -13.80% | [-14.39%, -13.19%] | yes | 64/64 |
| Qwen3 | c1c_true_fisher_4.0 − plain_uniform_4 | C4 | -15.56% | [-16.16%, -14.99%] | yes | 64/64 |
| Qwen3 | c1c_true_fisher_4.0 − plain_empirical_rd_4.0 | WT2 | -0.48% | [-0.67%, -0.28%] | yes | 48/64 |
| Qwen3 | c1c_true_fisher_4.0 − plain_empirical_rd_4.0 | C4 | -0.15% | [-0.41%, +0.08%] | no | 34/64 |
| LFM3 | plain_empirical_rd_3.0 − plain_uniform_3 | WT2 | -7.01% | [-8.72%, -5.57%] | yes | 62/64 |
| LFM3 | plain_empirical_rd_3.0 − plain_uniform_3 | C4 | -5.51% | [-6.50%, -4.57%] | yes | 61/64 |
| LFM3 | gptq_rd_3.0 − gptq_uniform_3 | WT2 | -1.50% | [-2.91%, -0.28%] | yes | 50/64 |
| LFM3 | gptq_rd_3.0 − gptq_uniform_3 | C4 | -1.81% | [-3.00%, -1.03%] | yes | 54/64 |
| LFM3 | gptq_uniform_3 − plain_uniform_3 | WT2 | -29.12% | [-30.24%, -27.86%] | yes | 64/64 |
| LFM3 | gptq_uniform_3 − plain_uniform_3 | C4 | -20.06% | [-21.14%, -18.81%] | yes | 63/64 |
| LFM3 | hadamard_rd_3.0 − plain_empirical_rd_3.0 | WT2 | -14.44% | [-15.72%, -13.14%] | yes | 63/64 |
| LFM3 | hadamard_rd_3.0 − plain_empirical_rd_3.0 | C4 | -11.87% | [-12.62%, -11.12%] | yes | 64/64 |
| LFM3 | entropy_matched_3.0 − plain_empirical_rd_3.0 | WT2 | +0.74% | [+0.43%, +1.03%] | yes | 18/64 |
| LFM3 | entropy_matched_3.0 − plain_empirical_rd_3.0 | C4 | +0.81% | [+0.62%, +1.01%] | yes | 11/64 |
| LFM3 | plain_empirical_rd_4.0 − plain_uniform_4 | WT2 | -1.63% | [-2.01%, -1.27%] | yes | 60/64 |
| LFM3 | plain_empirical_rd_4.0 − plain_uniform_4 | C4 | -1.34% | [-1.67%, -1.05%] | yes | 57/64 |
| LFM3 | gptq_rd_4.0 − gptq_uniform_4 | WT2 | -0.31% | [-0.55%, -0.13%] | yes | 40/64 |
| LFM3 | gptq_rd_4.0 − gptq_uniform_4 | C4 | -0.21% | [-0.34%, -0.06%] | yes | 43/64 |
| LFM3 | gptq_uniform_4 − plain_uniform_4 | WT2 | -5.34% | [-5.74%, -4.97%] | yes | 64/64 |
| LFM3 | gptq_uniform_4 − plain_uniform_4 | C4 | -3.70% | [-4.10%, -3.33%] | yes | 64/64 |
| LFM3 | hadamard_rd_4.0 − plain_empirical_rd_4.0 | WT2 | -1.43% | [-1.81%, -1.06%] | yes | 51/64 |
| LFM3 | hadamard_rd_4.0 − plain_empirical_rd_4.0 | C4 | -1.74% | [-2.07%, -1.44%] | yes | 60/64 |
| LFM3 | entropy_matched_4.0 − plain_empirical_rd_4.0 | WT2 | +0.00% | [+0.00%, +0.00%] | no | 0/64 |
| LFM3 | entropy_matched_4.0 − plain_empirical_rd_4.0 | C4 | +0.00% | [+0.00%, +0.00%] | no | 0/64 |
| Qwen3 | hadamard_rd_3.0 − hadamard_uniform_3 | WT2 | -87.86% | [-88.55%, -87.17%] | yes | 64/64 |
| Qwen3 | hadamard_rd_3.0 − hadamard_uniform_3 | C4 | -87.81% | [-88.48%, -87.11%] | yes | 64/64 |
| Qwen3 | hadamard_uniform_3 − plain_uniform_3 | WT2 | +416.67% | [+385.40%, +450.19%] | yes | 0/64 |
| Qwen3 | hadamard_uniform_3 − plain_uniform_3 | C4 | +350.77% | [+325.53%, +378.29%] | yes | 0/64 |
| Qwen3 | hadamard_rd_4.0 − hadamard_uniform_4 | WT2 | -20.27% | [-20.77%, -19.76%] | yes | 64/64 |
| Qwen3 | hadamard_rd_4.0 − hadamard_uniform_4 | C4 | -22.47% | [-23.46%, -21.52%] | yes | 64/64 |
| Qwen3 | hadamard_uniform_4 − plain_uniform_4 | WT2 | +4.43% | [+3.72%, +5.17%] | yes | 5/64 |
| Qwen3 | hadamard_uniform_4 − plain_uniform_4 | C4 | +5.62% | [+4.50%, +6.90%] | yes | 5/64 |
| LFM3 | hadamard_rd_3.0 − hadamard_uniform_3 | WT2 | -8.06% | [-9.06%, -7.23%] | yes | 64/64 |
| LFM3 | hadamard_rd_3.0 − hadamard_uniform_3 | C4 | -6.39% | [-7.02%, -5.83%] | yes | 64/64 |
| LFM3 | hadamard_uniform_3 − plain_uniform_3 | WT2 | -13.46% | [-14.73%, -12.06%] | yes | 63/64 |
| LFM3 | hadamard_uniform_3 − plain_uniform_3 | C4 | -11.03% | [-12.03%, -10.10%] | yes | 64/64 |
| LFM3 | hadamard_rd_4.0 − hadamard_uniform_4 | WT2 | -1.56% | [-1.88%, -1.29%] | yes | 62/64 |
| LFM3 | hadamard_rd_4.0 − hadamard_uniform_4 | C4 | -0.45% | [-0.71%, -0.16%] | yes | 44/64 |
| LFM3 | hadamard_uniform_4 − plain_uniform_4 | WT2 | -1.50% | [-1.96%, -1.05%] | yes | 51/64 |
| LFM3 | hadamard_uniform_4 − plain_uniform_4 | C4 | -2.62% | [-3.04%, -2.24%] | yes | 63/64 |
