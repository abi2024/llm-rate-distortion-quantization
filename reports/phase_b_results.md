# Phase B results

> **Superseded in part.** The entropy-rate gain in B1 was estimated by interpolating between sizes. Phase C re-ran it at matched file size and found no gain on either model. See [phase_c_results.md](phase_c_results.md).

Run finished Mon Dec 21, 2026, 8:59 PM ET. All steps passed on the first try; the three raw-error baseline files are unchanged by checksum. PPL uses 64 x 2048-token chunks. All sizes are effective bits per weight and include 0.125 for scales; coded sizes also include tables. Quantizer: symmetric round-to-nearest, GPTQ-style grid, group 128. Objective: Fisher/KL.

FP16 reference PPL (WT2 / C4): Qwen3 9.049 / 14.578, LFM3 10.227 / 18.048.

## B1. Entropy-rate allocation

R here is the Shannon entropy of the weights, not fixed bits, so compare by rANS size.

| Model | R (entropy) | WT2 PPL | C4 PPL | Fixed | Huffman | rANS | WT2 ratio |
|---|---|---|---|---|---|---|---|
| Qwen3 | 2.5 | 22.234 | 33.068 | 3.269 | 2.690 | 2.624 | 2.457 |
| Qwen3 | 3.0 | 12.442 | 19.587 | 3.737 | 3.170 | 3.123 | 1.375 |
| Qwen3 | 3.5 | 10.240 | 16.426 | 4.205 | 3.661 | 3.623 | 1.132 |
| LFM3 | 2.5 | 14.687 | 24.443 | 3.264 | 2.680 | 2.623 | 1.436 |
| LFM3 | 3.0 | 12.016 | 20.803 | 3.733 | 3.169 | 3.125 | 1.175 |
| LFM3 | 3.5 | 10.960 | 19.193 | 4.196 | 3.654 | 3.617 | 1.072 |

Against plain Fisher + rANS at the same rANS size (interpolated in log PPL between measured points, which tends to overstate the gain):

| Model | Size | Entropy-rate PPL | Plain Fisher PPL (interpolated) | Change |
|---|---|---|---|---|
| Qwen3 | 2.624 | 22.23 | 31.78 | -30.0% |
| Qwen3 | 3.123 | 12.44 | 12.81 | -2.9% |
| LFM3 | 2.623 | 14.69 | 15.42 | -4.7% |
| LFM3 | 3.125 | 12.02 | 12.09 | -0.6% |

## B2. Hadamard rotation (block 128)

| Model | Run | WT2 PPL | C4 PPL | Fixed | Huffman | rANS | WT2 ratio |
|---|---|---|---|---|---|---|---|
| Qwen3 | uniform_3 | 253.534 | 356.335 | 3.125 | 2.577 | 2.531 | 28.017 |
| Qwen3 | uniform_4 | 12.711 | 21.066 | 4.125 | 3.631 | 3.605 | 1.405 |
| Qwen3 | gaussian_rwf_2.5 | 1436.644 | 1238.931 | 2.619 | 2.130 | 1.963 | 158.755 |
| Qwen3 | empirical_rd_2.5 | 1486.721 | 1435.791 | 2.618 | 2.125 | 1.964 | 164.289 |
| Qwen3 | gaussian_rwf_3.0 | 32.874 | 45.371 | 3.125 | 2.605 | 2.519 | 3.633 |
| Qwen3 | empirical_rd_3.0 | 30.770 | 43.450 | 3.122 | 2.597 | 2.518 | 3.400 |
| Qwen3 | gaussian_rwf_3.5 | 12.244 | 19.280 | 3.622 | 3.096 | 3.058 | 1.353 |
| Qwen3 | empirical_rd_3.5 | 12.271 | 19.286 | 3.624 | 3.098 | 3.060 | 1.356 |
| Qwen3 | gaussian_rwf_4.0 | 10.240 | 16.444 | 4.116 | 3.615 | 3.586 | 1.132 |
| Qwen3 | empirical_rd_4.0 | 10.135 | 16.333 | 4.125 | 3.625 | 3.595 | 1.120 |
| LFM3 | uniform_3 | 15.647 | 25.977 | 3.125 | 2.578 | 2.532 | 1.530 |
| LFM3 | uniform_4 | 11.046 | 19.084 | 4.125 | 3.631 | 3.606 | 1.080 |
| LFM3 | gaussian_rwf_2.5 | 34.900 | 52.101 | 2.621 | 2.118 | 1.973 | 3.413 |
| LFM3 | empirical_rd_2.5 | 33.810 | 50.718 | 2.625 | 2.118 | 1.979 | 3.306 |
| LFM3 | gaussian_rwf_3.0 | 14.495 | 24.607 | 3.121 | 2.589 | 2.524 | 1.417 |
| LFM3 | empirical_rd_3.0 | 14.386 | 24.316 | 3.122 | 2.585 | 2.527 | 1.407 |
| LFM3 | gaussian_rwf_3.5 | 11.872 | 20.567 | 3.617 | 3.095 | 3.058 | 1.161 |
| LFM3 | empirical_rd_3.5 | 11.831 | 20.502 | 3.623 | 3.102 | 3.065 | 1.157 |
| LFM3 | gaussian_rwf_4.0 | 10.873 | 19.009 | 4.118 | 3.621 | 3.593 | 1.063 |
| LFM3 | empirical_rd_4.0 | 10.874 | 18.997 | 4.123 | 3.627 | 3.600 | 1.063 |

Rotation alone (no quantization) leaves PPL unchanged on both models.

Raw kurtosis, min / median / max (3 = Gaussian):

| Group | Before | After | Within 128-weight groups, after (median) |
|---|---|---|---|
| Qwen3 all | 3.23 / 3.93 / 13.02 | 3.03 / 3.45 / 13.08 | 2.89 |
| LFM3 all | 3.12 / 4.58 / 62.06 | 3.01 / 3.19 / 27.18 | 2.89 |
| LFM3 conv.out_proj | 6.18 / 22.63 / 62.06 | 3.23 / 5.09 / 27.18 | 2.88 |
| LFM3 global_attn | 3.12 / 5.33 / 12.51 | 3.02 / 4.11 / 21.73 | 2.89 |

Total Fisher distortion, rotated / unrotated, all layers at the same bits:

| Model | 2-bit | 3-bit | 4-bit | 5-bit | 6-bit | 8-bit |
|---|---|---|---|---|---|---|
| Qwen3 | 3.679 | 3.157 | 2.567 | 2.440 | 1.852 | 0.769 |
| LFM3 | 0.856 | 0.794 | 0.752 | 0.752 | 0.742 | 0.743 |

Gaussian RWF PPL / Empirical R-D PPL (1.0 = no gap):

| Model | Weights | R=2.5 | R=3.0 | R=3.5 | R=4.0 |
|---|---|---|---|---|---|
| Qwen3 | plain | 1.428 | 1.833 | 0.991 | 1.011 |
| Qwen3 | Hadamard | 0.966 | 1.068 | 0.998 | 1.010 |
| LFM3 | plain | 1.062 | 1.049 | 1.008 | 1.001 |
| LFM3 | Hadamard | 1.032 | 1.008 | 1.003 | 1.000 |

## B3. Zero-shot lm-eval, unrotated Gate 3B allocations

Accuracy in %. PIQA, ARC-Easy and HellaSwag use acc_norm; WinoGrande uses acc. Questions: 1838 / 2376 / 10042 / 1267.

| Model | Config | PIQA | ARC-Easy | HellaSwag | WinoGrande | Mean |
|---|---|---|---|---|---|---|
| Qwen3 | fp16 | 75.73 | 68.48 | 66.52 | 64.25 | 68.74 |
| Qwen3 | uniform_3 | 65.34 | 51.60 | 46.29 | 51.93 | 53.79 |
| Qwen3 | gaussian_rwf_3.0 | 57.89 | 37.46 | 38.16 | 49.96 | 45.87 |
| Qwen3 | empirical_rd_3.0 | 61.32 | 42.17 | 42.25 | 52.17 | 49.48 |
| Qwen3 | uniform_4 | 74.43 | 64.73 | 63.44 | 62.90 | 66.38 |
| Qwen3 | empirical_rd_4.0 | 73.99 | 57.66 | 62.47 | 62.59 | 64.18 |
| LFM3 | fp16 | 68.50 | 66.37 | 59.07 | 58.64 | 63.15 |
| LFM3 | uniform_3 | 58.81 | 39.60 | 48.95 | 54.70 | 50.52 |
| LFM3 | gaussian_rwf_3.0 | 62.30 | 50.08 | 49.90 | 54.62 | 54.22 |
| LFM3 | empirical_rd_3.0 | 64.53 | 53.54 | 50.15 | 54.85 | 55.77 |
| LFM3 | uniform_4 | 66.92 | 63.80 | 56.59 | 57.70 | 61.25 |
| LFM3 | empirical_rd_4.0 | 67.63 | 64.06 | 57.20 | 59.91 | 62.20 |

Empirical R-D minus uniform, accuracy points, paired by question, 95% interval (not corrected for 16 comparisons):

| Task | Qwen3 R=3 | Qwen3 R=4 | LFM3 R=3 | LFM3 R=4 |
|---|---|---|---|---|
| PIQA | -4.0 [-6.1, -2.0] | -0.4 [-1.8, +0.9] | +5.7 [+3.6, +7.8] | +0.7 [-0.5, +2.0] |
| ARC-Easy | -9.4 [-11.5, -7.4] | -7.1 [-8.7, -5.4] | +13.9 [+12.0, +15.9] | +0.3 [-1.0, +1.5] |
| HellaSwag | -4.0 [-4.9, -3.1] | -1.0 [-1.6, -0.4] | +1.2 [+0.6, +1.8] | +0.6 [+0.1, +1.1] |
| WinoGrande | +0.2 [-3.4, +3.8] | -0.3 [-2.7, +2.1] | +0.2 [-2.8, +3.1] | +2.2 [+0.4, +4.0] |

The Qwen3 ARC-Easy loss also appears with un-normalised accuracy: -10.5 at R=3 and -4.2 at R=4.

## Lossless check

Every rANS stream was decoded in full and matched: B1 385 (Qwen3) + 296 (LFM3), B2 591 + 432.

## Not measured

- Downstream accuracy for the entropy-rate and Hadamard models.
- Any GPTQ or AWQ baseline.
- Why Qwen3 loses downstream accuracy, or why rotation raises its distortion.
- Uncertainty on perplexity.
