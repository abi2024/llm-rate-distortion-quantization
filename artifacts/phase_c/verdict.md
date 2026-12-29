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
