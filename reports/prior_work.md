# Prior work on rate-distortion views of LLM quantization

The information-theoretic lens on LLM weight quantization is already published, and so is each major component of this project. What I did not find elsewhere is narrower: a layer-by-layer audit of Bennett's formula at fixed bits versus measured entropy, and a matched comparison of allocation behaviour between a pure transformer and a convolution/attention hybrid.

## Published components

| Component of this project | Closest prior work | Overlap |
|---|---|---|
| Rate-distortion framing with closed-form allocation from gradient and weight variance | [Young 2025](https://doi.org/10.48550/arXiv.2505.03031) (Radio, ICML 2025) | Near-complete |
| Activation trace times output-gradient trace as layer sensitivity | [Lee 2026](https://doi.org/10.48550/arXiv.2607.07964) (KronQ, COLM 2026) | Near-complete for the closed-form score |
| Gradient-weighted output error minimised under an average-bit budget, on a hybrid model | [NVIDIA 2026](https://doi.org/10.48550/arXiv.2610.38095) (Nemotron 3.5, AutoQuant section) | Near-complete for the discrete allocator |
| Lagrangian on entropy rate instead of bit-width | [Putzky 2026](https://doi.org/10.48550/arXiv.2601.22787) (EntQuant, ICML 2026); [Ryu 2025](https://doi.org/10.48550/arXiv.2510.11234) (NWC) | High; both use a different rate proxy or a learned model |
| Information-theoretic bound plus entropy-coded codes | [Lifar 2026](https://doi.org/10.48550/arXiv.2603.04956) (WaterSIC) | High within a layer; no loss-weighted cross-layer allocation seen |
| rANS near the Shannon limit on quantized weights | [Tan 2026](https://doi.org/10.48550/arXiv.2606.15789) (ISCA 2026) | Near-complete |
| Hadamard rotation reduces kurtosis | [Ryu 2025](https://doi.org/10.48550/arXiv.2510.11234) | High |
| Allocation with the wrong distortion model is worse than uniform | [Zuo 2026](https://doi.org/10.48550/arXiv.2605.06675) (RateQuant, KV cache); [HosseinpourFardi 2026](https://doi.org/10.48550/arXiv.2609.34866) | Same lesson, different setting |
| Per-operator sensitivity of LFM3-1.7B | [Marie 2026](https://kaitchup.substack.com/p/lfm3-17b-quantization-below-1-gb) (blog, post-trained model) | Partial |

An older line did rate-distortion-optimised, entropy-coded, diagonal-Fisher weight coding before LLMs: DeepCABAC (Wiedemann 2019), described in the survey by [Jokar 2026](https://doi.org/10.48550/arXiv.2608.25188).

## Remaining openings

1. **Bennett audit at two rates.** Radio uses the high-rate formula but does not compare predicted with measured distortion or analyse index entropy.
2. **Matched transformer versus tri-hybrid.** Nemotron's section ranks operator families for one Mamba hybrid; the LFM3 blog covers one model. Neither compares objectives across two architectures.
3. **Objective reversal.** Raw output error starves LFM3 attention at 2 bits and Fisher weighting reverses it. No source read here shows this for a convolution/attention hybrid.
4. **Architecture-dependent response to rotation and to Fisher allocation.** Preliminary, from this project's own overnight run.

Coverage: except for Nemotron 3.5, HosseinpourFardi 2026, Wang 2026 and Jokar 2026, whose relevant sections were read in their own text, the papers came as automatic summaries of their full text, some cut off, so check an exact number against the paper before reusing it. Preprints from the last few weeks may be missing.
