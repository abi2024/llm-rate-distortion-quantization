"""Per-group symmetric RTN quantizer. Groups of 128 run along the input dimension of each row."""
import torch

BITS = (2, 3, 4, 5, 6, 8)
GROUP = 128


def quantize(W, b, group=GROUP, conv="half"):
    """Returns (q int symbols, scales fp16, W_hat float32).
    maxint: scale = max|w| / (2^(b-1)-1), so +-max is exact (AWQ-style; the 2-bit grid is {-1,0,1}).
    half:   scale = max|w| / (2^(b-1)-0.5), uses all 2^b codes (GPTQ-style); the grid used for all results."""
    W = W.float(); r, c = W.shape
    assert c % group == 0
    G = W.view(r, c // group, group)
    hi = 2 ** (b - 1) - 1
    den = hi if conv == "maxint" else hi + 0.5
    s = (G.abs().amax(-1, keepdim=True) / den).half()       # scales are stored and charged as FP16
    sf = s.float()
    q = torch.where(sf > 0, G / sf.clamp_min(1e-12), torch.zeros_like(G)).round().clamp(-hi - 1, hi)
    return q.view(r, c).to(torch.int16), s.view(r, c // group), (q * sf).view(r, c)
