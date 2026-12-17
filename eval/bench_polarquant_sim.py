"""Quantitative simulation of KV Cache Quantization on Qwen3.8-27B (head_dim=256).

Compares on heavy-tailed Transformer K/V tensors (matching real RoPE + attention sink outliers):
  1. FP16 / BF16 (baseline, 64 KiB/tok)
  2. FP8 E4M3 (32 KiB/tok)
  3. FP8 E5M2 (32 KiB/tok)
  4. Q8_0 (34 KiB/tok)
  5. Plain Q4_0 (18 KiB/tok — no rotation)
  6. llama.cpp Hadamard + Q4_0 (18 KiB/tok — PR #21038)
  7. PolarQuant 4-bit: Randomized Rademacher Hadamard + IQ4_NL Lloyd-Max LUT (18 KiB/tok)
  8. TurboQuant 4+1-bit: PolarQuant 4-bit + QJL 1-bit unbiased residual (20 KiB/tok)
  9. TurboQuant 3+1-bit: Randomized Hadamard + 3-bit Lloyd-Max + QJL 1-bit (16 KiB/tok)

Metrics:
  - Inner-product relative MSE & Bias on <q, k>
  - Softmax Attention KL-Divergence (against FP32 ground truth) over N=4096 keys with 1 buried needle
  - Top-1 Needle Retrieval Accuracy across 50 trials
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

# llama.cpp IQ4_NL exact 16-level non-linear Gaussian codebook (normalized to [-1, 1])
KVALUES_IQ4NL = torch.tensor(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=torch.float32,
) / 127.0

# Optimal 3-bit (8-level) Lloyd-Max centroids for N(0, 1)
LLOYD3_N01 = torch.tensor(
    [-2.1520, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1520],
    dtype=torch.float32,
)
# Optimal 4-bit (16-level) Lloyd-Max centroids for N(0, 1)
LLOYD4_N01 = torch.tensor(
    [
        -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
         0.1284,  0.3881,  0.6568,  0.9424,  1.2562,  1.6180,  2.0690,  2.7326,
    ],
    dtype=torch.float32,
)


def make_hadamard(n: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def quant_q4_0_blocks(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    shape = x.shape
    xb = x.reshape(-1, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    d = amax / 7.0
    q = (xb / d).round().clamp(-8.0, 7.0)
    return (q * d).reshape(shape)


def quant_q8_0_blocks(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    shape = x.shape
    xb = x.reshape(-1, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    d = amax / 127.0
    q = (xb / d).round().clamp(-127.0, 127.0)
    return (q * d).reshape(shape)


def quant_iq4_nl_blocks(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    shape = x.shape
    xb = x.reshape(-1, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    xn = xb / amax  # in [-1, 1]
    # Nearest codebook entry in KVALUES_IQ4NL
    idx = (xn.unsqueeze(-1) - KVALUES_IQ4NL).abs().argmin(dim=-1)
    return (KVALUES_IQ4NL[idx] * amax).reshape(shape)


def quant_lloyd_sphere(x: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """PolarQuant / TurboQuant Stage 1: normalize per head vector by RMS, map to N(0,1) Lloyd-Max."""
    rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    xn = x / rms
    idx = (xn.unsqueeze(-1) - codebook).abs().argmin(dim=-1)
    return codebook[idx] * rms


def quant_fp8(x: torch.Tensor, dtype: torch.dtype, max_val: float) -> torch.Tensor:
    # Per-head scalar scale matching SGLang FP8 KV
    sc = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / max_val
    return (x / sc).clamp(-max_val, max_val).to(dtype).float() * sc


def simulate():
    torch.manual_seed(2026)
    D = 256
    N_KEYS = 4096
    N_TRIALS = 40

    H = make_hadamard(D)
    signs_p = (torch.randint(0, 2, (D,), dtype=torch.float32) * 2.0 - 1.0)
    R_rand = H * signs_p.unsqueeze(0)  # Orthogonal: R_rand @ R_rand.T == I
    signs_qjl = (torch.randint(0, 2, (D,), dtype=torch.float32) * 2.0 - 1.0)
    S_qjl = H * signs_qjl.unsqueeze(0)  # Fast Rademacher-Hadamard projection for QJL

    # Generate heavy-tailed Qwen-like keys: 6 massive outlier channels (18x-35x variance)
    chan_std = torch.ones(D)
    outlier_idx = [3, 17, 42, 111, 189, 241]
    for oi in outlier_idx:
        chan_std[oi] = 24.0

    methods = [
        ("FP8 E4M3 (32 KiB/t)", lambda k, q: (q @ quant_fp8(k, torch.float8_e4m3fn, 448.0).T)),
        ("FP8 E5M2 (32 KiB/t)", lambda k, q: (q @ quant_fp8(k, torch.float8_e5m2, 57344.0).T)),
        ("Q8_0 plain (34 KiB/t)", lambda k, q: (q @ quant_q8_0_blocks(k).T)),
        ("Q4_0 plain (18 KiB/t)", lambda k, q: (q @ quant_q4_0_blocks(k).T)),
        ("Hadamard + Q4_0 [llama.cpp] (18 KiB/t)", lambda k, q: ((q @ H.T) @ quant_q4_0_blocks(k @ H.T).T)),
        ("PolarQuant: RandHad + IQ4_NL (18 KiB/t)", lambda k, q: ((q @ R_rand.T) @ quant_iq4_nl_blocks(k @ R_rand.T).T)),
        ("PolarQuant: RandHad + Lloyd4 (16.3 KiB/t)", lambda k, q: ((q @ R_rand.T) @ quant_lloyd_sphere(k @ R_rand.T, LLOYD4_N01).T)),
    ]

    def turboquant_scores(k: torch.Tensor, q: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
        kr = k @ R_rand.T
        qr = q @ R_rand.T
        k_hat = quant_lloyd_sphere(kr, codebook)
        res = kr - k_hat
        res_norm = res.norm(dim=-1, keepdim=True)  # [N, 1]
        # QJL 1-bit unbiased inner product correction: sqrt(pi/2)/D * ||r|| * <S q, sign(S r)>
        s_res = torch.sign(res @ S_qjl.T)
        s_q = qr @ S_qjl.T
        corr = (math.sqrt(math.pi / 2.0) / math.sqrt(D)) * (s_q @ s_res.T) * res_norm.T
        return (qr @ k_hat.T) + corr

    def turboquant_q4_0_qjl_scores(k: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        kr = k @ R_rand.T
        qr = q @ R_rand.T
        k_hat = quant_q4_0_blocks(kr)
        res = kr - k_hat
        res_norm = res.norm(dim=-1, keepdim=True)
        s_res = torch.sign(res @ S_qjl.T)
        s_q = qr @ S_qjl.T
        corr = (math.sqrt(math.pi / 2.0) / math.sqrt(D)) * (s_q @ s_res.T) * res_norm.T
        return (qr @ k_hat.T) + corr

    methods.append(("TurboQuant 4+1b [Lloyd4+QJL] (18.3 KiB/t)", lambda k, q: turboquant_scores(k, q, LLOYD4_N01)))
    methods.append(("TurboQuant 4+1b [Q4_0+QJL] (20.0 KiB/t)", lambda k, q: turboquant_q4_0_qjl_scores(k, q)))
    methods.append(("TurboQuant 3+1b [Lloyd3+QJL] (14.3 KiB/t)", lambda k, q: turboquant_scores(k, q, LLOYD3_N01)))

    stats = {name: {"rel_mse": 0.0, "kl": 0.0, "needle_hits": 0} for name, _ in methods}

    for trial in range(N_TRIALS):
        K = torch.randn((N_KEYS, D)) * chan_std.unsqueeze(0)
        # Plant a subtle needle key whose non-outlier channels match the query strongly
        needle_pos = 137 + trial * 73
        base_dir = torch.randn(D)
        base_dir[outlier_idx] = 0.0
        base_dir = base_dir / base_dir.norm()
        # Query aligns with needle on non-outlier semantic channels while outlier channels add noise
        q = (base_dir * 4.2 + torch.randn(D) * 0.25).unsqueeze(0)
        K[needle_pos] = K[needle_pos] * 0.3 + base_dir * 4.5
        # Keep realistic large outlier spike on needle key too!
        K[needle_pos, outlier_idx] = torch.randn(len(outlier_idx)) * 24.0

        gt_logits = (q @ K.T) / math.sqrt(D)
        gt_probs = F.softmax(gt_logits, dim=-1)
        gt_top1 = int(gt_logits.argmax(dim=-1).item())

        for name, fn in methods:
            est_logits = fn(K, q) / math.sqrt(D)
            mse = ((est_logits - gt_logits).pow(2).mean() / gt_logits.pow(2).mean().clamp(min=1e-8)).item()
            est_logp = F.log_softmax(est_logits, dim=-1)
            kl = F.kl_div(est_logp, gt_probs, reduction="batchmean").item()
            hit = int(int(est_logits.argmax(dim=-1).item()) == gt_top1)
            stats[name]["rel_mse"] += mse / N_TRIALS
            stats[name]["kl"] += kl / N_TRIALS
            stats[name]["needle_hits"] += hit

    print(f"=== Qwen3.8 KV Quantization Simulation (head_dim={D}, N_keys={N_KEYS}, 6 outlier channels @ 24x, {N_TRIALS} trials) ===")
    print(f"{'Method':<44s} | {'RelMSE':>9s} | {'Attn KL':>10s} | {'Needle Top1':>11s}")
    print("-" * 84)
    for name, _ in methods:
        s = stats[name]
        print(f"{name:<44s} | {s['rel_mse']:9.5f} | {s['kl']:10.6f} | {s['needle_hits']:>4d}/{N_TRIALS:<6d}")


if __name__ == "__main__":
    simulate()
