"""L4 VRAM & Bandwidth Compression Hooks for SGLang + SoloSpec (Track 1).

Controlled entirely via environment variables so baseline vs optimized A/B runs
can share the exact same SGLang installation without re-patching:

  SGLANG_L4_FP8_LMHEAD_INPLACE=1
      Quantizes lm_head.weight ([V, K] BF16, 2.37 GiB) chunk-by-chunk into
      per-row FP8 E4M3 (1.19 GiB) + FP32 column scale (1 MiB), releases the
      original BF16 GPU storage BEFORE KV pool & CUDA graph allocation, and
      routes LogitsProcessor._compute_lm_head through torch._scaled_mm
      (100% CUDA Graph capturable, auto-pads M to multiple of 16 when needed).

  SGLANG_L4_EMBED_QUANT=fp8|int4|none
      Quantizes embed_tokens.weight ([V, K] BF16, 2.37 GiB) chunk-by-chunk:
        - fp8  : 1.185 GiB (-1.185 GiB saved), per-row FP8 E4M3 + BF16 scale
        - int4 : 0.666 GiB (-1.702 GiB saved), per-group-32 symmetric INT4
      Replaces embed_tokens.weight with an empty BF16 Parameter so every
      caller reading `embed_tokens.weight.dtype` still sees `torch.bfloat16`,
      and replaces `embed_tokens.forward` with a CUDA-Graph-capturable lookup.

  SGLANG_L4_LITETREE_BF16=1
      Optional: downcasts LiteTreeScorer's [248320, 512] FP32 `parent` and
      `child` projection tables (1.00 GiB) to BF16 (0.50 GiB, -0.50 GiB saved)
      with FP32 promotion inside the Triton dot loop (zero target quality impact).
"""

from __future__ import annotations

import gc
import logging
import os
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

FP8_E4M3_MAX = 448.0
INT4_GROUP_SIZE = 32
INT4_ZERO_POINT = 8


def _find_decoder_and_lm_head(model: nn.Module):
    """Locate (embed_tokens, lm_head) across Qwen3.5 / Qwen3VL / standard causal LMs."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "language_model"):
        lm_head = getattr(model.language_model, "lm_head", None)

    embed = None
    for chain in (
        ("model", "embed_tokens"),
        ("language_model", "model", "embed_tokens"),
        ("embed_tokens",),
    ):
        cur = model
        for attr in chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None:
            embed = cur
            break
    return embed, lm_head


@torch.no_grad()
def compress_lm_head_inplace(
    model: nn.Module,
    chunk_rows: int = 16384,
) -> dict:
    """In-place BF16 -> per-row FP8 E4M3 quantization of lm_head.weight.

    Peak temporary VRAM during conversion is only ~160 MiB (1 chunk of 16,384 rows).
    Original BF16 GPU storage is released immediately after conversion.
    """
    embed, lm_head = _find_decoder_and_lm_head(model)
    if lm_head is None or not hasattr(lm_head, "weight") or lm_head.weight is None:
        return {"applied": False, "reason": "lm_head_not_found"}
    if getattr(lm_head, "_l4_fp8_active", False):
        return {"applied": False, "reason": "already_compressed"}

    w = lm_head.weight
    if w.ndim != 2 or w.numel() == 0:
        return {"applied": False, "reason": f"unexpected_shape:{tuple(w.shape)}"}
    if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return {"applied": False, "reason": f"unsupported_dtype:{w.dtype}"}
    if embed is not None and getattr(embed, "weight", None) is not None:
        if w.data_ptr() == embed.weight.data_ptr():
            return {"applied": False, "reason": "tied_word_embeddings"}

    V, K = int(w.shape[0]), int(w.shape[1])
    if (V % 16) != 0 or (K % 16) != 0:
        return {"applied": False, "reason": f"unaligned_vk:{V}x{K}"}

    dev = w.device
    orig_dtype = w.dtype
    orig_bytes = w.numel() * w.element_size()

    w_fp8_rm = torch.empty((V, K), dtype=torch.float8_e4m3fn, device=dev)
    w_scale = torch.empty((V, 1), dtype=torch.float32, device=dev)

    for start in range(0, V, chunk_rows):
        stop = min(start + chunk_rows, V)
        chunk = w.data[start:stop].float()
        amax = chunk.abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
        sc = amax / FP8_E4M3_MAX
        w_scale[start:stop] = sc
        w_fp8_rm[start:stop] = (chunk / sc).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(
            torch.float8_e4m3fn
        )

    w_scale_col = w_scale.t().contiguous()  # [1, V] float32
    del w_scale

    # Store col-major view [K, V] backed by row-major [V, K] (zero extra copy!)
    lm_head._l4_fp8_w_rm = w_fp8_rm
    lm_head._l4_fp8_w_t = w_fp8_rm.t()
    lm_head._l4_fp8_scale_col = w_scale_col
    lm_head._l4_orig_shape = (V, K)
    lm_head._l4_orig_dtype = orig_dtype
    lm_head._l4_fp8_active = True

    # Release the 2.37 GiB BF16 GPU weight unconditionally while preserving .weight.dtype and .shape[1]==K
    old_storage = w.untyped_storage()
    lm_head.weight = nn.Parameter(
        torch.empty((0, K), device=dev, dtype=orig_dtype),
        requires_grad=False,
    )
    del w
    if old_storage.size() > 0:
        old_storage.resize_(0)
    del old_storage
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    new_bytes = (
        w_fp8_rm.numel() * w_fp8_rm.element_size()
        + w_scale_col.numel() * w_scale_col.element_size()
    )
    saved_mib = (orig_bytes - new_bytes) / (1024 * 1024)
    logger.info(
        "[L4-Track1] lm_head inplace FP8 E4M3: %dx%d %.1f MiB -> %.1f MiB (saved %.1f MiB)",
        V,
        K,
        orig_bytes / (1024 * 1024),
        new_bytes / (1024 * 1024),
        saved_mib,
    )
    return {
        "applied": True,
        "shape": (V, K),
        "orig_bytes": orig_bytes,
        "new_bytes": new_bytes,
        "saved_mib": round(saved_mib, 2),
    }


def compute_fp8_lm_head(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    embedding_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute FP8 E4M3 lm_head logits via cuBLASLt torch._scaled_mm.

    100% CUDA-Graph capturable. Automatically pads M up to a multiple of 16
    whenever M % 16 != 0 (e.g. prefill last-token M=1 or arbitrary prompt lens).
    """
    orig_shape = hidden_states.shape
    K = orig_shape[-1]
    x2d = hidden_states.reshape(-1, K)
    M = int(x2d.shape[0])

    # Per-token dynamic FP8 E4M3 quantization of hidden states
    x_f32 = x2d.float()
    xs = (x_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / FP8_E4M3_MAX)
    x_fp8 = (x_f32 / xs).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)

    pad = (-M) & 15
    if pad:
        x_fp8 = F.pad(x_fp8, (0, 0, 0, pad))
        xs = F.pad(xs, (0, 0, 0, pad), value=1.0)

    x_fp8 = x_fp8.contiguous()
    xs = xs.contiguous()

    out_dtype = getattr(lm_head, "_l4_orig_dtype", torch.bfloat16)
    if out_dtype not in (torch.bfloat16, torch.float16):
        out_dtype = torch.bfloat16

    if x_fp8.is_cuda:
        logits = torch._scaled_mm(
            x_fp8,
            lm_head._l4_fp8_w_t,
            scale_a=xs,
            scale_b=lm_head._l4_fp8_scale_col,
            out_dtype=out_dtype,
        )
        if isinstance(logits, tuple):
            logits = logits[0]
    else:
        # CPU reference fallback for local unit tests
        w_deq = lm_head._l4_fp8_w_rm.float() * lm_head._l4_fp8_scale_col.t()
        x_deq = x_fp8.float() * xs
        logits = F.linear(x_deq, w_deq).to(out_dtype)

    if pad:
        logits = logits[:M]

    if embedding_bias is not None:
        logits = logits + embedding_bias

    return logits.reshape(*orig_shape[:-1], logits.shape[-1])


def _fp8_embed_forward(self: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    ids = input_ids.long() if input_ids.dtype != torch.int64 else input_ids
    w = F.embedding(ids, self._l4_embed_fp8_w)
    s = F.embedding(ids, self._l4_embed_fp8_s)
    return w.to(self._l4_embed_out_dtype) * s


def _int4_embed_forward(self: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    ids = input_ids.long() if input_ids.dtype != torch.int64 else input_ids
    p = F.embedding(ids, self._l4_embed_i4_w)  # [..., K // 2] uint8
    s = F.embedding(ids, self._l4_embed_i4_s)  # [..., K // 32] bf16
    out_dtype = self._l4_embed_out_dtype
    lo = (p & 0x0F).to(out_dtype) - float(INT4_ZERO_POINT)
    hi = (p >> 4).to(out_dtype) - float(INT4_ZERO_POINT)
    # Interleave even/odd channels: [..., K//2, 2] -> [..., K//32, 32]
    unpacked = torch.stack((lo, hi), dim=-1).reshape(
        *ids.shape, self._l4_embed_i4_groups, INT4_GROUP_SIZE
    )
    return (unpacked * s.unsqueeze(-1)).reshape(*ids.shape, self._l4_embed_dim)


@torch.no_grad()
def compress_embed_tokens_inplace(
    model: nn.Module,
    mode: str = "fp8",
    chunk_rows: int = 8192,
) -> dict:
    """In-place BF16 -> FP8 E4M3 or per-group-32 INT4 compression of embed_tokens."""
    mode = (mode or "none").strip().lower()
    if mode in ("none", "0", "off", "bf16", ""):
        return {"applied": False, "reason": "disabled"}
    if mode not in ("fp8", "int4"):
        raise ValueError(f"Unsupported SGLANG_L4_EMBED_QUANT={mode!r}; expected fp8|int4|none")

    embed, lm_head = _find_decoder_and_lm_head(model)
    if embed is None or not hasattr(embed, "weight") or embed.weight is None:
        return {"applied": False, "reason": "embed_not_found"}
    if getattr(embed, "_l4_embed_quant_mode", None) is not None:
        return {"applied": False, "reason": "already_compressed"}
    if getattr(embed, "tp_size", 1) != 1 or getattr(embed, "vocab_start_index", 0) != 0:
        return {"applied": False, "reason": "tp_gt_1_unsupported"}

    w = embed.weight
    if w.ndim != 2 or w.numel() == 0:
        return {"applied": False, "reason": f"unexpected_shape:{tuple(w.shape)}"}
    if lm_head is not None and getattr(lm_head, "weight", None) is not None:
        if w.data_ptr() == lm_head.weight.data_ptr():
            return {"applied": False, "reason": "tied_word_embeddings"}

    V, K = int(w.shape[0]), int(w.shape[1])
    dev = w.device
    orig_dtype = w.dtype
    orig_bytes = w.numel() * w.element_size()

    if mode == "fp8":
        w_q = torch.empty((V, K), dtype=torch.float8_e4m3fn, device=dev)
        w_s = torch.empty((V, 1), dtype=orig_dtype, device=dev)
        for start in range(0, V, chunk_rows):
            stop = min(start + chunk_rows, V)
            chunk = w.data[start:stop].float()
            sc = chunk.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / FP8_E4M3_MAX
            w_s[start:stop] = sc.to(orig_dtype)
            w_q[start:stop] = (chunk / sc).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(
                torch.float8_e4m3fn
            )
        embed._l4_embed_fp8_w = w_q
        embed._l4_embed_fp8_s = w_s
        embed._l4_embed_out_dtype = orig_dtype
        embed._l4_embed_quant_mode = "fp8"
        embed.forward = types.MethodType(_fp8_embed_forward, embed)
        new_bytes = w_q.numel() * w_q.element_size() + w_s.numel() * w_s.element_size()
    else:
        if (K % INT4_GROUP_SIZE) != 0:
            return {"applied": False, "reason": f"dim_not_divisible_by_32:{K}"}
        n_groups = K // INT4_GROUP_SIZE
        w_p = torch.empty((V, K // 2), dtype=torch.uint8, device=dev)
        w_s = torch.empty((V, n_groups), dtype=orig_dtype, device=dev)
        for start in range(0, V, chunk_rows):
            stop = min(start + chunk_rows, V)
            chunk = w.data[start:stop].float().reshape(-1, n_groups, INT4_GROUP_SIZE)
            sc = chunk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
            q = (chunk / sc).round().clamp(-7.0, 7.0).to(torch.int16) + INT4_ZERO_POINT
            q_flat = q.reshape(-1, K)
            packed = ((q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)).to(
                torch.uint8
            )
            w_p[start:stop] = packed
            w_s[start:stop] = sc.squeeze(-1).to(orig_dtype)
        embed._l4_embed_i4_w = w_p
        embed._l4_embed_i4_s = w_s
        embed._l4_embed_i4_groups = n_groups
        embed._l4_embed_dim = K
        embed._l4_embed_out_dtype = orig_dtype
        embed._l4_embed_quant_mode = "int4"
        embed.forward = types.MethodType(_int4_embed_forward, embed)
        new_bytes = w_p.numel() * w_p.element_size() + w_s.numel() * w_s.element_size()

    # Keep 0-byte Parameter with original BF16 dtype and .shape[1]==K so callers reading .dtype/.shape[1] work
    old_storage = w.untyped_storage()
    embed.weight = nn.Parameter(
        torch.empty((0, K), device=dev, dtype=orig_dtype),
        requires_grad=False,
    )
    del w
    if old_storage.size() > 0:
        old_storage.resize_(0)
    del old_storage
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    saved_mib = (orig_bytes - new_bytes) / (1024 * 1024)
    logger.info(
        "[L4-Track1] embed_tokens inplace %s: %dx%d %.1f MiB -> %.1f MiB (saved %.1f MiB)",
        mode,
        V,
        K,
        orig_bytes / (1024 * 1024),
        new_bytes / (1024 * 1024),
        saved_mib,
    )
    return {
        "applied": True,
        "mode": mode,
        "shape": (V, K),
        "orig_bytes": orig_bytes,
        "new_bytes": new_bytes,
        "saved_mib": round(saved_mib, 2),
    }


def apply_l4_post_load_compression(model: nn.Module) -> dict:
    """Entrypoint called right after load_model() and BEFORE KV pool allocation."""
    results = {}
    if os.environ.get("SGLANG_L4_FP8_LMHEAD_INPLACE", "0") == "1":
        results["lm_head"] = compress_lm_head_inplace(model)
    embed_mode = os.environ.get("SGLANG_L4_EMBED_QUANT", "none").strip().lower()
    if embed_mode not in ("", "none", "0", "off", "bf16"):
        results["embed_tokens"] = compress_embed_tokens_inplace(model, mode=embed_mode)
    return results


def patch_logits_processor_module(mod) -> None:
    """Wrap LogitsProcessor._compute_lm_head to dispatch compressed FP8 lm_head."""
    cls = getattr(mod, "LogitsProcessor", None)
    if cls is None or getattr(cls, "_l4_fp8_lmhead_patched", False):
        return
    orig_compute = cls._compute_lm_head

    def _wrapped_compute_lm_head(self, hidden_states, lm_head, embedding_bias=None):
        if getattr(lm_head, "_l4_fp8_active", False):
            return compute_fp8_lm_head(hidden_states, lm_head, embedding_bias)
        return orig_compute(self, hidden_states, lm_head, embedding_bias)

    cls._compute_lm_head = _wrapped_compute_lm_head
    cls._l4_fp8_lmhead_patched = True


def patch_model_runner_module(mod) -> None:
    """Wrap ModelRunner.maybe_apply_post_load_model_transforms to compress weights."""
    cls = getattr(mod, "ModelRunner", None)
    if cls is None or getattr(cls, "_l4_compress_patched", False):
        return
    orig_transforms = cls.maybe_apply_post_load_model_transforms

    def _wrapped_transforms(self, *args, **kwargs):
        ret = orig_transforms(self, *args, **kwargs)
        if getattr(self, "model", None) is not None:
            res = apply_l4_post_load_compression(self.model)
            if res:
                logger.info("[L4-Track1] post-load compression summary: %s", res)
        return ret

    cls.maybe_apply_post_load_model_transforms = _wrapped_transforms
    cls._l4_compress_patched = True


def patch_linear_spec_module(mod) -> None:
    """Ensure LinearSpec._carry_embed uses embed_tokens(ids) when embed_tokens is quantized."""
    cls = getattr(mod, "LinearSpec", None)
    if cls is None or getattr(cls, "_l4_carry_embed_patched", False):
        return
    orig_carry = getattr(cls, "_carry_embed", None)
    if orig_carry is None:
        return

    def _wrapped_carry_embed(self, embed_tokens, ids, probs):
        if getattr(embed_tokens, "_l4_embed_quant_mode", None) is not None:
            return (
                embed_tokens(ids)
                * probs.unsqueeze(-1).to(embed_tokens.weight.dtype)
            ).sum(-2)
        return orig_carry(self, embed_tokens, ids, probs)

    cls._carry_embed = _wrapped_carry_embed
    cls._l4_carry_embed_patched = True
    logger.info("[L4-Track1] Patched LinearSpec._carry_embed for compressed embed_tokens")


def patch_litetree_head_module(mod) -> None:
    """Optional: downcast LiteTreeScorer parent/child tables FP32 -> BF16 (-0.50 GiB)."""
    if os.environ.get("SGLANG_L4_LITETREE_BF16", "0") != "1":
        return
    orig_proj = getattr(mod, "_project_vocab", None)
    if orig_proj is None or getattr(mod, "_l4_bf16_patched", False):
        return

    def _bf16_project_vocab(embedding, state, device):
        unary, child, parent = orig_proj(embedding, state, device)
        import solospec.litetree_kernels as lk
        if not getattr(lk, "_l4_bf16_kernel_patched", False):
            patch_litetree_kernels_module(lk)
        if not getattr(lk, "_l4_bf16_kernel_patched", False):
            logger.warning("[L4-Track1] Skipping LiteTree BF16 downcast because kernel patch did not apply")
            return unary, child, parent
        # Ensure litetree_head's imported binding also points to the patched kernel
        mod._head_scores_kernel = lk._head_scores_kernel
        child_bf16 = child.to(torch.bfloat16).contiguous()
        parent_bf16 = parent.to(torch.bfloat16).contiguous()
        del child, parent
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("[L4-Track1] LiteTree parent/child tables downcast FP32 -> BF16 (~508 MiB saved)")
        return unary, child_bf16, parent_bf16

    mod._project_vocab = _bf16_project_vocab
    mod._l4_bf16_patched = True


def patch_litetree_kernels_module(mod) -> None:
    """Ensure _head_scores_kernel casts BF16 Tu/Tv to FP32 before tl.dot."""
    if os.environ.get("SGLANG_L4_LITETREE_BF16", "0") != "1":
        return
    if getattr(mod, "_l4_bf16_kernel_patched", False):
        return
    try:
        import importlib.util
        import pathlib

        src_file = pathlib.Path(mod.__file__)
        src = src_file.read_text(encoding="utf-8")
        target_u = 'u = tl.load(Tu + ptok[:, None].to(tl.int64) * R_ + rr[None, :], mask=smask[:, None], other=0.0)'
        target_v = 'v = tl.load(Tv + ids_j[:, None].to(tl.int64) * R_ + rr[None, :], mask=cmask[:, None], other=0.0)'
        if target_u in src and target_v in src:
            patched_src = (
                src.replace(target_u, target_u + ".to(tl.float32)")
                .replace(target_v, target_v + ".to(tl.float32)")
            )
            kpath = pathlib.Path("/tmp/l4_litetree_bf16_kernels_mod.py")
            kpath.write_text(patched_src, encoding="utf-8")
            kspec = importlib.util.spec_from_file_location("_l4_litetree_bf16_kernels_mod", str(kpath))
            kmod = importlib.util.module_from_spec(kspec)
            kspec.loader.exec_module(kmod)
            mod._head_scores_kernel = kmod._head_scores_kernel
            mod._l4_bf16_kernel_patched = True
            logger.info("[L4-Track1] Patched LiteTree _head_scores_kernel for BF16 Tu/Tv loads")
    except Exception as exc:
        logger.warning("[L4-Track1] Failed to patch LiteTree kernel for BF16: %s", exc)
