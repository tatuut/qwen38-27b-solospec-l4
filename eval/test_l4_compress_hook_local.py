"""Local CPU unit tests for Track 1 L4 in-place compression hooks."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HOOKS_DIR = Path(__file__).resolve().parent.parent / "sglang_l4" / "hooks"
sys.path.insert(0, str(HOOKS_DIR))
import l4_compress_hook as hook


class DummyDecoder(nn.Module):
    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim, dtype=torch.bfloat16)


class DummyModel(nn.Module):
    def __init__(self, vocab: int = 2048, dim: int = 512):
        super().__init__()
        self.model = DummyDecoder(vocab, dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False, dtype=torch.bfloat16)


def test_lm_head_fp8_inplace_and_padding():
    torch.manual_seed(42)
    m = DummyModel(vocab=2048, dim=512)
    w_ref = m.lm_head.weight.detach().clone()

    res = hook.compress_lm_head_inplace(m, chunk_rows=512)
    assert res["applied"] is True, res
    assert m.lm_head.weight.numel() == 0
    assert m.lm_head.weight.dtype == torch.bfloat16
    assert res["new_bytes"] < res["orig_bytes"] * 0.55

    # Verify arbitrary M sizes including non-multiples of 16 (M=1, 7, 16, 32, 37)
    for M in (1, 7, 16, 32, 37):
        x = torch.randn((M, 512), dtype=torch.bfloat16)
        y_ref = F.linear(x.float(), w_ref.float()).to(torch.bfloat16)
        y_fp8 = hook.compute_fp8_lm_head(x, m.lm_head)
        assert y_fp8.shape == (M, 2048)
        assert y_fp8.dtype == torch.bfloat16
        cos = F.cosine_similarity(y_ref.float(), y_fp8.float(), dim=-1).mean().item()
        assert cos > 0.998, f"M={M} cosine too low: {cos}"
        top64 = y_fp8.topk(64, dim=-1).indices
        top1_ref = y_ref.argmax(dim=-1, keepdim=True)
        recall = (top64 == top1_ref).any(dim=-1).float().mean().item()
        assert recall == 1.0, f"M={M} top1_in_64={recall}"
    print(f"PASS test_lm_head_fp8_inplace_and_padding (saved={res['saved_mib']} MiB)")


def test_embed_fp8_and_int4():
    torch.manual_seed(7)
    for mode, min_cos, max_ratio in (("fp8", 0.999, 0.52), ("int4", 0.993, 0.30)):
        m = DummyModel(vocab=2048, dim=512)
        w_ref = m.model.embed_tokens.weight.detach().clone()
        res = hook.compress_embed_tokens_inplace(m, mode=mode, chunk_rows=512)
        assert res["applied"] is True, res
        assert m.model.embed_tokens.weight.numel() == 0
        assert m.model.embed_tokens.weight.dtype == torch.bfloat16
        ratio = res["new_bytes"] / res["orig_bytes"]
        assert ratio < max_ratio, f"mode={mode} ratio={ratio}"

        for ids in (
            torch.tensor([0, 17, 511, 2047], dtype=torch.int64),
            torch.randint(0, 2048, (32,), dtype=torch.int32),
            torch.randint(0, 2048, (2, 16), dtype=torch.int64),
        ):
            ref = F.embedding(ids.long(), w_ref)
            got = m.model.embed_tokens(ids)
            assert got.shape == ref.shape
            assert got.dtype == torch.bfloat16
            cos = F.cosine_similarity(
                ref.float().reshape(-1, 512), got.float().reshape(-1, 512), dim=-1
            ).mean().item()
            assert cos > min_cos, f"mode={mode} cos={cos}"
        print(f"PASS test_embed_{mode} (ratio={ratio:.3f}, cos>{min_cos})")


def test_tied_weights_guard():
    m = DummyModel(vocab=256, dim=64)
    m.lm_head.weight = m.model.embed_tokens.weight
    r1 = hook.compress_lm_head_inplace(m)
    r2 = hook.compress_embed_tokens_inplace(m, mode="fp8")
    assert r1["applied"] is False and r1["reason"] == "tied_word_embeddings"
    assert r2["applied"] is False and r2["reason"] == "tied_word_embeddings"
    print("PASS test_tied_weights_guard")


if __name__ == "__main__":
    test_lm_head_fp8_inplace_and_padding()
    test_embed_fp8_and_int4()
    test_tied_weights_guard()
    print("ALL TRACK 1 LOCAL TESTS PASSED")
