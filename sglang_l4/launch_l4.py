#!/usr/bin/env python3
"""Launch Qwen3.8-27B AWQ-G32 + SoloSpec Two-Pass (126K context) on NVIDIA L4 (24GB, sm_89).

Defaults match the verified 2026-12-17 L4 production configuration:
  - FP8 E4M3 lm_head in-place replacement (-1,211.6 MiB, -11.6 ms/round)
  - Per-group-32 INT4 embed_tokens in-place replacement (-1,743.0 MiB)
  - LiteTree FP32 -> BF16 tables (-508 MiB)
  - Shared 1-layer GDN scratch + replay tape (-4.38 GiB)
  - FP8 E4M3 KV cache + chunked prompt cache -> ~126,061 token pool on 23,034 MiB L4

Override paths via CLI flags or environment variables:
  SOLOSPEC_MODEL, SOLOSPEC_LORA, SOLOSPEC_REPO, SGLANG_PYTHON, FLASHINFER_DIR, CUDA_HOME
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import tempfile


def main() -> None:
    repo_dir = pathlib.Path(__file__).resolve().parent
    hooks_dir = repo_dir / "hooks"

    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable, help="Python executable inside SGLang venv")
    ap.add_argument("--model", default=os.environ.get("SOLOSPEC_MODEL", "/content/models/qwen38-heretic-awq-g32-textonly"))
    ap.add_argument("--lora", default=os.environ.get("SOLOSPEC_LORA", "/content/models/qwen38-solospec"))
    ap.add_argument("--solospec-repo", default=os.environ.get("SOLOSPEC_REPO", "/content/work/SoloSpec"))
    ap.add_argument("--sglang-python", default=os.environ.get("SGLANG_PYTHON", "/content/work/solospec-runtime/sglang/python"))
    ap.add_argument("--flashinfer-dir", default=os.environ.get("FLASHINFER_DIR", "/content/work/solospec-runtime/flashinfer_0615"))
    ap.add_argument("--cache-dir", default=os.environ.get("SOLOSPEC_CACHE_DIR", "/tmp/solospec-l4-cache"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--served-model-name", default="Qwen3.8-27B-Heretic-SoloSpec")
    ap.add_argument("--context-length", type=int, default=131072)
    ap.add_argument("--mem-fraction-static", type=float, default=0.88)
    ap.add_argument("--chunked-prefill-size", type=int, default=512)
    ap.add_argument("--embed-quant", choices=("int4", "fp8", "none"), default="int4")
    ap.add_argument("--lm-head-fp8", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--litetree-bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--experimental-sm89-gdn-tree", action="store_true", default=False,
                    help="Enable experimental custom sm_89 48 KiB SMEM GDN tree verify kernel")
    args = ap.parse_args()

    solo_serving = pathlib.Path(args.solospec_repo) / "serving" / "sglang_qwen38"
    overrides_dir = solo_serving / "runtime_overrides"
    cache_root = pathlib.Path(args.cache_dir)
    for sub in ("flashinfer_workspace", "xdg", "inductor", "linear_spec_accept_ext", "triton"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)

    cfg_path = cache_root / "solospec_l4_twopass.yaml"
    cfg_path.write_text(
        f"block_size: 32\n"
        f"mask_id: 248063\n"
        f"causal_context: true\n"
        f"lora_path: {args.lora}\n"
        f"lora_mode: draft_only\n"
        f"tree_draft_bl: 32\n"
        f"tree_branch_k: 8\n"
        f"out_k: 8\n"
        f"carry_temperature: 1.0\n"
        f"carry_source: verify\n"
        f"official_ngram: false\n"
        f"profile: false\n",
        encoding="utf-8",
    )

    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    env = os.environ.copy()
    env["CUDA_HOME"] = cuda_home
    env["CUDA_PATH"] = cuda_home
    env["PATH"] = f"{cuda_home}/bin:{os.path.dirname(args.python)}:{env.get('PATH', '')}"
    env["LIBRARY_PATH"] = f"{cuda_home}/lib64:{env.get('LIBRARY_PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{cuda_home}/lib64:{env.get('LD_LIBRARY_PATH', '')}"
    # Prepend our hooks_dir so sitecustomize.py chains SoloSpec's runtime_overrides + L4 compression hooks
    py_paths = [str(hooks_dir), str(overrides_dir), str(args.flashinfer_dir), str(args.sglang_python)]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    env["LORA"] = args.lora

    env.update({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "FLASHINFER_WORKSPACE_BASE": str(cache_root / "flashinfer_workspace"),
        "XDG_CACHE_HOME": str(cache_root / "xdg"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "inductor"),
        "SGLANG_LINEAR_SPEC_JIT_DIR": str(cache_root / "linear_spec_accept_ext"),
        "TRITON_CACHE_DIR": str(cache_root / "triton"),
        "SGLANG_ENABLE_JIT_DEEPGEMM": "0",
        "SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK": "1",
        "SGLANG_DLLM_TREE_LATTICE": f"file:{solo_serving}/litetree_provider.py",
        "SGLANG_DLLM_TREE_LATTICE_K": "20",
        "SGLANG_DLLM_TREE_LATTICE_BUILDER": "lazy",
        "SGLANG_DLLM_STASH_HEAD_INPUT": "1",
        "SGLANG_DLLM_HEDGE": "1",
        "SGLANG_DLLM_HEDGE_W": "0.5",
        "SGLANG_DLLM_HEDGE_SAMPLER_ONLY": "0",
        "SGLANG_DLLM_NATIVE_DEVICE_MASK": "1",
        "SGLANG_DLLM_CARRY": "1",
        "SGLANG_DLLM_TREE": "1",
        "SGLANG_DLLM_NUMBA_NGRAM_TREE": "0",
        "SGLANG_DLLM_TREE_DEVICE_ACCEPT": "1",
        "SGLANG_DLLM_TREE_HOST_TOKEN_REUSE": "1",
        "SGLANG_DLLM_TREE_NARROW_DRAFT": "1",
        "SGLANG_DLLM_TREE_SPARSE_MASK_WRITE": "1",
        "SGLANG_DLLM_COMPACT_TREE_MASK": "1",
        "SGLANG_DLLM_FUSED_ACCEPT_KV": "1",
        "SGLANG_DLLM_FUSED_CARRY": "1",
        "SGLANG_DLLM_DIRECT_BS1_FREE": "1",
        "SGLANG_DLLM_REUSE_SAMPLING_TENSORS": "1",
        "SGLANG_DLLM_DIRECT_EXTEND_SLICE": "1",
        "SGLANG_DLLM_REUSE_PREP_TENSORS": "1",
        "SGLANG_DLLM_REUSE_FORWARD_TENSORS": "1",
        "SGLANG_DLLM_INPLACE_PREFIX": "1",
        "SGLANG_DLLM_REUSE_FRESH_PREFIX": "1",
        "SGLANG_DLLM_PREFIX_VIEW_I32": "1",
        "SGLANG_DLLM_SKIP_DECODE_PREFILL_STATS": "1",
        "SGLANG_DLLM_REUSE_ALLOC_META": "1",
        "SGLANG_DLLM_TREE_DEVICE_BUILD": "1",
        "SGLANG_DLLM_TREE_DEVICE_BEST_FIRST": "1",
        "SGLANG_DLLM_TREE_PINNED_IO": "1",
        "SGLANG_DLLM_TREE_GPU_PACK": "1",
        "SGLANG_DLLM_LEGACY_NONSPINE_TREE": "1",
        "SGLANG_DLLM_TREE_DRAFT_BRIDGE_CAPTURE": "1",
        "SGLANG_DLLM_SOLOSPEC_DEVICE_PIPELINE": "1",
        "SGLANG_DLLM_SOLOSPEC_DEVICE_PIPELINE_HYBRID": "1",
        "SGLANG_DLLM_SOLOSPEC_DEVICE_PIPELINE_ARENA": "1",
        "SGLANG_DLLM_PERSISTENT_BS1_KV_ARENA": "1",
        "SGLANG_DLLM_TREE_T1_TARGET_SAMPLE_BRIDGE": "1",
        "SGLANG_DLLM_TREE_T1_TARGET_SAMPLE_DEVICE_PIPELINE": "1",
        "SGLANG_DLLM_TREE_T1_FUSED_TARGET_SAMPLE": "1",
        "SGLANG_Q36_SS_MROPE_FROM_POSITIONS": "1",
        "SGLANG_Q36_DLLM_EXTEND_ON_DECODE_BACKEND": "1",
        "SGLANG_DLLM_DETERMINISTIC_SAMPLING": "1",
        "SGLANG_DLLM_QWEN_REFERENCE_PREFILL_CONV": "1",
        "SGLANG_DLLM_QWEN_REFERENCE_RMSNORM": "1",
        "SGLANG_DLLM_QWEN_REFERENCE_GATING": "1",
        "SGLANG_DLLM_QWEN_REFERENCE_GATED_RMSNORM": "1",
        "SGLANG_DLLM_QWEN_FUSED_REFERENCE_GATED_RMSNORM": "1",
        "SGLANG_DLLM_CHUNK_PROMPT_CACHE": "1",
        "SGLANG_TRITON_EXTEND_KV_SPLITS": "8",
        "SGLANG_TRITON_EXTEND_GQA_GROUP": "2",
        "SGLANG_TRITON_EXTEND_D256_WIDTH_TABLE": "8:32:32:2,16:32:64:2,24:32:32:2,32:32:64:2",
        "SGLANG_TRITON_EXTEND_D256_TREE_VERIFY_STAGES": "3",
        "SGLANG_DLLM_PIPELINE_DRAFT": "1",
        "SGLANG_DLLM_PIPELINE_EARLY_MAPPING_RESTORE": "1",
        "SGLANG_DLLM_ASYNC_VERIFY_TREE_CARRY": "1",
        "SGLANG_DLLM_OVERLAP_ACCEPT_D2H_KV_COMMIT": "1",
        "SGLANG_DLLM_OVERLAP_ACCEPT_D2H_CARRY": "1",
        "SGLANG_DLLM_DENSE_TREE_CONV_SCRATCH": "1",
        "SGLANG_CONV_TREE_DIRECT_PARENT_LOAD": "1",
        "SGLANG_DLLM_FUSED_GDN_DRAFT_PREP": "1",
        "SGLANG_DLLM_GDN_READ_ONLY_DRAFT": "1",
        "SGLANG_DLLM_EAGER_BAKE": "1",
        "SGLANG_DLLM_FULL_Q_ASSUME_FINITE_LOGITS": "1",
        "SGLANG_GDN_CHUNK_SIZE": "64",
        "SGLANG_FLASHINFER_GDN_VERIFY_SM120": "0",
        "FLASHINFER_GDN_VERIFY_SM120": "0",
        "SGLANG_L4_SHARED_SSM_SCRATCH": "1",
        "SGLANG_L4_SM89_GDN_TREE": "1" if args.experimental_sm89_gdn_tree else "0",
        "SGLANG_DLLM_FUSED_QKVZBA_RATIO3": "1",
        "SGLANG_L4_FP8_LMHEAD_INPLACE": "1" if args.lm_head_fp8 else "0",
        "SGLANG_L4_EMBED_QUANT": args.embed_quant,
        "SGLANG_L4_LITETREE_BF16": "1" if args.litetree_bf16 else "0",
    })

    cmd = [
        args.python, "-u", "-m", "sglang.launch_server",
        "--model-path", args.model,
        "--served-model-name", args.served_model_name,
        "--language-only", "--trust-remote-code", "--random-seed", "1234",
        "--dtype", "bfloat16", "--quantization", "awq_marlin", "--kv-cache-dtype", "fp8_e4m3",
        "--context-length", str(args.context_length),
        "--mem-fraction-static", str(args.mem_fraction_static),
        "--chunked-prefill-size", str(args.chunked_prefill_size),
        "--attention-backend", "triton", "--linear-attn-decode-backend", "triton",
        "--linear-attn-prefill-backend", "triton", "--mamba-ssm-dtype", "bfloat16",
        "--max-running-requests", "1", "--max-mamba-cache-size", "1",
        "--disable-radix-cache", "--page-size", "1", "--disable-overlap-schedule",
        "--cuda-graph-bs-decode", "1", "--cuda-graph-backend-decode", "full",
        "--cuda-graph-backend-prefill", "disabled",
        "--dllm-algorithm", "LinearSpec", "--dllm-algorithm-config", str(cfg_path),
        "--no-dllm-fdfo", "--weight-loader-disable-mmap",
        "--tool-call-parser", "qwen3_coder",
        "--host", args.host, "--port", str(args.port),
    ]
    os.execvpe(args.python, cmd, env)


if __name__ == "__main__":
    main()
