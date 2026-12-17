#!/usr/bin/env python3
"""Apply minimal NVIDIA L4 (24GB, sm_89) SoloSpec patches on top of an NVlabs/SoloSpec SGLang checkout.

Changes applied (idempotent):
  1. qwen3_vl.py & qwen3_5.py & http_server.py:
       Support `language_model_only=True` (skip visual tower allocation & VLM warmup, -0.86 GiB)
       and guard AWQ quantized layers that store `qweight` instead of `weight`.
  2. linear_spec.py:
       Add `_AwqDraftLoraMethod` with fused `torch.addmm` (-0.73 ms/draft) so SoloSpec Two-Pass
       LoRA toggles cleanly on top of AWQ-Marlin weights with zero base-weight duplication.
  3. memory_pool.py, gdn_backend.py, hybrid_linear_attn_backend.py + l4_shared_ssm_replay.py:
       Replace 48-layer `[48, 2, 32, 48, 128, 128]` BF16 intermediate SSM scratch (4.50 GiB)
       with a shared 1-layer scratch + compact replay tape (0.118 GiB, -4.38 GiB saved) and
       lossless accepted-path Triton replay kernel (`max_abs_diff = 0.0`).
  4. gdn_triton.py + gdn_tree_smem_sm89.{cuh,py}:
       Install optional Ada `sm_89` 48 KiB SMEM GDN 32-node tree verify CUDA kernel
       (gated behind `SGLANG_L4_SM89_GDN_TREE=1`).

Usage:
    python sglang_l4/apply_l4_patches.py --sglang-root /path/to/sglang
"""

from __future__ import annotations

import argparse
import pathlib
import py_compile
import shutil
import subprocess


def replace_exact(path: pathlib.Path, target: str, replacement: str, root: pathlib.Path, count: int = 1) -> None:
    txt = path.read_text(encoding="utf-8")
    n = txt.count(target)
    if n != count:
        raise RuntimeError(
            f"{path}: expected {count} occurrences of target, found {n}\n"
            f"Target head:\n{target[:300]}"
        )
    path.write_text(txt.replace(target, replacement, count), encoding="utf-8")
    print(f"Patched {path.relative_to(root)} ({count}x)")


def replace_all(path: pathlib.Path, target: str, replacement: str, root: pathlib.Path, min_count: int = 1) -> None:
    txt = path.read_text(encoding="utf-8")
    n = txt.count(target)
    if n < min_count:
        raise RuntimeError(
            f"{path}: expected >= {min_count} occurrences of target, found {n}\n"
            f"Target head:\n{target[:300]}"
        )
    path.write_text(txt.replace(target, replacement), encoding="utf-8")
    print(f"Patched {path.relative_to(root)} ({n}x)")


def apply_patches(sglang_root: pathlib.Path) -> None:
    sglang = sglang_root / "python" / "sglang"
    if not sglang.is_dir():
        raise FileNotFoundError(f"SGLang python package not found under: {sglang}")

    kernels_src = pathlib.Path(__file__).resolve().parent / "kernels"

    # ------------------------------------------------------------------
    # 1. qwen3_vl.py: support language_model_only=True without allocating visual tower
    # ------------------------------------------------------------------
    qwen3_vl = sglang / "srt" / "models" / "qwen3_vl.py"
    if "self.language_model_only" not in qwen3_vl.read_text(encoding="utf-8"):
        replace_exact(
            qwen3_vl,
            """        self.visual = Qwen3VLMoeVisionModel(
            config.vision_config,
            # NOTE: Qwen3-VL vision encoder currently supports BitsAndBytes 4-bit quantization.
            # Other quantization methods (e.g., GPTQ, AWQ) are untested and may not be supported.
            quant_config=None,
            norm_eps=getattr(config, "rms_norm_eps", 1e-6),
            prefix=add_prefix("model.visual", prefix),
            use_data_parallel=self.use_data_parallel,
        )""",
            """        self.language_model_only = bool(
            getattr(config, "language_model_only", False)
            or getattr(config, "language_only", False)
            or getattr(config, "vision_config", None) is None
        )
        if not self.language_model_only:
            self.visual = Qwen3VLMoeVisionModel(
                config.vision_config,
                # NOTE: Qwen3-VL vision encoder currently supports BitsAndBytes 4-bit quantization.
                # Other quantization methods (e.g., GPTQ, AWQ) are untested and may not be supported.
                quant_config=None,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                prefix=add_prefix("model.visual", prefix),
                use_data_parallel=self.use_data_parallel,
            )
        else:
            self.visual = None""",
            sglang_root,
        )
        replace_exact(
            qwen3_vl,
            """        # deepstack
        self.deepstack_visual_indexes = config.vision_config.deepstack_visual_indexes
        self.num_deepstack_embeddings = len(self.deepstack_visual_indexes)""",
            """        # deepstack
        self.deepstack_visual_indexes = (
            []
            if self.language_model_only
            else config.vision_config.deepstack_visual_indexes
        )
        self.num_deepstack_embeddings = len(self.deepstack_visual_indexes)""",
            sglang_root,
        )
    else:
        print("qwen3_vl.py init already patched.")

    if "if self.language_model_only:" not in qwen3_vl.read_text(encoding="utf-8"):
        replace_exact(
            qwen3_vl,
            """        hidden_states = general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.model,
            multimodal_model=self,
            positions=positions,
            use_deepstack=self.use_deepstack,
            pp_proxy_tensors=pp_proxy_tensors,
        )""",
            """        if self.language_model_only:
            hidden_states = self.model(
                input_ids,
                positions,
                forward_batch,
                pp_proxy_tensors=pp_proxy_tensors,
            )
        else:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model,
                multimodal_model=self,
                positions=positions,
                use_deepstack=self.use_deepstack,
                pp_proxy_tensors=pp_proxy_tensors,
            )""",
            sglang_root,
        )
    else:
        print("qwen3_vl.py forward already patched.")

    # ------------------------------------------------------------------
    # 2. qwen3_5.py: guard self.visual & AWQ .weight checks
    # ------------------------------------------------------------------
    qwen3_5 = sglang / "srt" / "models" / "qwen3_5.py"
    if 'if self.visual is None and "visual" in name:' not in qwen3_5.read_text(encoding="utf-8"):
        if "if self.visual is not None" not in qwen3_5.read_text(encoding="utf-8"):
            replace_exact(
                qwen3_5,
                "        self.deepstack_visual_indexes = self.visual.deepstack_visual_indexes",
                """        self.deepstack_visual_indexes = (
            self.visual.deepstack_visual_indexes
            if self.visual is not None
            else []
        )""",
                sglang_root,
                count=2,
            )
        replace_exact(
            qwen3_5,
            """        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "mtp" in name:
                continue
            if "language_model" in name:""",
            """        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "mtp" in name:
                continue
            if self.visual is None and "visual" in name:
                continue
            if "language_model" in name:""",
            sglang_root,
            count=2,
        )
    else:
        print("qwen3_5.py visual guard already patched.")

    if 'hasattr(self.in_proj_qkvz, "weight")' not in qwen3_5.read_text(encoding="utf-8"):
        replace_exact(
            qwen3_5,
            """        reference_split_proj = (
            os.environ.get("SGLANG_DLLM_QWEN_REFERENCE_SPLIT_PROJ", "1") == "1"
            and self.attn_tp_size == 1
            and self.in_proj_qkvz.weight.dtype == torch.bfloat16
            and self.in_proj_ba.weight.dtype == torch.bfloat16
        )""",
            """        reference_split_proj = (
            os.environ.get("SGLANG_DLLM_QWEN_REFERENCE_SPLIT_PROJ", "1") == "1"
            and self.attn_tp_size == 1
            and hasattr(self.in_proj_qkvz, "weight")
            and hasattr(self.in_proj_ba, "weight")
            and self.in_proj_qkvz.weight.dtype == torch.bfloat16
            and self.in_proj_ba.weight.dtype == torch.bfloat16
        )""",
            sglang_root,
        )
    else:
        print("qwen3_5.py reference_split_proj already patched.")

    # ------------------------------------------------------------------
    # 3. linear_spec.py: runtime draft-only LoRA on AWQ-Marlin (fused addmm)
    # ------------------------------------------------------------------
    linear_spec = sglang / "srt" / "dllm" / "algorithm" / "linear_spec.py"
    ls_txt = linear_spec.read_text(encoding="utf-8")
    if "_AwqDraftLoraMethod" not in ls_txt:
        replace_exact(
            linear_spec,
            """def _get_primary_weight_param(module) -> torch.nn.Parameter:
    \"\"\"Return the Parameter holding the primary weight tensor.
    Compressed-tensors INT4 stores it under `weight_packed`; FP8 / BF16 use `weight`.
    \"\"\"
    if hasattr(module, "weight_packed"):
        return module.weight_packed
    return module.weight""",
            """def _get_primary_weight_param(module) -> torch.nn.Parameter:
    \"\"\"Return the Parameter holding the primary weight tensor.
    Compressed-tensors INT4 stores it under `weight_packed`; AWQ uses `qweight`; FP8 / BF16 use `weight`.
    \"\"\"
    if hasattr(module, "weight_packed"):
        return module.weight_packed
    if hasattr(module, "qweight"):
        return module.qweight
    return module.weight


class _AwqDraftLoraMethod:
    \"\"\"Runtime draft-only LoRA wrapper around AWQ/AWQMarlin LinearMethod.

    Verify and AR passes keep `module.quant_method` set to the untouched
    `base_method` (zero overhead, 100% lossless). Draft passes and draft CUDA
    graphs bind `module.quant_method` to this wrapper, computing
    `base_method.apply(layer, x, bias) + ((x @ lora_A_T) @ lora_B_T)` via
    fused `torch.addmm` with zero base-weight duplication.
    \"\"\"

    def __init__(
        self,
        base_method,
        lora_a_t: torch.Tensor,
        lora_b_t: torch.Tensor,
    ) -> None:
        self.base_method = base_method
        self.lora_a_t = lora_a_t
        self.lora_b_t = lora_b_t

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.base_method.apply(layer, x, bias)
        x_2d = x.reshape(-1, x.shape[-1])
        a_t = self.lora_a_t
        b_t = self.lora_b_t
        x_in = x_2d.to(a_t.dtype) if x_2d.dtype != a_t.dtype else x_2d
        out_2d = out.view(-1, out.shape[-1])
        h = torch.mm(x_in, a_t)
        if b_t.dtype == out_2d.dtype:
            torch.addmm(out_2d, h, b_t, out=out_2d)
        else:
            out_2d.add_(torch.mm(h, b_t).to(out_2d.dtype))
        return out""",
            sglang_root,
        )

        replace_exact(
            linear_spec,
            """        self._draft_bf16_nvfp4_ops = []
        self._draft_nvfp4_attn_ops = []""",
            """        self._draft_bf16_nvfp4_ops = []
        self._draft_nvfp4_attn_ops = []
        self._awq_draft_lora_ops = []""",
            sglang_root,
        )

        replace_exact(
            linear_spec,
            """        if self._lora_deltas:""",
            """        if self._lora_deltas or self._awq_draft_lora_ops:""",
            sglang_root,
        )

        replace_exact(
            linear_spec,
            """        self._draft_bf16_nvfp4_ops = []
        draft_bf16_nvfp4 = (""",
            """        self._draft_bf16_nvfp4_ops = []
        if self._awq_draft_lora_ops and self._lora_mode != "draft_only":
            raise NotImplementedError(
                "AWQMarlin SoloSpec runtime LoRA currently requires lora_mode=draft_only"
            )
        draft_bf16_nvfp4 = (""",
            sglang_root,
        )

        replace_exact(
            linear_spec,
            """            for module in self._draft_nvfp4_attn_ops:
                self._draft_nvfp4_swap_on(module)""",
            """            for module in self._draft_nvfp4_attn_ops:
                self._draft_nvfp4_swap_on(module)
            for module, _base_method, draft_method in self._awq_draft_lora_ops:
                module.quant_method = draft_method""",
            sglang_root,
            count=2,
        )

        replace_all(
            linear_spec,
            """        for module in self._draft_nvfp4_attn_ops:
            self._draft_nvfp4_swap_off(module)""",
            """        for module in self._draft_nvfp4_attn_ops:
            self._draft_nvfp4_swap_off(module)
        for module, base_method, _draft_method in self._awq_draft_lora_ops:
            module.quant_method = base_method""",
            sglang_root,
            min_count=2,
        )

        replace_all(
            linear_spec,
            """            for module in self._draft_nvfp4_attn_ops:
                self._draft_nvfp4_swap_off(module)""",
            """            for module in self._draft_nvfp4_attn_ops:
                self._draft_nvfp4_swap_off(module)
            for module, base_method, _draft_method in self._awq_draft_lora_ops:
                module.quant_method = base_method""",
            sglang_root,
            min_count=2,
        )

        replace_all(
            linear_spec,
            """                for module in self._draft_nvfp4_attn_ops:
                    self._draft_nvfp4_swap_off(module)""",
            """                for module in self._draft_nvfp4_attn_ops:
                    self._draft_nvfp4_swap_off(module)
                for module, base_method, _draft_method in self._awq_draft_lora_ops:
                    module.quant_method = base_method""",
            sglang_root,
            min_count=1,
        )

        replace_exact(
            linear_spec,
            """                param = _get_primary_weight_param(o_module)
                delta_dev = None
                if not rolling_factors_only:
                    o_cache_key = f"layer.{layer_idx}.o"
                    if o_cache_key in dense_cache:
                        delta_dev = dense_cache[o_cache_key].to(
                            device=param.device, non_blocking=True
                        )
                    else:
                        param, delta_dev = _merged_delta(projs["o_proj"], o_module)
                        if dense_cache_enabled:
                            dense_cache_build[o_cache_key] = (
                                delta_dev.detach().to(device="cpu").contiguous()
                            )
                    deltas.append((param, delta_dev, o_module))""",
            """                param = _get_primary_weight_param(o_module)
                delta_dev = None
                if hasattr(o_module, "qweight") and not self._rolling_canvas_enabled:
                    if projs["o_proj"].get("magnitude") is not None:
                        raise NotImplementedError("DoRA is not supported on AWQMarlin base")
                    act_dtype = getattr(model_runner, "dtype", torch.bfloat16)
                    a_t = projs["o_proj"]["lora_A"].to(device=param.device, dtype=torch.float32).t().to(act_dtype).contiguous()
                    b_t = (projs["o_proj"]["lora_B"].to(device=param.device, dtype=torch.float32).t() * float(scale)).to(act_dtype).contiguous()
                    base_method = o_module.quant_method
                    draft_method = _AwqDraftLoraMethod(base_method, a_t, b_t)
                    self._awq_draft_lora_ops.append((o_module, base_method, draft_method))
                elif not rolling_factors_only:
                    o_cache_key = f"layer.{layer_idx}.o"
                    if o_cache_key in dense_cache:
                        delta_dev = dense_cache[o_cache_key].to(
                            device=param.device, non_blocking=True
                        )
                    else:
                        param, delta_dev = _merged_delta(projs["o_proj"], o_module)
                        if dense_cache_enabled:
                            dense_cache_build[o_cache_key] = (
                                delta_dev.detach().to(device="cpu").contiguous()
                            )
                    deltas.append((param, delta_dev, o_module))""",
            sglang_root,
        )

        replace_exact(
            linear_spec,
            """                param = _get_primary_weight_param(ln_module)
                delta_dev = None
                if not rolling_factors_only:
                    out_cache_key = f"layer.{layer_idx}.out"
                    if out_cache_key in dense_cache:
                        delta_dev = dense_cache[out_cache_key].to(
                            device=param.device, non_blocking=True
                        )
                    else:
                        param, delta_dev = _merged_delta(
                            projs["out_proj"], ln_module
                        )
                        if dense_cache_enabled:
                            dense_cache_build[out_cache_key] = (
                                delta_dev.detach().to(device="cpu").contiguous()
                            )
                    deltas.append((param, delta_dev, ln_module))""",
            """                param = _get_primary_weight_param(ln_module)
                delta_dev = None
                if hasattr(ln_module, "qweight") and not self._rolling_canvas_enabled:
                    if projs["out_proj"].get("magnitude") is not None:
                        raise NotImplementedError("DoRA is not supported on AWQMarlin base")
                    act_dtype = getattr(model_runner, "dtype", torch.bfloat16)
                    a_t = projs["out_proj"]["lora_A"].to(device=param.device, dtype=torch.float32).t().to(act_dtype).contiguous()
                    b_t = (projs["out_proj"]["lora_B"].to(device=param.device, dtype=torch.float32).t() * float(scale)).to(act_dtype).contiguous()
                    base_method = ln_module.quant_method
                    draft_method = _AwqDraftLoraMethod(base_method, a_t, b_t)
                    self._awq_draft_lora_ops.append((ln_module, base_method, draft_method))
                elif not rolling_factors_only:
                    out_cache_key = f"layer.{layer_idx}.out"
                    if out_cache_key in dense_cache:
                        delta_dev = dense_cache[out_cache_key].to(
                            device=param.device, non_blocking=True
                        )
                    else:
                        param, delta_dev = _merged_delta(
                            projs["out_proj"], ln_module
                        )
                        if dense_cache_enabled:
                            dense_cache_build[out_cache_key] = (
                                delta_dev.detach().to(device="cpu").contiguous()
                            )
                    deltas.append((param, delta_dev, ln_module))""",
            sglang_root,
        )
    else:
        print("linear_spec.py already patched.")

    # ------------------------------------------------------------------
    # 4. http_server.py: skip VLM image warmup when --language-only
    # ------------------------------------------------------------------
    http_server = sglang / "srt" / "entrypoints" / "http_server.py"
    if 'getattr(server_args, "language_only", False)' not in http_server.read_text(encoding="utf-8"):
        replace_exact(
            http_server,
            '    is_vlm = bool(model_info.get("has_image_understanding", False)) and not is_mps()',
            '    is_vlm = (\n        bool(model_info.get("has_image_understanding", False))\n        and not is_mps()\n        and not getattr(server_args, "language_only", False)\n    )',
            sglang_root,
        )
    else:
        print("http_server.py warmup already patched.")

    # ------------------------------------------------------------------
    # 5. Copy custom L4 kernels into SGLang tree
    # ------------------------------------------------------------------
    l4_replay_mod = sglang / "kernels" / "ops" / "attention" / "fla" / "l4_shared_ssm_replay.py"
    shutil.copy2(kernels_src / "l4_shared_ssm_replay.py", l4_replay_mod)
    print(f"Installed {l4_replay_mod.relative_to(sglang_root)}")

    sm89_cuh = sglang / "jit_kernel" / "csrc" / "attention" / "gdn_tree_smem_sm89.cuh"
    sm89_py = sglang / "jit_kernel" / "gdn_tree_smem_sm89.py"
    sm89_cuh.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(kernels_src / "gdn_tree_smem_sm89.cuh", sm89_cuh)
    shutil.copy2(kernels_src / "gdn_tree_smem_sm89.py", sm89_py)
    print(f"Installed {sm89_cuh.relative_to(sglang_root)} and {sm89_py.relative_to(sglang_root)}")

    # ------------------------------------------------------------------
    # 6. Shared 1-layer GDN scratch + replay tape (-4.38 GiB VRAM)
    # ------------------------------------------------------------------
    memory_pool_py = sglang / "srt" / "mem_cache" / "memory_pool.py"
    if "self.l4_shared_ssm_enabled" not in memory_pool_py.read_text(encoding="utf-8"):
        replace_exact(
            memory_pool_py,
            """                intermediate_ssm_shape = (
                    num_mamba_layers,
                    spec_state_size + 1,
                    speculative_num_draft_tokens,
                    temporal_state_shape[0],
                    temporal_state_shape[1],
                    temporal_state_shape[2],
                )
                intermediate_ssm_state_cache = torch.zeros(
                    size=intermediate_ssm_shape,
                    dtype=(
                        torch.float32
                        if (
                            os.environ.get(
                                "SGLANG_DLLM_FP32_INTERMEDIATE_SSM", "0"
                            )
                            == "1"
                        )
                        else ssm_dtype
                    ),
                    device="cuda",
                )""",
            """                intermediate_ssm_shape = (
                    num_mamba_layers,
                    spec_state_size + 1,
                    speculative_num_draft_tokens,
                    temporal_state_shape[0],
                    temporal_state_shape[1],
                    temporal_state_shape[2],
                )
                self.l4_shared_ssm_enabled = (
                    os.environ.get("SGLANG_L4_SHARED_SSM_SCRATCH", "0") == "1"
                    and spec_state_size == 1
                    and os.environ.get("SGLANG_DLLM_FP32_INTERMEDIATE_SSM", "0") != "1"
                )
                if self.l4_shared_ssm_enabled:
                    hv, v_dim, k_dim = temporal_state_shape
                    h_k = getattr(cache_params.shape, "num_k_heads_per_tp", hv)
                    self._l4_shared_ssm_phys = torch.zeros(
                        size=(
                            1,
                            spec_state_size + 1,
                            speculative_num_draft_tokens,
                            hv,
                            v_dim,
                            k_dim,
                        ),
                        dtype=ssm_dtype,
                        device="cuda",
                    )
                    intermediate_ssm_state_cache = self._l4_shared_ssm_phys.expand(
                        num_mamba_layers,
                        spec_state_size + 1,
                        speculative_num_draft_tokens,
                        hv,
                        v_dim,
                        k_dim,
                    )
                    self.l4_replay_k = torch.empty(
                        (num_mamba_layers, speculative_num_draft_tokens, h_k, k_dim),
                        dtype=ssm_dtype,
                        device="cuda",
                    )
                    self.l4_replay_v = torch.empty(
                        (num_mamba_layers, speculative_num_draft_tokens, hv, v_dim),
                        dtype=ssm_dtype,
                        device="cuda",
                    )
                    self.l4_replay_a = torch.empty(
                        (num_mamba_layers, speculative_num_draft_tokens, hv),
                        dtype=torch.float32,
                        device="cuda",
                    )
                    self.l4_replay_b = torch.empty(
                        (num_mamba_layers, speculative_num_draft_tokens, hv),
                        dtype=torch.float32,
                        device="cuda",
                    )
                    self.l4_replay_A_log = torch.empty(
                        (num_mamba_layers, hv),
                        dtype=torch.float32,
                        device="cuda",
                    )
                    self.l4_replay_dt_bias = torch.empty(
                        (num_mamba_layers, hv),
                        dtype=torch.float32,
                        device="cuda",
                    )
                    self.l4_replay_parent = torch.full(
                        (speculative_num_draft_tokens,),
                        -1,
                        dtype=torch.int32,
                        device="cuda",
                    )
                    self.l4_replay_linear_parent = torch.arange(
                        -1,
                        speculative_num_draft_tokens - 1,
                        dtype=torch.int32,
                        device="cuda",
                    )
                    self.l4_replay_path = torch.zeros(
                        (speculative_num_draft_tokens,),
                        dtype=torch.int32,
                        device="cuda",
                    )
                    self.l4_replay_path_len = torch.zeros(
                        (1,), dtype=torch.int32, device="cuda"
                    )
                    self.l4_replay_precomputed_flag = torch.zeros(
                        (1,), dtype=torch.int32, device="cuda"
                    )
                else:
                    self._l4_shared_ssm_phys = None
                    intermediate_ssm_state_cache = torch.zeros(
                        size=intermediate_ssm_shape,
                        dtype=(
                            torch.float32
                            if (
                                os.environ.get(
                                    "SGLANG_DLLM_FP32_INTERMEDIATE_SSM", "0"
                                )
                                == "1"
                            )
                            else ssm_dtype
                        ),
                        device="cuda",
                    )""",
            sglang_root,
        )
        replace_exact(
            memory_pool_py,
            """                mem_usage_bytes += get_tensor_size_bytes(
                    self._intermediate_conv_window_phys
                )""",
            """                mem_usage_bytes += get_tensor_size_bytes(
                    self._intermediate_conv_window_phys
                )
                if getattr(self, "l4_shared_ssm_enabled", False):
                    mem_usage_bytes -= get_tensor_size_bytes(
                        self.mamba_cache.intermediate_ssm
                    )
                    l4_bytes = get_tensor_size_bytes(self._l4_shared_ssm_phys) + sum(
                        get_tensor_size_bytes(t)
                        for t in (
                            self.l4_replay_k,
                            self.l4_replay_v,
                            self.l4_replay_a,
                            self.l4_replay_b,
                            self.l4_replay_A_log,
                            self.l4_replay_dt_bias,
                            self.l4_replay_parent,
                            self.l4_replay_linear_parent,
                            self.l4_replay_path,
                            self.l4_replay_path_len,
                            self.l4_replay_precomputed_flag,
                        )
                    )
                    mem_usage_bytes += l4_bytes
                    logger.info(
                        "L4 Shared 1-Layer GDN Scratch + Replay Tape active: physical=%.3f GiB (saved ~4.38 GiB)",
                        l4_bytes / GB,
                    )""",
            sglang_root,
        )
    else:
        print("memory_pool.py L4 shared scratch already patched.")

    gdn_backend_py = sglang / "srt" / "layers" / "attention" / "linear" / "gdn_backend.py"
    if "l4_shared_ssm_enabled" not in gdn_backend_py.read_text(encoding="utf-8"):
        replace_exact(
            gdn_backend_py,
            """            else:
                core_attn_out = self.kernel_dispatcher.target_verify(
                    q=query,
                    k=key,
                    v=value,
                    a=a,
                    b=b,
                    cache_indices=checkpoint_ssm_cache_indices,
                    query_start_loc=query_start_loc,
                    intermediate_state_indices=checkpoint_intermediate_state_indices,
                    workspace_key=(layer.layer_id, scratch_offset),
                    **verify_kwargs,
                )""",
            """            else:
                _l4_mp = getattr(self.req_to_token_pool, "mamba_pool", None)
                if (
                    getattr(_l4_mp, "l4_shared_ssm_enabled", False)
                    and batch_size == 1
                    and scratch_offset == 0
                ):
                    _l4_idx = self.req_to_token_pool.mamba_map[layer.layer_id]
                    _l4_t = int(key.shape[1])
                    _l4_mp.l4_replay_k[_l4_idx, :_l4_t].copy_(key[0, :_l4_t])
                    _l4_mp.l4_replay_v[_l4_idx, :_l4_t].copy_(value[0, :_l4_t])
                    _l4_mp.l4_replay_a[_l4_idx, :_l4_t].copy_(
                        a.reshape(-1, layer.num_v_heads)[:_l4_t]
                    )
                    _l4_mp.l4_replay_b[_l4_idx, :_l4_t].copy_(
                        b.reshape(-1, layer.num_v_heads)[:_l4_t]
                    )
                    _l4_mp.l4_replay_A_log[_l4_idx].copy_(layer.A_log.float())
                    _l4_mp.l4_replay_dt_bias[_l4_idx].copy_(layer.dt_bias.float())
                    if _l4_idx == 0:
                        if retrieve_parent_token is not None:
                            _l4_mp.l4_replay_parent[:_l4_t].copy_(
                                retrieve_parent_token.reshape(-1)[:_l4_t]
                            )
                        else:
                            _l4_mp.l4_replay_parent[:_l4_t].copy_(
                                _l4_mp.l4_replay_linear_parent[:_l4_t]
                            )
                        _l4_mp.l4_replay_precomputed_flag.fill_(
                            1 if verify_kwargs.get("precomputed_gates", False) else 0
                        )
                core_attn_out = self.kernel_dispatcher.target_verify(
                    q=query,
                    k=key,
                    v=value,
                    a=a,
                    b=b,
                    cache_indices=checkpoint_ssm_cache_indices,
                    query_start_loc=query_start_loc,
                    intermediate_state_indices=checkpoint_intermediate_state_indices,
                    workspace_key=(layer.layer_id, scratch_offset),
                    **verify_kwargs,
                )""",
            sglang_root,
        )
    else:
        print("gdn_backend.py L4 shared scratch already patched.")

    hybrid_backend_py = sglang / "srt" / "layers" / "attention" / "hybrid_linear_attn_backend.py"
    if "l4_replay_accepted_path_ssm" not in hybrid_backend_py.read_text(encoding="utf-8"):
        replace_exact(
            hybrid_backend_py,
            """from sglang.kernels.ops.attention.fla.gdn_accepted_path_replay import (
    commit_gdn_accepted_path_replay,
    replay_gdn_accepted_path_shadow,
)""",
            """from sglang.kernels.ops.attention.fla.gdn_accepted_path_replay import (
    commit_gdn_accepted_path_replay,
    replay_gdn_accepted_path_shadow,
)
from sglang.kernels.ops.attention.fla.l4_shared_ssm_replay import (
    l4_replay_accepted_path_ssm,
)""",
            sglang_root,
        )
        replace_exact(
            hybrid_backend_py,
            """        elif not _reference_ssm and not accepted_path_replay_commit:
            fused_mamba_state_scatter_with_mask(
                ssm_states,
                intermediate_state_cache,
                state_indices_tensor,
                effective_commit_steps,
            )""",
            """        elif (
            getattr(shadow_pool, "l4_shared_ssm_enabled", False)
            and request_number == 1
            and not _reference_ssm
            and not accepted_path_replay_commit
        ):
            l4_replay_accepted_path_ssm(
                ssm_states=ssm_states,
                A_log_all=shadow_pool.l4_replay_A_log,
                dt_bias_all=shadow_pool.l4_replay_dt_bias,
                k_tape=shadow_pool.l4_replay_k,
                v_tape=shadow_pool.l4_replay_v,
                a_tape=shadow_pool.l4_replay_a,
                b_tape=shadow_pool.l4_replay_b,
                parent_buf=shadow_pool.l4_replay_parent,
                selected_step=effective_commit_steps[:1],
                state_indices=state_indices_tensor[:1],
                path_buf=shadow_pool.l4_replay_path,
                path_len_buf=shadow_pool.l4_replay_path_len,
                precomputed_flag=shadow_pool.l4_replay_precomputed_flag,
                bv=16,
            )
        elif not _reference_ssm and not accepted_path_replay_commit:
            fused_mamba_state_scatter_with_mask(
                ssm_states,
                intermediate_state_cache,
                state_indices_tensor,
                effective_commit_steps,
            )""",
            sglang_root,
        )
        replace_exact(
            hybrid_backend_py,
            """        _combined_commit = (
            not accepted_path_replay_commit
            and""",
            """        _combined_commit = (
            not (
                getattr(shadow_pool, "l4_shared_ssm_enabled", False)
                and request_number == 1
            )
            and not accepted_path_replay_commit
            and""",
            sglang_root,
        )
    else:
        print("hybrid_linear_attn_backend.py L4 shared scratch already patched.")

    # ------------------------------------------------------------------
    # 7. gdn_triton.py: wire optional sm_89 48 KiB SMEM GDN tree verify inside target_verify()
    # ------------------------------------------------------------------
    gdn_triton_py = sglang / "srt" / "layers" / "attention" / "linear" / "kernels" / "gdn_triton.py"
    if "SGLANG_L4_SM89_GDN_TREE" not in gdn_triton_py.read_text(encoding="utf-8"):
        replace_exact(
            gdn_triton_py,
            """        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            # target_verify specific parameters""",
            """        if (
            os.environ.get("SGLANG_L4_SM89_GDN_TREE", "0") == "1"
            and retrieve_parent_token is not None
            and not precomputed_gates
            and valid_seq_lens is None
            and gate_source_offsets is None
            and replay_shadow_prefix_tape is None
            and replay_checkpoint_free_alpha_tape is None
            and replay_branch_checkpoint_alpha_tape is None
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and tuple(q.shape) == (1, 32, 16, 128)
            and tuple(k.shape) == (1, 32, 16, 128)
            and tuple(v.shape) == (1, 32, 48, 128)
            and a.numel() == 32 * 48
            and b.numel() == 32 * 48
        ):
            from sglang.jit_kernel.gdn_tree_smem_sm89 import gdn_tree_smem_sm89

            out_sm89 = gdn_tree_smem_sm89(
                q=q.contiguous().view(32, 16, 128),
                k=k.contiguous().view(32, 16, 128),
                v=v.contiguous().view(32, 48, 128),
                a=a.contiguous().view(32, 48),
                b=b.contiguous().view(32, 48),
                A_log=A_log.contiguous(),
                dt_bias=dt_bias.contiguous(),
                initial_state_source=ssm_states,
                initial_state_indices=cache_indices[:1].contiguous(),
                parents=retrieve_parent_token.reshape(-1)[:32].contiguous(),
                scale=128**-0.5,
            )
            return out_sm89.unsqueeze(0)
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            # target_verify specific parameters""",
            sglang_root,
        )
    else:
        print("gdn_triton.py sm_89 GDN tree verify already patched.")

    # Bytecode compile check
    for p in (
        qwen3_vl,
        qwen3_5,
        linear_spec,
        http_server,
        l4_replay_mod,
        sm89_py,
        memory_pool_py,
        gdn_backend_py,
        hybrid_backend_py,
        gdn_triton_py,
    ):
        py_compile.compile(str(p), doraise=True)
        print(f"Compiled OK: {p.relative_to(sglang_root)}")

    subprocess.run(["git", "-C", str(sglang_root), "status", "-s"], check=False)
    print("L4_PATCHES_APPLIED_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang-root", required=True, help="Path to NVlabs/SoloSpec patched SGLang checkout")
    args = ap.parse_args()
    apply_patches(pathlib.Path(args.sglang_root))


if __name__ == "__main__":
    main()
