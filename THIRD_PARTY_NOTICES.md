# Third-Party Notices & Attributions

This repository contains **only lightweight code, patches, runtime hooks, evaluation scripts, and raw benchmark JSON results**. No model weights, checkpoints, or upstream binary distributions are bundled here.

Please respect the licenses and terms of the upstream projects and public model checkpoints referenced by this repository:

1. **NVIDIA SoloSpec (`NVlabs/SoloSpec`, `nvidia/Qwen3.8-27B-SoloSpec`)**
   - Upstream SoloSpec code and SGLang patches are developed by NVIDIA Research (`NVlabs/SoloSpec`).
   - `sglang_l4/apply_l4_patches.py` applies a minimal Ada (`sm_89` / 24GB L4) delta on top of an existing `NVlabs/SoloSpec` SGLang checkout.
   - `sglang_l4/kernels/l4_shared_ssm_replay.py` is SPDX-licensed `Apache-2.0` to remain compatible with SGLang's FLA kernel tree.

2. **SGLang (`sgl-project/sglang`)**
   - Licensed under Apache-2.0.

3. **`llama.cpp` (`ggml-org/llama.cpp`)**
   - Licensed under MIT. Built-in Hadamard KV rotation (`PR #21038`) and DFlash speculative decoding are upstream `llama.cpp` features.

4. **`hanxiao/Qwen3.8-27B-UD-Q4_K_XL-L4`**
   - `llamacpp_l4/0001-l4-mmvq-crossover.patch` ports the `GGML_MMVQ_MAX` runtime threshold override idea originally demonstrated by `hanxiao` for 72W L4 GPUs onto newer `llama.cpp` (`b13409+` / `mmvq.cu`).
   - The 40-problem arithmetic sanity test (`seed=7`) in `eval/eval_quality_longctx.py` mirrors `hanxiao`'s `verify-quality.sh` methodology for comparability.

5. **Public Model Checkpoints (downloaded directly by users from HuggingFace)**
   - `jakejb53/Qwen3.8-27B-heretic-W4A16-G32-AutoRound-AWQ`
   - `nvidia/Qwen3.8-27B-SoloSpec` (Two-Pass LoRA + LiteTree)
   - `unsloth/Qwen3.8-27B-GGUF` (`UD-Q4_K_XL`)
   - `incoai/Qwen3.8-27B-DFlash2-GGUF` (`Q4_K_M`)
