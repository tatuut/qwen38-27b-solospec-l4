# Third-Party Notices & Attributions

This repository contains **only lightweight code, patches, runtime hooks, evaluation scripts, diagrams, and raw benchmark JSON results**. No model weights, checkpoints, or upstream binary distributions are bundled here.

Please respect the licenses and terms of the upstream projects and public model checkpoints referenced by this repository:

1. **NVIDIA SoloSpec (`NVlabs/SoloSpec`, `nvidia/Qwen3.8-27B-SoloSpec`)**
   - Upstream SoloSpec code and SGLang patches are developed by NVIDIA Research (`NVlabs/SoloSpec`).
   - `sglang_l4/apply_l4_patches.py` applies a minimal Ada (`sm_89` / 24GB L4) delta on top of an existing `NVlabs/SoloSpec` SGLang checkout.
   - `sglang_l4/kernels/l4_shared_ssm_replay.py` is SPDX-licensed `Apache-2.0` to remain compatible with SGLang's FLA kernel tree.

2. **SGLang (`sgl-project/sglang`)**
   - Licensed under Apache-2.0.

3. **Public Model Checkpoints (downloaded directly by users from HuggingFace)**
   - `jakejb53/Qwen3.8-27B-heretic-W4A16-G32-AutoRound-AWQ`
   - `nvidia/Qwen3.8-27B-SoloSpec` (Two-Pass LoRA + LiteTree)

4. **Appendix Reference Tooling**
   - The preliminary G4 Blackwell hardware probe in the Appendix used upstream `ggml-org/llama.cpp` (MIT) with `unsloth/Qwen3.8-27B-GGUF` and `incoai/Qwen3.8-27B-DFlash2-GGUF`.
