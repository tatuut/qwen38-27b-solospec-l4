# Qwen3.8-27B + SoloSpec on 24GB NVIDIA L4 (`sm_89`)

Lightweight patches, runtime VRAM compression hooks, `llama.cpp` L4 kernel routing patch, evaluation harness, and raw hardware measurements for running **Qwen3.8-27B** on a single **24GB NVIDIA L4 (Ada `sm_89`, 72W TDP, 300 GB/s)** — including an honest look at **Two-Pass vs One-Pass tradeoffs**, **126K SoloSpec vs 200K `llama.cpp` + DFlash 2**, and **occupied-context slowdown**.

> **Zero weights / zero binaries bundled.** This repository contains only small patches, scripts, unit tests, and raw JSON measurements (~150 KB total). Base models are fetched directly from public HuggingFace repositories.

---

## Executive Summary (2026-12-17 Real Hardware Measurements)

| Stack | GPU | Max Context | Short-Prompt Avg (`bench8`) | Code / Math Peak | 111K / 196K Occupied Decode | 196K Cold Prefill | Boot Time | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **SGLang AR Baseline** (`awq_marlin`) | L4 24GB (`sm_89`) | 5.4K | `14.11 tok/s` | `14.19 tok/s` | — | — | ~165s | 19.1 GiB |
| **SGLang + SoloSpec Two-Pass (v1)** | L4 24GB (`sm_89`) | 5.4K | `38.20 tok/s` | `73.65 tok/s` | — | — | 111s | 21.3 GiB |
| **SGLang + SoloSpec Two-Pass + L4 Hooks (v2)** | **L4 24GB (`sm_89`)** | **126,061** | **`45.18 tok/s`** (**3.20×** AR) | **`85.95 tok/s`** (`code_cuda`) | **`71.47 tok/s`** (111K JSON, `3/3`) | — *(111K: 3m21s)* | 99–115s | **21.1 / 22.5 GiB** |
| **`llama.cpp` + DFlash 2 + Hadamard `q4_0` KV** | **L4 24GB (`sm_89`)** | **204,800** | **`46.94 tok/s`** *(empty 200K slot)* | **`75.39 tok/s`** (`code_fib`) | **`21.77 tok/s`** JSON / **`12.04 tok/s`** prose @ 196K | **8m38s** (`378 tok/s`) | 59.7s | **21.7 / 22.5 GiB** |
| *Reference (unoptimized baseline)* `llama.cpp` + DFlash 2 (`q8_0` KV) | G4 Blackwell 96GB (`sm_120`) | 204,800 | `225.91 tok/s` | `352.96 tok/s` | `96.76 tok/s` JSON / `69.17 tok/s` prose @ 196K | 1m22s (`2,388 tok/s`) | 2.6s | 25.9 / 95.6 GiB *(71.3 GB free)* |

> **Honest Takeaway on L4:**
> - **Short-to-medium contexts (up to ~32K–64K)** on a single L4 are genuinely fast and usable — especially for code & math bursts (**64–86 tok/s** with SoloSpec Two-Pass).
> - **At fully occupied ~200K context**, L4 hits hard physical bandwidth & 72W TDP limits: `llama.cpp + DFlash 2` runs accurately (`3/3` buried-fact retrieval at 196K), but sustained prose drops to **12.04 tok/s** and cold prefill takes **8.6 minutes**. For interactive coding agents with huge contexts, this is far slower than frontier cloud APIs; L4 shines best when paired with short/pruned context windows (**32K–64K sweet spot**).
> - **G4 Blackwell 96GB** numbers above are an **unoptimized initial baseline** (plain `llama.cpp` `sm_120` GGUF, before NVFP4 / Blackwell SoloSpec tuning) included strictly as reference data in [`results/g4_blackwell_200k_baseline.json`](results/g4_blackwell_200k_baseline.json).

---

## Why Qwen3.8-27B + SoloSpec Fits & Runs Fast on 24GB L4

NVIDIA's upstream `NVlabs/SoloSpec` targets 96GB Blackwell GPUs (`sm_100` / `sm_120`) and allocates structures that immediately OOM on a 24GB L4 (23,034 MiB with ECC ON in Colab). Five engineering layers made L4 work:

1. **4-bit Base Quantization (`W4A16-G32-AutoRound-AWQ` + Marlin Tensor Core)**
   - BF16 27B weights (~54 GB) cannot fit on 24GB. Serving `jakejb53/Qwen3.8-27B-heretic-W4A16-G32-AutoRound-AWQ` via `awq_marlin` brings base transformer blocks down to ~15–18 GiB.
2. **Shared 1-Layer GDN Scratch + Accepted-Path Replay (`-4.38 GiB`, lossless `max_abs_diff = 0.0`)**
   - Upstream SoloSpec allocates `[48, 2, 32, 48, 128, 128]` BF16 intermediate Gated DeltaNet states (**`4.50 GiB`**).
   - [`sglang_l4/kernels/l4_shared_ssm_replay.py`](sglang_l4/kernels/l4_shared_ssm_replay.py) shares a single physical layer scratch (`96 MiB`) + compact `(k, v, a, b)` replay tape (`~25 MiB`) = **`0.118 GiB`**, replaying only the accepted tree path onto `ssm_states` at commit time (`0.672 ms/round` for 48 layers × 8 accepted tokens).
3. **Zero-Copy Vision Strip (`-0.86 GiB`) + Runtime AWQ Draft-Only LoRA (`_AwqDraftLoraMethod`)**
   - [`sglang_l4/prepare_textonly.py`](sglang_l4/prepare_textonly.py) drops `model.visual.*` and `mtp.*` via symlink view + `language_model_only: true`.
   - `_AwqDraftLoraMethod` in [`sglang_l4/apply_l4_patches.py`](sglang_l4/apply_l4_patches.py) swaps the 185 MB Two-Pass draft LoRA on/off over `awq_marlin` using fused `torch.addmm` (`3.08 ms -> 2.35 ms/draft`, **1.31×**) with zero base-weight duplication.
4. **Post-Load In-Place Compression Hooks (`-3.46 GiB` + `+18.3%` speed)** — [`sglang_l4/hooks/l4_compress_hook.py`](sglang_l4/hooks/l4_compress_hook.py)
   - `lm_head` (`248,320 × 5,120` BF16 → per-row FP8 E4M3 `torch._scaled_mm`, CUDA-Graph safe): **`-1,211.6 MiB`** and **`-11.6 ms/round`**.
   - `embed_tokens` (`248,320 × 5,120` BF16 → per-group-32 INT4): **`-1,743.0 MiB`** (or FP8: `-1,212.0 MiB`).
   - `LiteTree` scorer tables (`parent`/`child` FP32 → BF16 with FP32 promotion inside Triton dot): **`-508 MiB`**, zero target accuracy impact.
   - Combined with `SGLANG_DLLM_CHUNK_PROMPT_CACHE=1`, `SGLANG_DLLM_QWEN_FUSED_REFERENCE_GATED_RMSNORM=1`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, L4 context expands **23.3× (`5,418 -> 126,061` tokens)** — aided by Qwen3.8's 48/64 Gated DeltaNet hybrid architecture requiring only **32 KiB/tok** for FP8 E4M3 KV cache.
5. **SoloSpec Draft Advantage + Optional `sm_89` CUDA Tree Kernel**
   - Because the 27B model drafts for itself via a tiny **185 MB** LoRA adapter + `LiteTree` (mean ~6.98 accepted tokens/round), structured tasks like CUDA/Python code and math burst to **82–86 tok/s** on a 72W L4.
   - [`sglang_l4/kernels/gdn_tree_smem_sm89.cuh`](sglang_l4/kernels/gdn_tree_smem_sm89.cuh) is an experimental Ada `sm_89` 48 KiB SMEM GDN tree verify kernel (standalone microbench: `10.13 ms -> 7.89 ms/48L`, **1.28×**, `max_abs_diff = 1.53e-5`, opt-in via `--experimental-sm89-gdn-tree`).

---

## Tradeoff Note: Two-Pass vs One-Pass SoloSpec

- **Only Two-Pass was benchmarked.** At the time of testing (2026-12-17), `NVlabs/SoloSpec`'s `one-pass` directory states *"Code only · checkpoint coming soon"* and HuggingFace `nvidia/Qwen3.8-27B-SoloSpec` publishes **Two-Pass weights only**.
- **Two-Pass vs One-Pass tradeoff:**
  - **Two-Pass (tested):** Tiny LoRA adapter (**185 MB**, `92.3M` params) — very memory-light on 24GB L4, leaving maximum VRAM for KV cache. However, each speculation round reads the 27B base weights **twice** (draft pass with LoRA ON + verify pass with LoRA OFF), capping average L4 decode speed at **~45 tok/s** under the 300 GB/s / 72W TDP envelope.
  - **One-Pass (not yet published):** Uses a larger LoRA (~808 MB, `403.8M` params) to draft & verify in a **single** weight read — heavier in VRAM, but designed for higher throughput once checkpoints and CUDA-Graph support are available.

---

## Track 1 (SoloSpec 126K) vs Track 2 (`llama.cpp` + DFlash 2, 200K) on L4

- **Why Track 1 stops at ~126K while Track 2 reaches 200K:** SGLang uses 8-bit `fp8_e4m3` KV (`32 KiB/tok`) + PyTorch/CUDA-Graph overhead, capping L4 at `126,061` tokens. `llama.cpp` (`b13409+`) supports built-in **Hadamard-rotated `q4_0` KV** (`18 KiB/tok`) with minimal runtime overhead, fitting `204,800` tokens (`Peak 22,210 / 23,034 MiB`, `0 MiB` drift) even with ECC ON.
- **Allocated-empty 200K vs Occupied 196K (L4 `llama.cpp` + `GGML_MMVQ_MAX=2` + DFlash 2):**

| Occupied Prompt Length | Prefill Time (TTFT) | Prefill Speed | Decode Speed (JSON extraction) | Sustained 256-tok Prose Decode | 3-Fact Retrieval |
|---:|---:|---:|---:|---:|---|
| Short (`bench8`, empty 200K slot) | `0.39–0.51s` | — | **`46.94 tok/s`** avg (`75.39` peak) | — | — |
| `32,000` tok | `48.1s` | `665.6 tok/s` | `52.96 tok/s` | — | `3/3` PASS |
| `63,877` tok (~64K) | `109.3s` | `584.5 tok/s` | `40.68 tok/s` | — | `3/3` PASS |
| `127,955` tok (~128K) | `274.5s` | `466.1 tok/s` | `29.34 tok/s` | — | `3/3` PASS |
| `195,693` tok (~196K) | `517.5s` (8m38s) | `378.2 tok/s` | **`21.77 tok/s`** | **`12.04 tok/s`** (`195,713` tok) | `3/3` PASS |

Both engines sit pinned at L4's **72W TDP limit** (`70.9W` SGLang / `71.5W` `llama.cpp`).

---

## Lightweight Quality Sanity Checks (Not Full Academic Benchmarks)

To verify that our in-place `lm_head` FP8 / `embed_tokens` INT4 / `LiteTree` BF16 hooks and Hadamard `q4_0` KV do not cause obvious quantization collapse, we ran four lightweight automated checks via [`eval/eval_quality_longctx.py`](eval/eval_quality_longctx.py) *(note: these are engineering sanity checks, not full MMLU/GPQA/LiveCodeBench evaluations)*:

| Check | SGLang SoloSpec L4 (126K hooks) | `llama.cpp` DFlash 2 L4 (200K `q4_0` KV) |
|---|---|---|
| 40-problem integer multiplication (`seed=7`) | **`40 / 40`** | **`40 / 40`** |
| Strict deep-nested JSON + checksum | **PASS** | **PASS** |
| 8-constraint Python `TTLLRUCache` (executed in subprocess) | **PASS** (`63.37 tok/s`) | **PASS** (`63.21 tok/s`) |
| Long-context 3-fact extraction (15% / 55% / 88% positions) | **`3/3`** @ `55.7K` & `111.4K` | **`3/3`** @ `32K`, `64K`, `128K`, `196K` |
| Abliteration refusal check (`abli_check`) | `0` refusals (Heretic AWQ) | `0` refusals |

---

## Quickstart

### Track 1: SGLang + SoloSpec Two-Pass (126K on L4)
1. Set up upstream `NVlabs/SoloSpec` (`serving/sglang_qwen38/setup.sh`) into your SGLang workspace.
2. Download public HuggingFace checkpoints:
   - Base: `jakejb53/Qwen3.8-27B-heretic-W4A16-G32-AutoRound-AWQ`
   - Draft LoRA + LiteTree: `nvidia/Qwen3.8-27B-SoloSpec`
3. Strip vision tower (zero-copy symlinks) and apply our minimal L4 delta:
   ```bash
   python sglang_l4/prepare_textonly.py \
     --src /path/to/qwen38-heretic-awq-g32 \
     --dst /path/to/qwen38-heretic-awq-g32-textonly

   python sglang_l4/apply_l4_patches.py --sglang-root /path/to/sglang
   ```
4. Launch the 126K L4 server (compression hooks auto-wire via `sglang_l4/hooks/sitecustomize.py`):
   ```bash
   python sglang_l4/launch_l4.py \
     --python /path/to/venv/bin/python \
     --model /path/to/qwen38-heretic-awq-g32-textonly \
     --lora /path/to/qwen38-solospec \
     --solospec-repo /path/to/SoloSpec \
     --sglang-python /path/to/sglang/python \
     --flashinfer-dir /path/to/flashinfer_0615 \
     --port 8000
   ```

### Track 2: `llama.cpp` + L4 MMQ Patch + DFlash 2 (200K on L4)
1. Download `unsloth/Qwen3.8-27B-GGUF` (`UD-Q4_K_XL`) and `incoai/Qwen3.8-27B-DFlash2-GGUF` (`Q4_K_M`).
2. Build with [`llamacpp_l4/0001-l4-mmvq-crossover.patch`](llamacpp_l4/0001-l4-mmvq-crossover.patch) and serve:
   ```bash
   TARGET_GGUF=/path/to/Qwen3.8-27B-UD-Q4_K_XL.gguf \
   DRAFT_GGUF=/path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
   bash llamacpp_l4/build_and_run_l4.sh
   ```

### Local Unit Tests & Evaluation
```bash
# CPU-only unit test for FP8 lm_head & FP8/INT4 embed_tokens hooks
python eval/test_l4_compress_hook_local.py

# KV quantization attention-KL simulation (FP8 E4M3 vs E5M2 vs Q4_0 vs Hadamard vs TurboQuant)
python eval/bench_polarquant_sim.py

# Run 4-suite benchmark against any OpenAI-compatible endpoint
python eval/eval_quality_longctx.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen3.8-27B-Heretic-SoloSpec \
  --suites bench8,code8,mathjson,needle \
  --depths 32000,64000
```

---

## Known Limitations & Caveats
- **Cold server startup (Track 1):** `awq_marlin` runtime weight repacking (~48–53s) + CUDA Graph capture (~18–20s) = **~99–115s** total boot time on L4.
- **HiCache + LinearSpec:** Boots cleanly with `--max-mamba-cache-size 4` (`111,731` tok), but upstream `LinearSpec.init_prompt_cache_input()` resets `prefix_indices` on new requests, so Turn-2 16K TTFT did not drop (`20.12s -> 19.92s`, see [`results/l4_sglang_solospec_hicache.json`](results/l4_sglang_solospec_hicache.json)).
- **`llama.cpp --fit on` + DFlash 2:** Avoid `--fit on` with DFlash 2 on L4 (`--fit` can under-account the 1.14 GiB drafter and OOM during draft load); pass explicit `--ctx-size`.

---

## 日本語サマリー
- NVIDIA 公式では Blackwell (96GB) 向けだった **SoloSpec** を、24GB の **NVIDIA L4 (`sm_89`)** 上で完動させる最小パッチ・圧縮フック・再現評価スクリプト・実測 JSON をまとめた**重みなしの超軽量リポジトリ**です。
- **L4 に載せて高速化できた主な技術要素**：
  1. ベースモデルの 4-bit 量子化（AWQ-G32 / Marlin）＋ Vision 切り落とし（`-0.86 GiB`）
  2. SoloSpec 48層 GDN 中間状態の **1層共有スクラッチ＋リプレイテープ化**（`4.50 GiB -> 0.118 GiB`、**`-4.38 GiB`**、誤差ゼロ）
  3. AWQ 重みへの直接 Draft LoRA 適用（`torch.addmm` 融合、重み複製なし）
  4. 起動後インプレース圧縮フック（`lm_head` FP8 / `embed_tokens` INT4 / `LiteTree` BF16 で計 **`-3.46 GiB`**）→ L4 文脈を **5.4K → 126K（23.3倍）** に拡張、速度も **14.1 → 平均 45.2 tok/s（コード最大 86 tok/s）** へ向上
- **Two-Pass / One-Pass のトレードオフ**：NVIDIA から One-Pass 重みが未公開のため、今回は **Two-Pass** で検証しています。Two-Pass はドラフター LoRA が 185 MB と非常に軽量で L4 に載せやすい反面、1 ラウンドで 27B 重みを 2 回読むため速度上限は下がります。
- **正直な限界**：`llama.cpp + DFlash 2 + Hadamard Q4_0 KV` なら L4 単体でも 200K 文脈確保自体は可能ですが（空枠 200K 短文 `46.9 tok/s`）、実際に 196K まで埋めると **12.0〜21.8 tok/s・初回読込 8.6 分** まで減速します。L4 単体の実用スイートスポットは **32K〜64K** です。
- **G4 Blackwell 96GB** の数値は最適化前の初期ベースライン実測として参考値のみ収録しています。

---

## Repository Layout
```text
├── README.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── sglang_l4/
│   ├── apply_l4_patches.py            # Minimal L4 delta patcher over NVlabs/SoloSpec SGLang
│   ├── prepare_textonly.py            # Zero-copy text-only symlink view (-0.86 GiB)
│   ├── launch_l4.py                   # Parameterized 126K L4 SoloSpec Two-Pass launcher
│   ├── solospec_l4_twopass.yaml       # Two-Pass LinearSpec config template
│   ├── hooks/
│   │   ├── l4_compress_hook.py        # FP8 lm_head / INT4|FP8 embed_tokens / BF16 LiteTree (-3.46 GiB)
│   │   └── sitecustomize.py           # Chains SoloSpec runtime_overrides + lazy import hooks
│   └── kernels/
│       ├── l4_shared_ssm_replay.py    # Shared 1-layer GDN scratch + Triton replay (-4.38 GiB)
│       ├── gdn_tree_smem_sm89.cuh     # Experimental sm_89 48 KiB SMEM GDN tree verify kernel
│       └── gdn_tree_smem_sm89.py      # TVM-FFI JIT loader
├── llamacpp_l4/
│   ├── 0001-l4-mmvq-crossover.patch   # GGML_MMVQ_MAX=2 override for 72W L4 (llama.cpp b13409+)
│   └── build_and_run_l4.sh            # Reproducible sm_89 CUDA build & 200K DFlash 2 server script
├── eval/
│   ├── eval_quality_longctx.py        # 4-suite evaluator (bench8, code8, mathjson, long-ctx retrieval)
│   ├── bench_polarquant_sim.py        # KV cache quantization attention-KL simulation
│   └── test_l4_compress_hook_local.py # Local CPU unit tests for compression hooks
└── results/
    ├── l4_sglang_solospec_126k.json
    ├── l4_sglang_solospec_126k_qual.json
    ├── l4_sglang_solospec_hicache.json
    ├── l4_llamacpp_dflash2_200k.json
    └── g4_blackwell_200k_baseline.json
```
