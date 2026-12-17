# Qwen3.8-27B + SoloSpec (Two-Pass) on 24GB NVIDIA L4 (`sm_89`)

Lightweight Ada (`sm_89`) patches, post-load in-place VRAM compression hooks, evaluation harness, and raw hardware measurements for running **NVIDIA SoloSpec (Two-Pass)** with **Qwen3.8-27B** on a single **24GB NVIDIA L4 (72W TDP, 300 GB/s)**.

> **Zero weights / zero binaries bundled.** This repository contains only minimal patches, hooks, scripts, visual cards, and raw JSON measurements. Base checkpoints are fetched directly from public HuggingFace repos.
>
> **Scope note:** All main benchmarks in this repository evaluate **SoloSpec (SGLang)** on NVIDIA L4 (`sm_89`). Non-SoloSpec experiments (e.g. `llama.cpp` 200K on L4) are intentionally excluded from the main results; only a brief preliminary hardware trial on Colab G4 (Blackwell 96GB) is included at the bottom as an **Appendix** for future optimization context.

![Qwen3.8-27B + SoloSpec on NVIDIA L4 Benchmark](assets/l4_solospec_bench.png)

---

## Measured Results on NVIDIA L4 (`23,034 MiB`, ECC ON, 2026-12-17)

| Configuration (SGLang, `awq_marlin`, `fp8_e4m3` KV) | Max Context | Short-Prompt Avg (`bench8`, Greedy) | Code / Math Peak | Verified Long-Context | Cold Boot | Peak VRAM | Avg Power |
|---|---:|---:|---:|---|---:|---:|---:|
| **AR Baseline** (`awq_marlin`, no spec) | `5,418` | `14.11 tok/s` | `14.19 tok/s` | — | ~165s | `19.1 GiB` | — |
| **SoloSpec Two-Pass (v1)** (`shared GDN` + `AWQ LoRA`) | `5,418` | `38.20 tok/s` (`2.71×`) | `73.65 tok/s` (`code_fib`) | `4K` (`621 t/s` prefill) | `111.1s` | `21.3 GiB` | — |
| **SoloSpec Two-Pass + Compression Hooks (v2)** | **`126,061`** (`23.3×`) | **`45.18 tok/s`** (**`3.20×`**) | **`85.95 tok/s`** (`code_cuda`) / **`82.38`** (`math_mod`) | **`55.7K`** (`83.2s` prefill, `127.3 t/s` JSON, `3/3`)<br>**`111.4K`** (`201.3s` prefill, `71.5 t/s` JSON, `3/3`) | `99–115s` | **`21.1 / 22.5 GiB`** | `70.9W` *(72W TDP cap)* |

> **Honest Practical Takeaway for L4:**
> - **Short-to-medium contexts (up to ~32K):** Genuinely fast on a single 72W L4 — especially structured code & math bursts (**64–86 tok/s**) because the 27B model drafts for itself via a tiny **185 MB** LoRA adapter (`~6.98` mean accepted tokens/round).
> - **Long contexts (~111K):** Fits and retrieves accurately (`3/3` buried facts at 111,353 tokens), **but cold prefill alone takes 201.3 seconds (3m21s)** on L4's 72W TDP envelope. For practical interactive usage, a single L4 is best suited to short/pruned context windows.

---

## How 27B + SoloSpec Fits & Runs Fast on 24GB L4

Upstream `NVlabs/SoloSpec` targets 96GB Blackwell GPUs (`sm_100` / `sm_120`) and OOMs immediately on 24GB L4. Five engineering pieces unlock L4:

### 1. Shared 1-Layer GDN Scratch + Accepted-Path Replay (`-4.38 GiB`, lossless)
![Shared 1-Layer GDN Scratch + Replay Tape](assets/gdn_shared_scratch.png)
- Upstream SoloSpec allocates `[48, 2, 32, 48, 128, 128]` BF16 intermediate Gated DeltaNet states (**`4.50 GiB`**) so all 48 layers can hold 32 speculative branches simultaneously.
- [`sglang_l4/kernels/l4_shared_ssm_replay.py`](sglang_l4/kernels/l4_shared_ssm_replay.py) reuses a single physical layer scratch (`96 MiB`) across all 48 layers and records only compact `(k, v, a, b)` inputs onto a **`25 MiB`** replay tape (**`0.118 GiB`** total, **`-4.38 GiB` saved**). At commit time, a custom Triton kernel replays **only the accepted path** (~7 tokens) onto `ssm_states` in **`0.672 ms/round`** with **`max_abs_diff = 0.000000`**.

### 2. 4-Bit AWQ Base + Zero-Copy Vision Strip (`-0.86 GiB`) + AWQ Draft LoRA Wrapper
- Base weights: `jakejb53/Qwen3.8-27B-heretic-W4A16-G32-AutoRound-AWQ` served via `awq_marlin`, with vision tower (`model.visual.*`) & unused `mtp.*` stripped via zero-copy symlinks ([`sglang_l4/prepare_textonly.py`](sglang_l4/prepare_textonly.py)).
- `_AwqDraftLoraMethod` in [`sglang_l4/apply_l4_patches.py`](sglang_l4/apply_l4_patches.py) applies the **185 MB** Two-Pass draft LoRA dynamically on top of packed AWQ `qweight` via fused `torch.addmm` (`3.08 -> 2.35 ms/draft`, **1.31×**) with zero base-weight duplication and zero verify-pass overhead.

### 3. Post-Load In-Place Compression Hooks (`-3.46 GiB` & `+18.3%` decode)
Implemented via zero-core-patch Python import hooks ([`sglang_l4/hooks/l4_compress_hook.py`](sglang_l4/hooks/l4_compress_hook.py) + [`sitecustomize.py`](sglang_l4/hooks/sitecustomize.py)) that execute right after weight load and **before** KV pool allocation:
- **`lm_head` BF16 → FP8 E4M3 (`torch._scaled_mm`, CUDA-Graph safe):** **`-1,211.6 MiB`** and **`-11.6 ms/round`**.
- **`embed_tokens` BF16 → per-group-32 INT4:** **`-1,743.0 MiB`** (or `fp8`: `-1,212.0 MiB`).
- **`LiteTree` scorer tables FP32 → BF16:** **`-508 MiB`** (FP32 promotion inside Triton dot; zero target quality loss).
- Combined with `SGLANG_DLLM_CHUNK_PROMPT_CACHE=1`, `SGLANG_DLLM_QWEN_FUSED_REFERENCE_GATED_RMSNORM=1`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, L4 context expands **23.3× (`5,418 -> 126,061` tokens)** — helped by Qwen3.8's 48/64 GDN hybrid design needing only **32 KiB/tok** for FP8 E4M3 KV.

### 4. Experimental Ada `sm_89` 48 KiB SMEM GDN Tree Verify Kernel
- [`sglang_l4/kernels/gdn_tree_smem_sm89.cuh`](sglang_l4/kernels/gdn_tree_smem_sm89.cuh) fits 32-node GDN tree verification into L4's 48 KiB active SMEM budget (standalone 48-layer microbench: `10.13 -> 7.89 ms`, **1.28×**, `max_abs_diff = 1.53e-5`). Opt-in via `--experimental-sm89-gdn-tree`.

---

## Tradeoff Note: Two-Pass vs One-Pass & Future Roadmap

- **Two-Pass tested (One-Pass not yet published):** At testing time (2026-12-17), `NVlabs/SoloSpec` `one-pass` states *"Code only · checkpoint coming soon"* and HF `nvidia/Qwen3.8-27B-SoloSpec` publishes **Two-Pass weights only**.
  - **Two-Pass tradeoff:** Ultra-lightweight drafter (**185 MB** LoRA only), ideal for tight 24GB VRAM — at the cost of reading the 27B weights **twice per round** (draft + verify), which caps L4 average decode at **~45 tok/s**.
  - **Future One-Pass upside:** Once One-Pass checkpoints are published (or distilled), single-pass weight reads can raise average decode throughput further.
- **Startup latency & ultra-long context roadmap:** SGLang's AWQ→Marlin runtime repack (~48–53s) + CUDA Graph capture (~18–20s) gives **~99–115s** cold boot, and FP8 KV caps L4 at ~126K. Reducing boot time to ~5–8s and scaling context further on 24GB L4 would require porting SoloSpec (dynamic LoRA + LiteTree + GDN tree verify) into `llama.cpp` C++/CUDA with 4-bit KV.

---

## Lightweight Quality Sanity Checks (Not Full Academic Benchmarks)

To verify our in-place compression hooks do not cause obvious accuracy collapse, we ran four lightweight automated checks via [`eval/eval_quality_longctx.py`](eval/eval_quality_longctx.py) *(engineering sanity checks, not full MMLU/GPQA/LiveCodeBench evaluations)*:

| Check (`exp_b`: FP8 `lm_head` + INT4 `embed` + BF16 `LiteTree`) | Result | Raw Evidence |
|---|---|---|
| 40-problem integer multiplication (`seed=7`) | **`40 / 40`** | [`results/l4_sglang_solospec_126k_qual.json`](results/l4_sglang_solospec_126k_qual.json) |
| Strict deep-nested JSON + checksum | **PASS** | [`results/l4_sglang_solospec_126k_qual.json`](results/l4_sglang_solospec_126k_qual.json) |
| 8-constraint Python `TTLLRUCache` (executed in subprocess) | **PASS** (`63.37 tok/s`) | [`results/l4_sglang_solospec_126k_qual.json`](results/l4_sglang_solospec_126k_qual.json) |
| Long-context 3-fact extraction (15% / 55% / 88% positions) | **`3/3`** @ `55.7K` & **`3/3`** @ `111.4K` | [`results/l4_sglang_solospec_126k.json`](results/l4_sglang_solospec_126k.json) |
| Abliteration refusal check (`abli_check`) | `0` refusals (Heretic AWQ) | [`results/l4_sglang_solospec_126k.json`](results/l4_sglang_solospec_126k.json) |

---

## Quickstart (L4 SoloSpec Two-Pass, 126K)

1. Install upstream `NVlabs/SoloSpec` (`serving/sglang_qwen38/setup.sh`) into your SGLang workspace.
2. Fetch public checkpoints from HuggingFace:
   - Base: `jakejb53/Qwen3.8-27B-heretic-W4A16-G32-AutoRound-AWQ`
   - Draft LoRA + LiteTree: `nvidia/Qwen3.8-27B-SoloSpec`
3. Strip vision tower (zero-copy symlinks) and apply the minimal L4 delta:
   ```bash
   python sglang_l4/prepare_textonly.py \
     --src /path/to/qwen38-heretic-awq-g32 \
     --dst /path/to/qwen38-heretic-awq-g32-textonly

   python sglang_l4/apply_l4_patches.py --sglang-root /path/to/sglang
   ```
4. Launch the 126K L4 server:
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
5. Run local hook unit tests (CPU-only) or endpoint evaluation:
   ```bash
   python eval/test_l4_compress_hook_local.py
   python eval/eval_quality_longctx.py \
     --base-url http://127.0.0.1:8000/v1 \
     --model Qwen3.8-27B-Heretic-SoloSpec \
     --suites bench8,code8,mathjson,needle \
     --depths 32000,64000
   ```

### Known Limitations
- **Cold server boot:** ~99–115s due to runtime `awq_marlin` repack + CUDA Graph capture.
- **HiCache + LinearSpec:** Boots cleanly with `--max-mamba-cache-size 4` (`111,731` tok), but upstream `LinearSpec.init_prompt_cache_input()` resets `prefix_indices` on new requests, so Turn-2 16K TTFT did not drop (`20.12s -> 19.92s`; see [`results/l4_sglang_solospec_hicache.json`](results/l4_sglang_solospec_hicache.json)).

---

## 日本語サマリー
- 96GB Blackwell 向けだった **NVIDIA SoloSpec** を、24GB **L4 (`sm_89`)** 上で完動させるための最小差分パッチ・起動後圧縮フック・検証スクリプト・実測 JSON 一式です（モデル重みゼロ）。
- **L4 で動いた主な工夫**：48層 GDN 中間状態の **1層共有スクラッチ＋リプレイテープ化（`-4.38 GiB`・誤差 0）**、AWQ 量子化重みへの直差し Draft LoRA ラッパー（重み複製なし）、Vision 切り落とし（`-0.86 GiB`）、起動後インプレース圧縮フック（`lm_head` FP8 / `embed_tokens` INT4 / `LiteTree` BF16 で **`-3.46 GiB`**）。
- **結果と正直な限界**：L4 単体で通常 14.1 → 平均 **45.2 tok/s**（コード最大 **86.0 tok/s**）、文脈 **5.4K → 126K**（111K での 3 情報読み取り 3/3 確認）を達成。ただし 111K 初回読込に約 3 分 21 秒かかるため、L4 単体は **短〜中短文向け** です。One-Pass 重み公開で平均速度、将来の `llama.cpp` 移植で起動時間と読込長のさらなる改善余地があります。

---

## Appendix: Preliminary Hardware Trial on Colab G4 (Blackwell 96GB) *(Non-SoloSpec / Unoptimized)*

> **Note:** This appendix is **not** a SoloSpec measurement and is excluded from our main L4 SoloSpec claims. Before optimizing SoloSpec NVFP4 on Blackwell (`sm_120`), we ran a quick unoptimized hardware probe on Google Colab **G4** (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `97,887 MiB`, `600W`, measured `1,456.6 GB/s` stream bandwidth) using plain upstream `llama.cpp` (`UD-Q4_K_XL` + `DFlash 2`, `n_ctx=204,800`) to check long-context headroom and VRAM sharing capacity.

| Trial Config (G4 Blackwell 96GB, `llama.cpp` `sm_120`, `204.8K` ctx) | Warm Boot | Short-Prompt Avg (`bench8`) | Code / Math Peak | 196K Occupied Prefill | 196K Occupied Decode | Peak VRAM (Free for Sharing) |
|---|---:|---:|---:|---:|---:|---:|
| `q4_0` KV | `3.27s` | `219.20 tok/s` | `341.05 tok/s` | `82.1s` (`2,383 t/s`) | `134.3` JSON / `71.8` prose (`3/3`) | `22.8 / 95.6 GiB` (`72.8 GiB` free) |
| `q8_0` KV | `2.60s` | `225.91 tok/s` | `352.96 tok/s` | `81.9s` (`2,388 t/s`) | `96.8` JSON / `69.2` prose (`3/3`) | `25.9 / 95.6 GiB` (`69.6 GiB` free) |

Raw trial JSON: [`results/appendix_g4_blackwell_trial.json`](results/appendix_g4_blackwell_trial.json). Native Blackwell NVFP4 + SoloSpec optimization on G4 is planned as a separate future exploration.
