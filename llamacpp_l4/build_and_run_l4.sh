#!/usr/bin/env bash
# Build & launch llama.cpp (sm_89) with L4 MMVQ->MMQ crossover patch + DFlash 2 + Hadamard Q4_0 KV (200K ctx)
# Verified on Google Colab L4 (ECC-ON, 23,034 MiB VRAM): 204,800 ctx, 0 OOM, 46.94 tok/s short / 12.0-21.8 tok/s @ 196K.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-./work-llamacpp-l4}"
LCPP_DIR="${WORK}/llama.cpp"
PATCH_FILE="${SCRIPT_DIR}/0001-l4-mmvq-crossover.patch"
MODELS_DIR="${MODELS_DIR:-./models-gguf}"
TARGET_GGUF="${TARGET_GGUF:-${MODELS_DIR}/Qwen3.8-27B-UD-Q4_K_XL.gguf}"
DRAFT_GGUF="${DRAFT_GGUF:-${MODELS_DIR}/Qwen3.8-27B-DFlash2-Q4_K_M.gguf}"
CTX_SIZE="${CTX_SIZE:-204800}"
KV_TYPE="${KV_TYPE:-q4_0}"
PORT="${PORT:-8020}"
CUDA_ARCH="${CUDA_ARCH:-89}"

mkdir -p "${WORK}" "${MODELS_DIR}"

if [ ! -d "${LCPP_DIR}/.git" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LCPP_DIR}"
fi

git -C "${LCPP_DIR}" checkout -- ggml/src/ggml-cuda/mmvq.cu
git -C "${LCPP_DIR}" apply "${PATCH_FILE}"

if [ ! -x "${LCPP_DIR}/build/bin/llama-server" ]; then
  cmake -S "${LCPP_DIR}" -B "${LCPP_DIR}/build" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DGGML_CUDA_FA_ALL_QUANTS=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build "${LCPP_DIR}/build" --target llama-server llama-bench -j "$(nproc)"
fi

echo "=== llama-server ready: ${LCPP_DIR}/build/bin/llama-server ==="
if [ ! -f "${TARGET_GGUF}" ] || [ ! -f "${DRAFT_GGUF}" ]; then
  echo "Download public GGUF checkpoints first:"
  echo "  Target: unsloth/Qwen3.8-27B-GGUF (UD-Q4_K_XL) -> ${TARGET_GGUF}"
  echo "  Draft : incoai/Qwen3.8-27B-DFlash2-GGUF (Q4_K_M) -> ${DRAFT_GGUF}"
  exit 0
fi

# Note: pass explicit --ctx-size (avoid --fit on with DFlash 2, which can under-estimate drafter VRAM).
GGML_MMVQ_MAX=2 exec "${LCPP_DIR}/build/bin/llama-server" \
  --model "${TARGET_GGUF}" \
  --alias "Qwen3.8-27B-UD-Q4_K_XL" \
  -ngl 99 \
  --ctx-size "${CTX_SIZE}" \
  --parallel 1 \
  --flash-attn on \
  --ctx-checkpoints 4 \
  --checkpoint-min-step 16384 \
  -ub 256 \
  -b 2048 \
  --cache-type-k "${KV_TYPE}" \
  --cache-type-v "${KV_TYPE}" \
  --spec-type draft-dflash \
  --spec-draft-model "${DRAFT_GGUF}" \
  --spec-draft-ngl 99 \
  --spec-draft-n-max 7 \
  --spec-draft-n-min 1 \
  --spec-draft-p-min 0.0 \
  -bs \
  --jinja \
  --host 127.0.0.1 \
  --port "${PORT}"
