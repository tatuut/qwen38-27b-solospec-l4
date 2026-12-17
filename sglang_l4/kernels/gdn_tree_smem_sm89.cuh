#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kGDN32Nodes = 32;
constexpr int kGDN32KeyHeads = 16;
constexpr int kGDN32ValueHeads = 48;
constexpr int kGDN32KeyDim = 128;
constexpr int kGDN32ValueDim = 128;
constexpr int kGDN32LiveSlots = 6;

__device__ __forceinline__ float g89_mul_rn(float lhs, float rhs) {
  float out;
  asm volatile("mul.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(lhs), "f"(rhs));
  return out;
}
__device__ __forceinline__ float g89_add_rn(float lhs, float rhs) {
  float out;
  asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(lhs), "f"(rhs));
  return out;
}
__device__ __forceinline__ float g89_sub_rn(float lhs, float rhs) {
  float out;
  asm volatile("sub.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(lhs), "f"(rhs));
  return out;
}
__device__ __forceinline__ float g89_fma_rn(float lhs, float rhs, float acc) {
  float out;
  asm volatile("fma.rn.f32 %0, %1, %2, %3;" : "=f"(out) : "f"(lhs), "f"(rhs), "f"(acc));
  return out;
}
__device__ __forceinline__ float g89_rsqrt(float v) {
  float out;
  asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(v));
  return out;
}
__device__ __forceinline__ float g89_warp_sum_32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v = g89_add_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ float g89_warp_sum_16(float v) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1)
    v = g89_add_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ float g89_local_dot_8(const float (&a)[8], const float (&b)[8]) {
  float s = g89_mul_rn(a[1], b[1]);
  s = g89_fma_rn(a[0], b[0], s);
#pragma unroll
  for (int i = 2; i < 8; ++i) s = g89_fma_rn(a[i], b[i], s);
  return g89_warp_sum_16(s);
}

__device__ __forceinline__ void load_bf16x4_to_f32(const bf16_t* ptr, float (&dst)[4]) {
  uint2 vec = *reinterpret_cast<const uint2*>(ptr);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vec);
  float2 f0 = __bfloat1622float2(b2[0]);
  float2 f1 = __bfloat1622float2(b2[1]);
  dst[0] = f0.x; dst[1] = f0.y;
  dst[2] = f1.x; dst[3] = f1.y;
}

__device__ __forceinline__ void load_bf16x8_to_f32(const bf16_t* ptr, float (&dst)[8]) {
  uint4 vec = *reinterpret_cast<const uint4*>(ptr);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vec);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f2 = __bfloat1622float2(b2[i]);
    dst[2 * i] = f2.x;
    dst[2 * i + 1] = f2.y;
  }
}

__device__ __forceinline__ void store_f32_to_bf16x8(bf16_t* ptr, float (&src)[8]) {
  uint4 vec;
  __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&vec);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 r = __floats2bfloat162_rn(src[2 * i], src[2 * i + 1]);
    b2[i] = r;
    float2 f2 = __bfloat1622float2(r);
    src[2 * i] = f2.x;
    src[2 * i + 1] = f2.y;
  }
  *reinterpret_cast<uint4*>(ptr) = vec;
}

template <int kBlockV, int kWarps>
__global__ __launch_bounds__(kWarps * 32) void gdn_tree_smem_sm89_hld_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ a,
    const bf16_t* __restrict__ b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const bf16_t* __restrict__ initial_state_source,
    const int32_t* __restrict__ initial_state_indices,
    const int32_t* __restrict__ parents,
    bf16_t* __restrict__ output,
    float scale) {
  static_assert(kBlockV == 16 || kBlockV == 32);
  static_assert(kWarps == kBlockV / 4);
  constexpr int kVPerSubgroup = kBlockV / (2 * kWarps);
  static_assert(kVPerSubgroup == 2);

  __shared__ int32_t shared_parents[kGDN32Nodes];
  __shared__ int32_t shared_order[kGDN32Nodes];
  __shared__ int32_t shared_store_slot[kGDN32Nodes];
  __shared__ int32_t shared_load_slot[kGDN32Nodes];
  __shared__ float shared_decay[kGDN32Nodes];
  __shared__ float shared_beta[kGDN32Nodes];
  extern __shared__ __align__(16) unsigned char dynamic_shared[];
  auto* branch_states = reinterpret_cast<bf16_t*>(dynamic_shared);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int lane_k = lane & 15;
  const int lane_v = lane >> 4;
  const int value_tiles = kGDN32ValueDim / kBlockV;
  const int value_head = blockIdx.x / value_tiles;
  const int value_tile = blockIdx.x - value_head * value_tiles;
  const int key_head = value_head / (kGDN32ValueHeads / kGDN32KeyHeads);
  const int32_t slot_idx = initial_state_indices[0];
  const bf16_t* prefix = (slot_idx >= 0)
      ? initial_state_source + (static_cast<int64_t>(slot_idx) * kGDN32ValueHeads * kGDN32ValueDim * kGDN32KeyDim)
      : nullptr;

  if (tid < kGDN32Nodes) {
    const float a_exp = __expf(A_log[value_head]);
    const float dt_b = dt_bias[value_head];
    const int g_idx = tid * kGDN32ValueHeads + value_head;
    const float av = __bfloat162float(a[g_idx]);
    const float bv = __bfloat162float(b[g_idx]);
    const float x = av + dt_b;
    const float sp = (x > 20.0f) ? x : __logf(1.0f + __expf(x));
    shared_decay[tid] = __expf(-a_exp * sp);
    shared_beta[tid] = 1.0f / (1.0f + __expf(-bv));
  }

  if (tid == 0) {
    int32_t head_child[kGDN32Nodes];
    int32_t next_sib[kGDN32Nodes];
    int32_t rem_children[kGDN32Nodes];
    int32_t sub_size[kGDN32Nodes];
    int32_t stack[kGDN32Nodes];
    int32_t is_root[kGDN32Nodes];
    int32_t live_slot[kGDN32Nodes];
#pragma unroll
    for (int i = 0; i < kGDN32Nodes; ++i) {
      head_child[i] = -1;
      next_sib[i] = -1;
      rem_children[i] = 0;
      sub_size[i] = 1;
      live_slot[i] = -1;
      shared_store_slot[i] = -1;
      shared_load_slot[i] = -1;
      int p = parents[i];
      if (p < 0 || p >= kGDN32Nodes || p == i) p = -1;
      shared_parents[i] = p;
      is_root[i] = (p < 0) ? 1 : 0;
    }
    for (int i = kGDN32Nodes - 1; i >= 0; --i) {
      int p = shared_parents[i];
      if (p >= 0) {
        next_sib[i] = head_child[p];
        head_child[p] = i;
        rem_children[p] += 1;
      }
    }
    // Topological bottom-up subtree sizes (valid whenever parent < i; run quick BFS order fallback)
    int32_t bfs[kGDN32Nodes];
    int bh = 0, bt = 0;
    for (int r = 0; r < kGDN32Nodes; ++r) if (is_root[r]) bfs[bt++] = r;
    while (bh < bt) {
      int u = bfs[bh++];
      for (int c = head_child[u]; c != -1; c = next_sib[c]) {
        if (bt < kGDN32Nodes) bfs[bt++] = c;
      }
    }
    for (int j = bt - 1; j >= 0; --j) {
      int u = bfs[j];
      int p = shared_parents[u];
      if (p >= 0) sub_size[p] += sub_size[u];
    }

    int out_idx = 0;
    uint32_t visited = 0;
    uint32_t free_slots = (1u << kGDN32LiveSlots) - 1u;
    int prev = -2;
    for (int r = 0; r < kGDN32Nodes; ++r) {
      if (!is_root[r]) continue;
      int sp = 0;
      stack[sp++] = r;
      while (sp > 0) {
        int u = stack[--sp];
        if (visited & (1u << u)) continue;
        visited |= (1u << u);
        shared_order[out_idx] = u;
        int p = shared_parents[u];
        if (p >= 0) {
          if (p != prev) {
            int s = live_slot[p];
            shared_load_slot[out_idx] = s;
            rem_children[p] -= 1;
            if (rem_children[p] == 0 && s >= 0) {
              free_slots |= (1u << s);
              live_slot[p] = -1;
            }
          } else {
            rem_children[p] -= 1;
          }
        }
        if (rem_children[u] >= 2 && free_slots != 0) {
          int s = __ffs(free_slots) - 1;
          free_slots &= ~(1u << s);
          shared_store_slot[out_idx] = s;
          live_slot[u] = s;
        }
        prev = u;
        out_idx++;
        // Collect children and sort by DECREASING sub_size so stack pops SMALLEST subtree FIRST!
        // Thus max live saved branch slots on stack <= floor(log2(N)) <= 5!
        int ch[kGDN32Nodes];
        int rc = 0;
        for (int c = head_child[u]; c != -1; c = next_sib[c]) ch[rc++] = c;
        for (int a_i = 0; a_i < rc; ++a_i) {
          for (int b_i = a_i + 1; b_i < rc; ++b_i) {
            if (sub_size[ch[a_i]] < sub_size[ch[b_i]]) {
              int tmp = ch[a_i]; ch[a_i] = ch[b_i]; ch[b_i] = tmp;
            }
          }
        }
        for (int j = 0; j < rc; ++j) stack[sp++] = ch[j];
      }
    }
    for (int r = 0; r < kGDN32Nodes; ++r) {
      if (!(visited & (1u << r))) {
        shared_parents[r] = -1;
        shared_order[out_idx++] = r;
      }
    }
  }
  __syncthreads();

  float state[kVPerSubgroup][8];
  const int value_base = value_tile * kBlockV;

  auto load_prefix = [&]() {
#pragma unroll
    for (int lv = 0; lv < kVPerSubgroup; ++lv) {
      const int local_v = lane_v + 2 * (warp * kVPerSubgroup + lv);
      const int value_index = value_base + local_v;
      if (prefix != nullptr) {
        const int64_t idx = (static_cast<int64_t>(value_head) * kGDN32ValueDim + value_index) * kGDN32KeyDim + lane_k * 8;
        load_bf16x8_to_f32(&prefix[idx], state[lv]);
      } else {
#pragma unroll
        for (int lk = 0; lk < 8; ++lk) state[lv][lk] = 0.0f;
      }
    }
  };

#pragma unroll 1
  for (int step = 0; step < kGDN32Nodes; ++step) {
    const int node = shared_order[step];
    const int parent = shared_parents[node];
    const int load_slot = shared_load_slot[step];
    if (parent < 0) {
      load_prefix();
    } else if (load_slot >= 0) {
      const int64_t slot_base = static_cast<int64_t>(load_slot) * kBlockV * kGDN32KeyDim;
#pragma unroll
      for (int lv = 0; lv < kVPerSubgroup; ++lv) {
        const int local_v = lane_v + 2 * (warp * kVPerSubgroup + lv);
        load_bf16x8_to_f32(&branch_states[slot_base + local_v * kGDN32KeyDim + lane_k * 8], state[lv]);
      }
    }

    float q4[4], k4[4];
    const int64_t qk_base = (static_cast<int64_t>(node) * kGDN32KeyHeads + key_head) * kGDN32KeyDim + lane * 4;
    load_bf16x4_to_f32(&q[qk_base], q4);
    load_bf16x4_to_f32(&k[qk_base], k4);

    float qn2 = g89_mul_rn(q4[1], q4[1]);
    qn2 = g89_fma_rn(q4[0], q4[0], qn2);
    qn2 = g89_fma_rn(q4[2], q4[2], qn2);
    qn2 = g89_fma_rn(q4[3], q4[3], qn2);
    const float q_inv_scale = g89_mul_rn(g89_rsqrt(g89_add_rn(g89_warp_sum_32(qn2), 1.0e-6f)), scale);

    float kn2 = g89_mul_rn(k4[1], k4[1]);
    kn2 = g89_fma_rn(k4[0], k4[0], kn2);
    kn2 = g89_fma_rn(k4[2], k4[2], kn2);
    kn2 = g89_fma_rn(k4[3], k4[3], kn2);
    const float k_inv = g89_rsqrt(g89_add_rn(g89_warp_sum_32(kn2), 1.0e-6f));

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      q4[i] = g89_mul_rn(q4[i], q_inv_scale);
      k4[i] = g89_mul_rn(k4[i], k_inv);
    }

    const int sl0 = lane_k * 2;
    const int sl1 = sl0 + 1;
    float q8[8], k8[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      q8[i]     = __shfl_sync(0xffffffffu, q4[i], sl0);
      q8[i + 4] = __shfl_sync(0xffffffffu, q4[i], sl1);
      k8[i]     = __shfl_sync(0xffffffffu, k4[i], sl0);
      k8[i + 4] = __shfl_sync(0xffffffffu, k4[i], sl1);
    }

    const float decay = shared_decay[node];
    const float beta_val = shared_beta[node];

#pragma unroll
    for (int lv = 0; lv < kVPerSubgroup; ++lv) {
#pragma unroll
      for (int lk = 0; lk < 8; ++lk) {
        state[lv][lk] = g89_mul_rn(state[lv][lk], decay);
      }
    }

    float delta[kVPerSubgroup];
#pragma unroll
    for (int lv = 0; lv < kVPerSubgroup; ++lv) {
      const int local_v = lane_v + 2 * (warp * kVPerSubgroup + lv);
      const int value_index = value_base + local_v;
      float val = 0.0f;
      if (lane_k == 0) {
        val = __bfloat162float(v[(node * kGDN32ValueHeads + value_head) * kGDN32ValueDim + value_index]);
      }
      val = __shfl_sync(0xffffffffu, val, lane_v * 16);
      const float proj = g89_local_dot_8(state[lv], k8);
      delta[lv] = g89_mul_rn(g89_sub_rn(val, proj), beta_val);
    }

#pragma unroll
    for (int lv = 0; lv < kVPerSubgroup; ++lv) {
#pragma unroll
      for (int lk = 0; lk < 8; ++lk) {
        state[lv][lk] = g89_fma_rn(k8[lk], delta[lv], state[lv][lk]);
      }
    }

#pragma unroll
    for (int lv = 0; lv < kVPerSubgroup; ++lv) {
      const int local_v = lane_v + 2 * (warp * kVPerSubgroup + lv);
      const int value_index = value_base + local_v;
      const float res = g89_local_dot_8(state[lv], q8);
      if (lane_k == 0) {
        output[(node * kGDN32ValueHeads + value_head) * kGDN32ValueDim + value_index] = __float2bfloat16_rn(res);
      }
    }

    const int store_slot = shared_store_slot[step];
    if (store_slot >= 0) {
      const int64_t slot_base = static_cast<int64_t>(store_slot) * kBlockV * kGDN32KeyDim;
#pragma unroll
      for (int lv = 0; lv < kVPerSubgroup; ++lv) {
        const int local_v = lane_v + 2 * (warp * kVPerSubgroup + lv);
        store_f32_to_bf16x8(&branch_states[slot_base + local_v * kGDN32KeyDim + lane_k * 8], state[lv]);
      }
      __syncthreads();
    } else {
#pragma unroll
      for (int lv = 0; lv < kVPerSubgroup; ++lv) {
#pragma unroll
        for (int lk = 0; lk < 8; ++lk) {
          state[lv][lk] = __bfloat162float(__float2bfloat16_rn(state[lv][lk]));
        }
      }
    }
  }
}

template <int kBlockV>
void gdn_tree_smem_sm89_run(
    const tvm::ffi::TensorView q,
    const tvm::ffi::TensorView k,
    const tvm::ffi::TensorView v,
    const tvm::ffi::TensorView a,
    const tvm::ffi::TensorView b,
    const tvm::ffi::TensorView A_log,
    const tvm::ffi::TensorView dt_bias,
    const tvm::ffi::TensorView initial_state_source,
    const tvm::ffi::TensorView initial_state_indices,
    const tvm::ffi::TensorView parents,
    const tvm::ffi::TensorView output,
    double scale) {
  using namespace host;
  constexpr int kWarps = kBlockV / 4;
  constexpr auto kernel = gdn_tree_smem_sm89_hld_kernel<kBlockV, kWarps>;
  DLDevice device = q.device();
  constexpr size_t dynamic_smem = kGDN32LiveSlots * kBlockV * kGDN32KeyDim * sizeof(bf16_t);
  RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem));
  constexpr int blocks = kGDN32ValueHeads * (kGDN32ValueDim / kBlockV);
  LaunchKernel(blocks, kWarps * 32, device, dynamic_smem)(
      kernel,
      static_cast<const bf16_t*>(q.data_ptr()),
      static_cast<const bf16_t*>(k.data_ptr()),
      static_cast<const bf16_t*>(v.data_ptr()),
      static_cast<const bf16_t*>(a.data_ptr()),
      static_cast<const bf16_t*>(b.data_ptr()),
      static_cast<const float*>(A_log.data_ptr()),
      static_cast<const float*>(dt_bias.data_ptr()),
      static_cast<const bf16_t*>(initial_state_source.data_ptr()),
      static_cast<const int32_t*>(initial_state_indices.data_ptr()),
      static_cast<const int32_t*>(parents.data_ptr()),
      static_cast<bf16_t*>(output.data_ptr()),
      static_cast<float>(scale));
}

}  // namespace
