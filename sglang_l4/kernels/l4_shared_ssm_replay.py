# SPDX-License-Identifier: Apache-2.0
"""L4 (sm_89) memory-frugal shared-scratch GDN accepted-path state replay."""

import torch
import triton
import triton.language as tl


@triton.jit
def _build_l4_accepted_path_kernel(
    parent_buf_ptr,
    selected_step_ptr,
    path_out_ptr,
    path_len_ptr,
    MAX_STEPS: tl.constexpr,
):
    sel = tl.load(selected_step_ptr).to(tl.int32)
    cnt = 0
    if (sel >= 0) & (sel < MAX_STEPS):
        cur = sel
        for _ in range(MAX_STEPS):
            if (cur >= 0) & (cur < MAX_STEPS):
                cnt += 1
                nxt = tl.load(parent_buf_ptr + cur).to(tl.int32)
                cur = tl.where(
                    (nxt >= 0) & (nxt < MAX_STEPS) & (nxt != cur),
                    nxt,
                    -1,
                )
    tl.store(path_len_ptr, cnt)
    if cnt > 0:
        cur = sel
        for i in range(MAX_STEPS):
            if i < cnt:
                tl.store(path_out_ptr + (cnt - 1 - i), cur)
                cur = tl.load(parent_buf_ptr + cur).to(tl.int32)


@triton.jit
def _l4_replay_accepted_path_ssm_kernel(
    ssm_states_ptr,
    A_log_all_ptr,
    dt_bias_all_ptr,
    k_tape_ptr,
    v_tape_ptr,
    a_tape_ptr,
    b_tape_ptr,
    state_indices_ptr,
    path_ptr,
    path_len_ptr,
    precomputed_flag_ptr,
    ssm_stride_l,
    ssm_stride_s,
    ssm_stride_hv,
    ssm_stride_v,
    ssm_stride_k,
    tape_k_stride_l,
    tape_k_stride_t,
    tape_k_stride_h,
    tape_v_stride_l,
    tape_v_stride_t,
    tape_v_stride_hv,
    tape_ab_stride_l,
    tape_ab_stride_t,
    HV: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    MAX_STEPS: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
):
    i_lhv = tl.program_id(0)
    i_v = tl.program_id(1)
    i_l = i_lhv // HV
    i_hv = i_lhv % HV
    i_h = i_hv // (HV // H)

    dst = tl.load(state_indices_ptr).to(tl.int32)
    path_len = tl.load(path_len_ptr).to(tl.int32)
    if (dst < 0) | (path_len <= 0):
        return

    precomputed = tl.load(precomputed_flag_ptr).to(tl.int32) != 0

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    p_ssm = (
        ssm_states_ptr
        + i_l * ssm_stride_l
        + dst * ssm_stride_s
        + i_hv * ssm_stride_hv
        + o_v[None, :] * ssm_stride_v
        + o_k[:, None] * ssm_stride_k
    )
    b_h = tl.load(p_ssm, mask=mask_h, other=0.0).to(tl.float32)

    b_A_log = tl.load(A_log_all_ptr + i_l * HV + i_hv).to(tl.float32)
    b_dt_bias = tl.load(dt_bias_all_ptr + i_l * HV + i_hv).to(tl.float32)

    for idx_in_path in range(MAX_STEPS):
        if idx_in_path < path_len:
            step = tl.load(path_ptr + idx_in_path).to(tl.int32)
            p_k = k_tape_ptr + i_l * tape_k_stride_l + step * tape_k_stride_t + i_h * tape_k_stride_h + o_k
            p_v = v_tape_ptr + i_l * tape_v_stride_l + step * tape_v_stride_t + i_hv * tape_v_stride_hv + o_v
            p_a = a_tape_ptr + i_l * tape_ab_stride_l + step * tape_ab_stride_t + i_hv
            p_b = b_tape_ptr + i_l * tape_ab_stride_l + step * tape_ab_stride_t + i_hv

            b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
            b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
            b_a = tl.load(p_a).to(tl.float32)
            b_b = tl.load(p_b).to(tl.float32)

            b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))

            if precomputed:
                b_decay = b_a
                b_beta = b_b
            else:
                x = b_a + b_dt_bias
                softplus_x = tl.where(
                    x <= SOFTPLUS_THRESHOLD,
                    tl.log(1.0 + tl.exp(x)),
                    x,
                )
                b_g = -tl.exp(b_A_log) * softplus_x
                b_beta = 1.0 / (1.0 + tl.exp(-b_b))
                b_decay = tl.exp(b_g)

            b_h *= b_decay
            b_v -= tl.sum(b_h * b_k[:, None], 0)
            b_v *= b_beta
            b_h += b_k[:, None] * b_v[None, :]
            b_h = b_h.to(ssm_states_ptr.dtype.element_ty).to(tl.float32)

    tl.store(p_ssm, b_h.to(ssm_states_ptr.dtype.element_ty), mask=mask_h)


def l4_replay_accepted_path_ssm(
    *,
    ssm_states: torch.Tensor,
    A_log_all: torch.Tensor,
    dt_bias_all: torch.Tensor,
    k_tape: torch.Tensor,
    v_tape: torch.Tensor,
    a_tape: torch.Tensor,
    b_tape: torch.Tensor,
    parent_buf: torch.Tensor,
    selected_step: torch.Tensor,
    state_indices: torch.Tensor,
    path_buf: torch.Tensor,
    path_len_buf: torch.Tensor,
    precomputed_flag: torch.Tensor,
    bv: int = 16,
) -> None:
    num_layers, _, HV, V, K = ssm_states.shape
    H = k_tape.shape[2]
    max_steps = int(path_buf.shape[0])

    _build_l4_accepted_path_kernel[(1,)](
        parent_buf_ptr=parent_buf,
        selected_step_ptr=selected_step,
        path_out_ptr=path_buf,
        path_len_ptr=path_len_buf,
        MAX_STEPS=max_steps,
        num_warps=1,
        num_stages=1,
    )

    grid = (num_layers * HV, triton.cdiv(V, bv))
    _l4_replay_accepted_path_ssm_kernel[grid](
        ssm_states_ptr=ssm_states,
        A_log_all_ptr=A_log_all,
        dt_bias_all_ptr=dt_bias_all,
        k_tape_ptr=k_tape,
        v_tape_ptr=v_tape,
        a_tape_ptr=a_tape,
        b_tape_ptr=b_tape,
        state_indices_ptr=state_indices,
        path_ptr=path_buf,
        path_len_ptr=path_len_buf,
        precomputed_flag_ptr=precomputed_flag,
        ssm_stride_l=ssm_states.stride(0),
        ssm_stride_s=ssm_states.stride(1),
        ssm_stride_hv=ssm_states.stride(2),
        ssm_stride_v=ssm_states.stride(3),
        ssm_stride_k=ssm_states.stride(4),
        tape_k_stride_l=k_tape.stride(0),
        tape_k_stride_t=k_tape.stride(1),
        tape_k_stride_h=k_tape.stride(2),
        tape_v_stride_l=v_tape.stride(0),
        tape_v_stride_t=v_tape.stride(1),
        tape_v_stride_hv=v_tape.stride(2),
        tape_ab_stride_l=a_tape.stride(0),
        tape_ab_stride_t=a_tape.stride(1),
        HV=HV,
        H=H,
        K=K,
        V=V,
        BV=bv,
        MAX_STEPS=max_steps,
        SOFTPLUS_THRESHOLD=20.0,
        num_warps=1,
        num_stages=1,
    )
