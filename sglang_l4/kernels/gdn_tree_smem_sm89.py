from __future__ import annotations

import torch
from sglang.jit_kernel.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _sm89_gdn_tree_mod(block_v: int = 32):
    args = make_cpp_args(block_v)
    return load_jit(
        f"gdn_tree_smem_sm89_prod_bv{block_v}",
        *args,
        cuda_files=["attention/gdn_tree_smem_sm89.cuh"],
        cuda_wrappers=[("run", f"gdn_tree_smem_sm89_run<{args}>")],
    )


def gdn_tree_smem_sm89(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    parents: torch.Tensor,
    scale: float,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    if output is None:
        output = torch.empty((32, 48, 128), dtype=torch.bfloat16, device=q.device)
    _sm89_gdn_tree_mod(32).run(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_state_source,
        initial_state_indices,
        parents,
        output,
        float(scale),
    )
    return output
