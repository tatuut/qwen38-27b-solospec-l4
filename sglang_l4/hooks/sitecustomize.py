"""Track 1 sitecustomize overlay: chains SoloSpec runtime_overrides + L4 compression hooks.

Prepend this directory to PYTHONPATH ahead of SoloSpec/serving/sglang_qwen38/runtime_overrides.
When none of SGLANG_L4_FP8_LMHEAD_INPLACE / SGLANG_L4_EMBED_QUANT / SGLANG_L4_LITETREE_BF16
are enabled, this file is a zero-overhead pass-through to SoloSpec's original sitecustomize.py.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys


def _chain_solospec_sitecustomize() -> None:
    this_dir = pathlib.Path(__file__).resolve().parent
    for entry in list(sys.path):
        if not entry:
            continue
        cand = pathlib.Path(entry).resolve() / "sitecustomize.py"
        if cand.parent == this_dir or not cand.is_file():
            continue
        if "runtime_overrides" in str(cand):
            spec = importlib.util.spec_from_file_location("_solospec_orig_sitecustomize", str(cand))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            break


_chain_solospec_sitecustomize()

_LMHEAD_ON = os.environ.get("SGLANG_L4_FP8_LMHEAD_INPLACE", "0") == "1"
_EMBED_ON = os.environ.get("SGLANG_L4_EMBED_QUANT", "none").strip().lower() not in ("", "none", "0", "off", "bf16")
_LITETREE_ON = os.environ.get("SGLANG_L4_LITETREE_BF16", "0") == "1"

if _LMHEAD_ON or _EMBED_ON or _LITETREE_ON:
    _TARGETS = {
        "sglang.srt.layers.logits_processor": "patch_logits_processor_module",
        "sglang.srt.model_executor.model_runner": "patch_model_runner_module",
        "sglang.srt.dllm.algorithm.linear_spec": "patch_linear_spec_module",
        "solospec.litetree_head": "patch_litetree_head_module",
        "solospec.litetree_kernels": "patch_litetree_kernels_module",
    }

    class _L4Track1ImportHook:
        def find_spec(self, name, path=None, target=None):
            fn_name = _TARGETS.get(name)
            if fn_name is None:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                import l4_compress_hook
                getattr(l4_compress_hook, fn_name)(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _L4Track1ImportHook())
    sys.stderr.write(
        f"[L4-Track1] sitecustomize hooks active: lm_head_fp8={_LMHEAD_ON} "
        f"embed_quant={os.environ.get('SGLANG_L4_EMBED_QUANT', 'none')} litetree_bf16={_LITETREE_ON}\n"
    )
