#!/usr/bin/env python3
"""Create a zero-copy text-only symlink view of a Qwen3.8-27B-VL AWQ checkpoint.

Strips vision tower (`model.visual.*` / `visual.*`) and unused `mtp.*` entries
from `model.safetensors.index.json`, sets `language_model_only: true`, and removes
`vision_config` from `config.json`. Saves ~0.858 GiB VRAM on 24GB L4 without
copying any safetensors shards.

Usage:
    python sglang_l4/prepare_textonly.py \
        --src /path/to/Qwen3.8-27B-heretic-W4A16-G32-AutoRound-AWQ \
        --dst /path/to/Qwen3.8-27B-heretic-textonly
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def prepare_textonly(src: Path, dst: Path) -> None:
    if not src.is_dir():
        raise FileNotFoundError(f"Source model directory not found: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    idx_path = src / "model.safetensors.index.json"
    needed_shards = None
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map", {})
        filtered_map = {
            k: v
            for k, v in weight_map.items()
            if not (
                k.startswith("model.visual.")
                or k.startswith("visual.")
                or k.startswith("mtp.")
            )
        }
        needed_shards = set(filtered_map.values())
        removed = len(weight_map) - len(filtered_map)
        (dst / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": idx.get("metadata", {}), "weight_map": filtered_map},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"Filtered index: kept {len(filtered_map)} tensors across "
            f"{len(needed_shards)} shards (stripped {removed} visual/mtp entries)."
        )

    for item in sorted(src.iterdir()):
        if item.name.startswith("."):
            continue
        if item.name in ("model.safetensors.index.json", "config.json"):
            continue
        if needed_shards is not None and item.suffix == ".safetensors":
            if item.name not in needed_shards:
                continue
        os.symlink(item.resolve(), dst / item.name)

    cfg_path = src / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["language_model_only"] = True
        cfg.pop("vision_config", None)
        (dst / "config.json").write_text(
            json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
        )

    print(f"Prepared text-only symlink view at: {dst}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Downloaded base AWQ model directory")
    ap.add_argument("--dst", required=True, help="Output text-only symlink directory")
    args = ap.parse_args()
    prepare_textonly(Path(args.src), Path(args.dst))


if __name__ == "__main__":
    main()
