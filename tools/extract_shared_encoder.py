"""Extract the shared image encoder (img_backbone + img_neck + depth_branch)
from a PM_det checkpoint so downstream PM_* stages can inherit a clean,
shape-aligned starting point without touching task-specific decoder modules.

Why this is needed
------------------
PM_det's onedecoder_head is built with one-task (det-only) attention groups.
PM_map / PM_motion / PM_full have different attention group configs whose
shapes do NOT match PM_det. Loading the full PM_det checkpoint directly into
PM_map yields ~44 size-mismatch warnings from mmcv (silently skipped under
strict=False, but noisy and misleading).

The motion stage (PM_motion) has the SAME attention config as PM_det, so it
keeps loading the full PM_det checkpoint and does not need this helper.

Usage
-----
  python tools/extract_shared_encoder.py \
      --src work_dirs/exp/PM_det_12ep_1_3_seed0/latest.pth \
      --out work_dirs/exp/PM_shared_encoder.pth
"""
import argparse
import os

import torch


INCLUDE_PREFIXES = (
    "img_backbone.",
    "img_neck.",
    "depth_branch.",
)


def _state_dict(path):
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt, ckpt["state_dict"]
    return ckpt, ckpt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, help="PM_det checkpoint to extract from")
    parser.add_argument("--out", required=True, help="Path for the shared-encoder-only checkpoint")
    args = parser.parse_args()

    if not os.path.isfile(args.src):
        raise FileNotFoundError(f"Checkpoint not found: {args.src}")

    ckpt, sd = _state_dict(args.src)
    kept = {k: v for k, v in sd.items() if any(k.startswith(p) for p in INCLUDE_PREFIXES)}

    if not kept:
        raise RuntimeError(
            f"No keys matched {INCLUDE_PREFIXES} in {args.src} — wrong source?")

    meta = dict(ckpt.get("meta", {})) if isinstance(ckpt, dict) else {}
    meta["shared_encoder_source"] = os.path.abspath(args.src)
    meta["shared_encoder_prefixes"] = list(INCLUDE_PREFIXES)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save({"state_dict": kept, "meta": meta}, args.out)

    counts = {p: sum(1 for k in kept if k.startswith(p)) for p in INCLUDE_PREFIXES}
    print(f"Extracted {len(kept)} keys from {args.src}")
    for p, n in counts.items():
        print(f"  {p:<20s} {n} keys")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
