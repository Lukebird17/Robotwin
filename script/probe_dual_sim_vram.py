#!/usr/bin/env python3
"""Probe GPU VRAM for dual sim eval stack (SAPIEN + curobo + Wan 5B)."""
from __future__ import annotations

import gc
import os
import sys


def _mb(n: int) -> float:
    return n / (1024**2)


def _report(tag: str) -> None:
    import torch

    if not torch.cuda.is_available():
        print(f"[vram] {tag}: no cuda")
        return
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    peak = torch.cuda.max_memory_allocated()
    print(
        f"[vram] {tag}: alloc={_mb(alloc):.0f}MB reserved={_mb(reserved):.0f}MB peak={_mb(peak):.0f}MB"
    )


def main() -> None:
    repo = os.environ.get("ROBOTWIN_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    lhl = os.environ.get("LHL_REPO", os.path.join(os.path.dirname(repo), "LHL-ActionImages-Dex"))
    hl_site = os.environ.get(
        "HL_INFER_SITE",
        os.path.join(os.path.dirname(lhl), "HL-TesserAct", ".venv", "lib", "python3.10", "site-packages"),
    )
    rt_site = os.path.join(repo, ".venv", "lib", "python3.10", "site-packages")

    import subprocess

    print("[vram] nvidia-smi (before):")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv"], check=False)

    sys.path.insert(0, rt_site)
    import sapien  # noqa: F401
    import curobo  # noqa: F401
    while rt_site in sys.path:
        sys.path.remove(rt_site)
    for p in (hl_site, lhl, repo):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch

    torch.cuda.reset_peak_memory_stats()
    _report("after imports")

    policy_dir = os.path.join(repo, "policy", "TesserAct_Dual")
    if policy_dir not in sys.path:
        sys.path.insert(0, policy_dir)
    from dual_model import DualSimPolicy

    usr_args = {
        "ckpt_path": os.environ.get(
            "DUAL_CKPT",
            "/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex/outputs/robotwin2-dual-base/h128_w128_f48_v2_bi_base/checkpoint-30000/step30000.ckpt",
        ),
        "height": 128,
        "width": 128,
        "num_frames": 48,
        "num_inference_steps": 30,
        "exec_horizon": 24,
        "packed_views": ["front_camera", "head_camera"],
    }
    os.environ.setdefault("MVVA_INFER_OFFLOAD", "0")

    model = DualSimPolicy(usr_args)
    _report("policy shell (lazy, no Wan yet)")

    pipe = model._ensure_pipe()
    _report("Wan loaded (MVVA_INFER_OFFLOAD=%s)" % os.environ.get("MVVA_INFER_OFFLOAD", "0"))

    # Minimal dummy infer to capture denoise peak.
    import numpy as np
    from PIL import Image

    dummy_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    obs = {
        "endpose": {
            "left_endpose": np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32),
            "right_endpose": np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32),
            "left_gripper": 1.0,
            "right_gripper": 1.0,
        },
        "observation": {
            "front_camera": {
                "rgb": dummy_rgb,
                "cam2world_gl": np.eye(4, dtype=np.float32),
                "intrinsic_cv": np.eye(3, dtype=np.float32),
            },
            "head_camera": {
                "rgb": dummy_rgb,
                "cam2world_gl": np.eye(4, dtype=np.float32),
                "intrinsic_cv": np.eye(3, dtype=np.float32),
            },
        },
    }
    for _ in range(48):
        model.update_obs(obs)
    model.set_instruction("pick up the playing cards and move away")
    model.get_action()
    _report("after 1x infer chunk (30 denoise steps)")

    # param footprint
    total_params = sum(p.numel() for p in pipe.dit.parameters())
    t5_params = sum(p.numel() for p in pipe.text_encoder.parameters()) if pipe.text_encoder else 0
    vae_params = sum(p.numel() for p in pipe.vae.parameters())
    print(f"[vram] params: dit={total_params/1e9:.2f}B t5={t5_params/1e9:.2f}B vae={vae_params/1e6:.1f}M")

    gc.collect()
    torch.cuda.empty_cache()
    print("[vram] nvidia-smi (after):")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.free", "--format=csv"], check=False)


if __name__ == "__main__":
    main()
