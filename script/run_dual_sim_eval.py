#!/usr/bin/env python3
"""Launch closed-loop dual eval: RoboTwin sapien/curobo + HL torch/diffsynth in one process."""
from __future__ import annotations

import os
import runpy
import sys


def _site(repo: str) -> str:
    return os.path.join(repo, ".venv", "lib", "python3.10", "site-packages")


def _vulkan_preflight() -> None:
    if os.environ.get("ROBOTWIN_SKIP_VULKAN_PREFLIGHT", "0") in ("1", "true", "True"):
        return
    from sapien.render import set_global_config

    set_global_config(max_num_materials=100, max_num_textures=100)
    try:
        import sapien

        scene = sapien.Scene()
        del scene
        print("[run_dual_sim_eval] Vulkan preflight ok")
    except Exception as e:
        raise SystemExit(
            "[run_dual_sim_eval] Vulkan 不可用 (failed to find a rendering device).\n"
            "常见原因: gs-srun 复用了旧容器 (日志里会有 pyxis: attaching)。\n"
            "请从 login 节点运行: bash script/dual_sim_smoke_gs.sh\n"
            "不要在已有 gs-srun attach 会话里嵌套提交。\n"
            f"原始错误: {e}"
        ) from e




def _pin_robotwin_sim_packages(rt_site: str, hl_site: str) -> None:
    """Pin HL numpy before sapien import; then load sapien/curobo from RoboTwin venv."""
    if hl_site not in sys.path:
        sys.path.insert(0, hl_site)
    import numpy as _hl_numpy  # noqa: F401
    _hl_numpy_file = getattr(_hl_numpy, "__file__", "")

    sys.path.insert(0, rt_site)
    import sapien  # noqa: F401
    import sapien.core  # noqa: F401
    import sapien.render  # noqa: F401
    try:
        import curobo  # noqa: F401
    except ImportError:
        pass
    while rt_site in sys.path:
        sys.path.remove(rt_site)

    import numpy as _np_check

    if _hl_numpy_file and _hl_numpy_file not in getattr(_np_check, "__file__", ""):
        raise SystemExit(
            "[run_dual_sim_eval] numpy version mismatch after sapien import: "
            f"expected HL numpy under {hl_site}, got {_np_check.__file__}"
        )


def main() -> None:
    repo = os.environ.get("ROBOTWIN_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    lhl = os.environ.get("LHL_REPO", os.path.join(os.path.dirname(repo), "LHL-ActionImages-Dex"))
    hl_site = os.environ.get("HL_INFER_SITE", _site(os.path.join(os.path.dirname(lhl), "HL-TesserAct")))
    rt_site = _site(repo)

    if not os.path.isdir(rt_site):
        raise SystemExit(f"[run_dual_sim_eval] RoboTwin site-packages missing: {rt_site}")
    if not os.path.isdir(hl_site):
        raise SystemExit(f"[run_dual_sim_eval] HL infer site-packages missing: {hl_site}")

    _pin_robotwin_sim_packages(rt_site, hl_site)
    _vulkan_preflight()

    # HL inference stack (torch 2.11+, diffsynth, xfuser).
    for p in (hl_site, lhl, repo):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch  # noqa: F401  # must be HL torch before env / policy imports

    os.chdir(repo)
    sys.path.insert(0, os.path.join(repo, "script"))
    runpy.run_path(os.path.join(repo, "script", "eval_policy.py"), run_name="__main__")


if __name__ == "__main__":
    main()
