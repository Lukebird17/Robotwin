#!/usr/bin/env python3
"""Optional: convert eval_result episode*.gif to episode*.mp4.

Sim eval now writes GIF by default (see script/eval_video_io.py).
Use this only when you need mp4 previews or sharing.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np


def convert(gif: Path, overwrite: bool = False) -> bool:
    mp4 = gif.with_suffix(".mp4")
    if mp4.exists() and not overwrite:
        print(f"skip {mp4} (exists)")
        return False
    if not gif.exists():
        print(f"missing {gif}", file=sys.stderr)
        return False
    import shutil

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(gif),
            "-movflags",
            "+faststart",
            "-pix_fmt",
            "yuv420p",
            str(mp4),
        ]
        subprocess.run(cmd, check=True)
    else:
        _convert_with_cv2(gif, mp4)
    print(f"ok {gif.name} -> {mp4.name} ({mp4.stat().st_size / 1024 / 1024:.2f} MB)")
    return True


def _convert_with_cv2(gif: Path, mp4: Path) -> None:
    import cv2
    from PIL import Image

    im = Image.open(gif)
    w, h = im.size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(mp4), fourcc, 10.0, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed for {mp4}")
    try:
        idx = 0
        while True:
            im.seek(idx)
            frame = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
            writer.write(frame)
            idx += 1
    except EOFError:
        pass
    finally:
        writer.release()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("path", nargs="?", default="eval_result", help="eval_result dir or single .gif")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    root = Path(args.path)
    gifs = [root] if root.suffix.lower() == ".gif" else sorted(root.rglob("episode*.gif"))
    if not gifs:
        print(f"no gifs under {root}")
        return
    n = sum(convert(g, overwrite=args.overwrite) for g in gifs)
    print(f"converted {n}/{len(gifs)}")


if __name__ == "__main__":
    main()
