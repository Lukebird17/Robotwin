"""Raw RGB eval rollout writers + small previews for IDE browsing."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

DEFAULT_EVAL_VIDEO_EXT = os.environ.get("ROBOTWIN_EVAL_VIDEO_EXT", "mp4").lstrip(".")
DEFAULT_EVAL_VIDEO_WIDTH = int(os.environ.get("ROBOTWIN_EVAL_VIDEO_WIDTH", "320"))
DEFAULT_EVAL_VIDEO_FPS = int(os.environ.get("ROBOTWIN_EVAL_VIDEO_FPS", "8"))
DEFAULT_EVAL_VIDEO_CRF = int(os.environ.get("ROBOTWIN_EVAL_VIDEO_CRF", "28"))


def _truthy_env(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


DEFAULT_EVAL_VIDEO_PREVIEW = _truthy_env("ROBOTWIN_EVAL_VIDEO_PREVIEW", "0")


def eval_episode_video_path(
    eval_dir: str | Path,
    *,
    seed: int,
    success: bool | None = None,
    ext: str | None = None,
) -> str:
    ext = (ext or DEFAULT_EVAL_VIDEO_EXT).lstrip(".")
    stem = f"seed{int(seed)}"
    if success is True:
        stem += "_succ"
    elif success is False:
        stem += "_fail"
    return str(Path(eval_dir) / f"{stem}.{ext}")


def preview_path_for(video_path: str | Path) -> Path:
    p = Path(video_path)
    return p.with_name(f"{p.stem}_preview.jpg")


def _scale_filter(fps: int, width: int) -> str:
    if width > 0:
        return f"fps={fps},scale={width}:-1:flags=lanczos"
    return f"fps={fps}"


def spawn_eval_video_writer(
    output_path: str,
    video_size: str,
    fps: int | None = None,
    width: int | None = None,
) -> subprocess.Popen:
    fps = DEFAULT_EVAL_VIDEO_FPS if fps is None else fps
    width = DEFAULT_EVAL_VIDEO_WIDTH if width is None else width
    ext = Path(output_path).suffix.lstrip(".").lower() or DEFAULT_EVAL_VIDEO_EXT
    vf_base = _scale_filter(fps, width)
    base = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        video_size,
        "-framerate",
        str(fps),
        "-i",
        "-",
    ]
    if ext == "gif":
        cmd = base + [
            "-vf",
            f"{vf_base},split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
            output_path,
        ]
    elif ext in ("mp4", "mov"):
        cmd = base + [
            "-vf",
            vf_base,
            "-c:v",
            "libx264",
            "-crf",
            str(DEFAULT_EVAL_VIDEO_CRF),
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            output_path,
        ]
    else:
        raise ValueError(f"unsupported eval video ext {ext!r}; use gif or mp4")
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def write_video_preview(video_path: str | Path) -> Path | None:
    """Extract first-frame JPG thumbnail (320px wide) for IDE preview."""
    src = Path(video_path)
    if not src.is_file() or src.stat().st_size == 0:
        return None
    dst = preview_path_for(src)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vf",
            "scale=320:-1:flags=lanczos",
            "-frames:v",
            "1",
            "-q:v",
            "4",
            str(dst),
        ],
        check=False,
        timeout=60,
    )
    return dst if dst.is_file() else None


def finalize_episode_video(temp_path: str | Path, *, seed: int, success: bool) -> Path:
    """Rename temp rollout file to seed_* name and write preview JPG."""
    temp = Path(temp_path)
    final = Path(eval_episode_video_path(temp.parent, seed=seed, success=success, ext=temp.suffix.lstrip(".")))
    if temp.resolve() != final.resolve():
        if final.exists():
            final.unlink()
        temp.rename(final)
    if DEFAULT_EVAL_VIDEO_PREVIEW:
        write_video_preview(final)
    return final
