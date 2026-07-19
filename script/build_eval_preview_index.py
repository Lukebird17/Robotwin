#!/usr/bin/env python3
"""Build eval_result/{policy}/{ckpt}/index.html + PREVIEW.md from *_preview.jpg."""

from __future__ import annotations

import argparse
from pathlib import Path


def _video_for_preview(preview: Path) -> Path | None:
    stem = preview.name.replace("_preview.jpg", "")
    for ext in (".mp4", ".gif"):
        cand = preview.parent / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True)
    p.add_argument("--ckpt-label", required=True)
    p.add_argument("--repo", default=".")
    args = p.parse_args()

    root = Path(args.repo) / "eval_result" / args.policy / args.ckpt_label
    if not root.is_dir():
        raise SystemExit(f"eval run dir not found: {root}")

    html_sections: list[str] = []
    md_lines = [
        f"# Eval previews — `{args.policy}/{args.ckpt_label}`",
        "",
        "Cursor 里 GIF/MP4 往往打不开；请 **打开本文件的 Markdown 预览**（`Ctrl+Shift+V`）看缩略图。",
        "完整动画见同目录 `index.html`（浏览器）或各 task 下的 `.mp4` / `.gif`。",
        "",
    ]

    for task_dir in sorted([d for d in root.iterdir() if d.is_dir() and d.name != "_meta"]):
        imgs = sorted(task_dir.glob("*_preview.jpg"))
        if not imgs:
            continue
        rows = []
        md_lines.extend([f"## {task_dir.name}", ""])
        for img in imgs:
            rel = img.relative_to(root).as_posix()
            video = _video_for_preview(img)
            video_rel = video.relative_to(root).as_posix() if video else rel.replace("_preview.jpg", ".mp4")
            cap = img.stem.replace("_preview", "")
            rows.append(
                f'<div class="card"><a href="{video_rel}"><img src="{rel}" loading="lazy"/></a>'
                f'<div class="cap">{cap}</div></div>'
            )
            md_lines.append(f"### {cap}")
            md_lines.append("")
            md_lines.append(f"![{cap}]({rel})")
            md_lines.append("")
        html_sections.append(f"<h2>{task_dir.name}</h2><div class='grid'>{''.join(rows)}</div>")

    title = f"{args.policy}/{args.ckpt_label}"
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{font-family:sans-serif;background:#111;color:#eee;padding:16px}}
h1,h2{{margin:12px 0}}
.grid{{display:flex;flex-wrap:wrap;gap:12px}}
.card{{background:#222;border-radius:8px;padding:8px;width:340px}}
.card img{{width:100%;border-radius:4px;background:#000}}
.cap{{font-size:12px;margin-top:6px;word-break:break-all;color:#ccc}}
a{{color:inherit;text-decoration:none}}
</style></head><body>
<h1>Eval: {title}</h1>
<p>Click thumbnail to open rollout video (MP4/GIF). Previews are low-res JPG for quick browsing.</p>
{''.join(html_sections) if html_sections else '<p>No previews found.</p>'}
</body></html>
"""
    html_out = root / "index.html"
    html_out.write_text(html, encoding="utf-8")
    print(f"[preview-index] {html_out}")

    if len(md_lines) > 6:
        md_out = root / "PREVIEW.md"
        md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"[preview-index] {md_out}")
    else:
        print("[preview-index] no preview JPGs yet — skip PREVIEW.md")


if __name__ == "__main__":
    main()
