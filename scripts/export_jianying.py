#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import os
from pathlib import Path

from timeline_utils import build_export_spans, load_selections


SKILL_DIR = Path(__file__).resolve().parent.parent
VENV_BIN = SKILL_DIR / ".venv" / "bin"
LOCAL_CUTCLI = Path("/Users/sun/.local/bin/cutcli")


def resolve_tool(name: str, *, required: bool = True) -> str:
    candidates = [VENV_BIN / name]
    if name == "cutcli":
        candidates.append(LOCAL_CUTCLI)
    for candidate in candidates:
        if candidate.exists() and os.access(candidate, os.X_OK):
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    if required:
        raise FileNotFoundError(f"{name} not found")
    return name


def tool_env() -> dict[str, str]:
    env = os.environ.copy()
    current_path = env.get("PATH", "")
    for bin_dir in (str(VENV_BIN), "/Users/sun/.local/bin"):
        if bin_dir not in current_path.split(":"):
            current_path = f"{bin_dir}:{current_path}" if current_path else bin_dir
    env["PATH"] = current_path
    return env


def safe_stem(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "podcut-jianying-draft"


def fmt_hms(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


def probe_video(path: Path) -> dict:
    result = subprocess.run(
        [resolve_tool("ffprobe"), "-v", "error", "-show_entries", "format=duration:stream=index,codec_type,width,height", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, env=tool_env(),
    )
    info = json.loads(result.stdout or "{}")
    streams = info.get("streams") or []
    fmt = info.get("format") or {}
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    return {
        "duration_sec": float(fmt.get("duration") or 0.0),
        "duration_us": int(round(float(fmt.get("duration") or 0.0) * 1_000_000)),
        "width": int(v.get("width") or 1920) if v else 1920,
        "height": int(v.get("height") or 1080) if v else 1080,
    }


def run_json_command(cmd: list[str]) -> dict:
    if cmd and cmd[0] == "cutcli":
        cmd = [resolve_tool("cutcli")] + cmd[1:]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True, env=tool_env())
    try:
        return json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Expected JSON from command: {' '.join(cmd)}") from exc


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("selections", type=Path)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--draft-name", type=str, default="")
    ap.add_argument("--remove-breaths", dest="remove_breaths", action="store_true", default=True)
    ap.add_argument("--keep-breaths", dest="remove_breaths", action="store_false")
    args = ap.parse_args(argv)

    video = args.video.resolve()
    selections_path = args.selections.resolve()
    selections = load_selections(selections_path)

    draft_name = (args.draft_name or f"{video.stem} - PodCut剪映草稿").strip()
    output_path = (args.output or video.with_name(f"{safe_stem(draft_name)}.jianying-draft.zip")).resolve()
    if output_path.suffix.lower() != ".zip":
        output_path = output_path.with_suffix(".zip")

    source_info = probe_video(video)
    spans, stats = build_export_spans(video, selections, remove_breaths=args.remove_breaths)
    if not spans:
        spans = [(float(seg["start"]), float(seg["end"])) for seg in selections["segments"] if "cut" not in (seg.get("tags") or [])]

    print(f"▶ Video:          {video}")
    print(f"▶ Selections:     {selections_path}")
    print(f"▶ Output:         {output_path}")
    print(f"▶ Kept spans:     {len(spans)} ({fmt_hms(sum(end - start for start, end in spans))})")
    if stats.get("breathless"):
        print(f"▶ Breathless:     yes · words={stats.get('selected_words', 0)} · filler dropped={stats.get('dropped_filler_words', 0)}")
    elif stats.get("remove_breaths"):
        print("▶ Breathless:     requested but unavailable")
    else:
        print("▶ Breathless:     off")
    print()

    temp_video = Path("/private/tmp") / f"{video.stem}.podcut.nobreaths.mp4"
    if temp_video.exists():
        temp_video.unlink()

    # Reuse the video export pipeline to generate a self-contained no-breaths clip.
    cut_cmd = [sys.executable, str(Path(__file__).with_name("cut.py")), str(video), str(selections_path), "--output", str(temp_video), "--fade", "0"]
    if not args.remove_breaths:
        cut_cmd.append("--keep-breaths")
    print("⏳ Cutting no-breaths clip…")
    subprocess.run(cut_cmd, check=True, env=tool_env())
    print("⏳ Probing rendered clip…")
    clip_info = probe_video(temp_video)

    # Build the official standard draft with cutcli.
    create_cmd = [
        "cutcli",
        "draft",
        "create",
        "--width",
        str(source_info["width"]),
        "--height",
        str(source_info["height"]),
        "--name",
        draft_name,
    ]
    print("⏳ Creating standard draft…")
    draft_meta = run_json_command(create_cmd)
    draft_id = str(draft_meta.get("draftId") or draft_name)
    draft_root = Path(draft_meta.get("filePath") or (Path.home() / "Movies" / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft" / draft_id))
    print(f"   → draft id: {draft_id}")

    video_json = json.dumps([{
        "videoUrl": str(temp_video),
        "width": clip_info["width"],
        "height": clip_info["height"],
        "duration": clip_info["duration_us"],
        "start": 0,
        "end": clip_info["duration_us"],
    }], ensure_ascii=False)
    print("⏳ Adding video to standard draft…")
    subprocess.run([resolve_tool("cutcli"), "videos", "add", draft_id, "--video-infos", video_json], check=True, env=tool_env())

    print("⏳ Verifying standard draft…")
    draft_info = run_json_command(["cutcli", "draft", "info", draft_id])
    print(f"   → timeline duration: {fmt_hms(float(draft_info.get('duration') or 0) / 1_000_000)}")

    print("⏳ Zipping standard draft…")
    subprocess.run([resolve_tool("cutcli"), "draft", "zip", draft_id, "--output", str(output_path)], check=True, env=tool_env())

    print()
    print("✅ Done")
    print(f"   Draft folder: {draft_root}")
    print(f"   Archive:      {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
