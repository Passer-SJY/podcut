#!/usr/bin/env python3
"""
Assemble the final trimmed video from selections.json.

Usage:
    cut.py <video> <selections.json> [--output final.mp4] [--fade 0.15]

Approach:
    For long videos with many segments, feeding a giant filter_complex to
    ffmpeg becomes slow and fragile. We instead cut each kept segment into
    a temporary file (re-encoding so boundaries are clean), then concatenate
    with the concat demuxer.

    --fade 0 skips crossfades (hard cuts, fastest).
    --fade N adds an N-second audio+video crossfade between segments.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from timeline_utils import build_export_spans, is_kept, load_selections, merge_adjacent


def cut_segment(video: Path, start: float, end: float, out: Path, fade: float) -> None:
    """Cut one segment, re-encoding for clean boundaries and matching codecs for concat."""
    duration = end - start
    vf = []
    af = []
    if fade > 0 and duration > 2 * fade:
        # Fade in at the start, fade out at the end — simpler than editing the concat seams.
        vf.append(f"fade=t=in:st=0:d={fade}")
        vf.append(f"fade=t=out:st={duration - fade:.3f}:d={fade}")
        af.append(f"afade=t=in:st=0:d={fade}")
        af.append(f"afade=t=out:st={duration - fade:.3f}:d={fade}")

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-nostdin",
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
        "-i", str(video),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    if af:
        cmd += ["-af", ",".join(af)]
    cmd.append(str(out))
    subprocess.run(cmd, check=True)


def concat_segments(parts: list[Path], out: Path) -> None:
    """Concat demuxer — stream copy is safe because we re-encoded each part with identical params."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        list_path = Path(f.name)
        for p in parts:
            # ffmpeg concat demuxer: paths need single quotes escaped
            f.write(f"file '{p.as_posix()}'\n")
    try:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-nostdin",
            "-f", "concat", "-safe", "0",
            "-i", str(list_path),
            "-c", "copy",
            "-movflags", "+faststart",
            str(out),
        ]
        subprocess.run(cmd, check=True)
    finally:
        list_path.unlink(missing_ok=True)


def probe_duration(path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        raw = subprocess.check_output(cmd, text=True).strip()
        return max(0.0, float(raw or 0.0))
    except (subprocess.SubprocessError, ValueError, OSError):
        return 0.0


def fmt(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument("selections", type=Path)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--fade", type=float, default=0.15,
                    help="Crossfade duration in seconds. 0 = hard cuts.")
    ap.add_argument("--remove-breaths", dest="remove_breaths", action="store_true", default=True,
                    help="Trim pauses/filler words using word-level timestamps when available.")
    ap.add_argument("--keep-breaths", dest="remove_breaths", action="store_false",
                    help="Keep pauses/filler words and export only segment-level cuts.")
    ap.add_argument("--keep-temp", action="store_true",
                    help="Keep the per-segment temp files (useful for debugging).")
    ap.add_argument("--timeline-manifest", type=Path, default=None,
                    help="Write source-span to rendered-preview timeline mapping as JSON.")
    args = ap.parse_args(argv)

    video = args.video.resolve()
    selections = args.selections.resolve()
    if not video.exists():
        print(f"✗ video not found: {video}", file=sys.stderr)
        return 1
    if not selections.exists():
        print(f"✗ selections not found: {selections}", file=sys.stderr)
        return 1

    data = load_selections(selections)
    all_segs = data["segments"]
    kept = [s for s in all_segs if is_kept(s)]
    if not kept:
        print("✗ No segments marked as kept.", file=sys.stderr)
        return 1

    spans, stats = build_export_spans(video, data, remove_breaths=args.remove_breaths)
    if not spans:
        spans = merge_adjacent(kept)
    total_in = sum(float(s["end"]) - float(s["start"]) for s in all_segs)
    total_out = sum(e - s for s, e in spans)

    output_path = args.output or video.with_name(video.stem + ".final.mp4")
    if output_path.is_absolute() and str(output_path).startswith("/Volumes/"):
        output_path = Path("/private/tmp") / output_path.name
    print(f"▶ Video:          {video}")
    print(f"▶ Selections:     {selections}")
    print(f"▶ Segments in:    {len(all_segs)} ({fmt(total_in)})")
    print(f"▶ Kept spans:     {len(spans)} ({fmt(total_out)}, after merging adjacent)")
    if stats.get("breathless"):
        print(f"▶ Breathless:     yes · words={stats.get('selected_words', 0)} · filler dropped={stats.get('dropped_filler_words', 0)}")
    elif stats.get("remove_breaths"):
        print("▶ Breathless:     requested but unavailable · fallback to segment-level spans")
    else:
        print("▶ Breathless:     off · using segment-level spans")
    print(f"▶ Fade:           {args.fade}s")
    print(f"▶ Output:         {output_path}")
    print()

    t0 = time.time()
    workdir = Path(tempfile.mkdtemp(prefix="podcast_cut_"))
    part_files: list[Path] = []
    part_timeline: list[dict] = []
    try:
        for i, (s, e) in enumerate(spans):
            part = workdir / f"part_{i:04d}.mp4"
            bar = f"  [{i+1:>3}/{len(spans)}]"
            print(f"{bar} {fmt(s)} → {fmt(e)}  ({e-s:.1f}s)")
            cut_segment(video, s, e, part, args.fade)
            part_files.append(part)
            actual_duration = probe_duration(part) or max(0.0, e - s)
            part_timeline.append({
                "source_start": round(float(s), 3),
                "source_end": round(float(e), 3),
                "actual_duration": round(actual_duration, 3),
            })

        print()
        print("⏳ Concatenating…")
        concat_segments(part_files, output_path)
        if args.timeline_manifest:
            cursor = 0.0
            clips = []
            for part in part_timeline:
                duration = max(0.0, float(part["actual_duration"]))
                clips.append({
                    "source_start": part["source_start"],
                    "source_end": part["source_end"],
                    "actual_duration": round(duration, 3),
                    "preview_start": round(cursor, 3),
                    "preview_end": round(cursor + duration, 3),
                })
                cursor += duration
            manifest = {
                "clips": clips,
                "preview_total": round(cursor, 3),
                "source_total": round(total_in, 3),
                "kept_total": round(total_out, 3),
                "fade": float(args.fade),
            }
            args.timeline_manifest.parent.mkdir(parents=True, exist_ok=True)
            args.timeline_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    finally:
        if args.keep_temp:
            print(f"⚠ temp files kept at {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)

    elapsed = time.time() - t0
    print()
    print(f"✅ Done in {fmt(elapsed)}")
    print(f"   {fmt(total_in)} → {fmt(total_out)}  (removed {fmt(total_in - total_out)})")
    print(f"   → {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
