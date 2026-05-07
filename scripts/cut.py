#!/usr/bin/env python3
"""
Assemble the final trimmed video from selections.json.

Usage:
    cut.py <video> <selections.json> [--output final.mp4] [--fade 0.15]

Approach:
    For no-fade preview exports we render all kept spans in a single ffmpeg
    filter graph so audio/video stay sample-accurate across cut points.
    When crossfades are enabled we keep the older temp-part workflow.

    --fade 0 skips crossfades (hard cuts, fastest).
    --fade N adds an N-second audio+video crossfade between segments.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from timeline_utils import build_export_spans, is_kept, load_selections, merge_adjacent

CUT_PROGRESS_PREFIX = "__PODCUT_CUT_PROGRESS__"
PROGRESS_ENABLED = os.environ.get("PODCUT_PROGRESS") == "1"


def _tool(name: str) -> str:
    local = Path(__file__).resolve().parent.parent / ".venv" / "bin" / name
    if local.exists():
        return str(local)
    return name


def log_line(text: str = "") -> None:
    print(text, flush=True)


def emit_progress(stage: str, label: str, *, overall_pct: float | None = None,
                  stage_pct: float | None = None, detail: str = "") -> None:
    if not PROGRESS_ENABLED:
        return
    payload: dict[str, object] = {
        "stage": stage,
        "label": label,
    }
    if overall_pct is not None:
        payload["overall_pct"] = round(float(overall_pct), 2)
    if stage_pct is not None:
        payload["stage_pct"] = round(float(stage_pct), 2)
    if detail:
        payload["detail"] = detail
    print(f"{CUT_PROGRESS_PREFIX}{json.dumps(payload, ensure_ascii=False)}", flush=True)


def _progress_seconds(snapshot: dict[str, str]) -> float:
    raw_time = snapshot.get("out_time")
    if raw_time:
        try:
            hh, mm, sec = raw_time.split(":")
            return (int(hh) * 3600) + (int(mm) * 60) + float(sec)
        except (ValueError, TypeError):
            pass
    raw_us = snapshot.get("out_time_us")
    if raw_us:
        try:
            return max(0.0, float(raw_us) / 1_000_000.0)
        except ValueError:
            pass
    raw_ms = snapshot.get("out_time_ms")
    if raw_ms:
        try:
            numeric = float(raw_ms)
            if numeric > 1_000_000:
                return max(0.0, numeric / 1_000_000.0)
            return max(0.0, numeric / 1000.0)
        except ValueError:
            pass
    return 0.0


def _run_ffmpeg_with_progress(cmd: list[str], *, duration: float,
                              stage: str, label: str,
                              overall_start: float, overall_span: float,
                              detail_fn=None) -> None:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    snapshot: dict[str, str] = {}
    last_emitted = -1.0
    for raw in proc.stdout:
        line = raw.strip()
        if not line:
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        snapshot[key] = value
        if key != "progress":
            continue
        seconds = min(max(0.0, _progress_seconds(snapshot)), max(duration, 0.0))
        frac = 1.0 if duration <= 0 else min(1.0, seconds / max(duration, 0.001))
        if value == "end":
            frac = 1.0
            seconds = duration
        if frac < 1.0 and last_emitted >= 0 and (frac - last_emitted) < 0.01:
            continue
        last_emitted = frac
        detail = detail_fn(seconds, duration, frac) if callable(detail_fn) else ""
        emit_progress(
            stage,
            label,
            overall_pct=overall_start + overall_span * frac,
            stage_pct=frac * 100.0,
            detail=detail,
        )
    proc.wait()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def cut_segment(video: Path, start: float, end: float, out: Path, fade: float,
                *, index: int, total: int) -> None:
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
        _tool("ffmpeg"), "-y", "-loglevel", "error", "-nostdin",
        "-stats_period", "0.5", "-progress", "pipe:1",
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
    emit_progress(
        "render",
        "生成成片片段",
        overall_pct=22.0 + 63.0 * ((index - 1) / max(total, 1)),
        stage_pct=100.0 * ((index - 1) / max(total, 1)),
        detail=f"开始处理第 {index}/{total} 段 · {fmt(start)} → {fmt(end)}",
    )
    _run_ffmpeg_with_progress(
        cmd,
        duration=max(duration, 0.001),
        stage="render",
        label="生成成片片段",
        overall_start=22.0 + 63.0 * ((index - 1) / max(total, 1)),
        overall_span=63.0 / max(total, 1),
        detail_fn=lambda seconds, total_seconds, frac: (
            f"第 {index}/{total} 段 · 已处理 {fmt(seconds)} / {fmt(total_seconds)}"
        ),
    )


def concat_segments(parts: list[Path], out: Path) -> None:
    """Concat demuxer — stream copy is safe because we re-encoded each part with identical params."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        list_path = Path(f.name)
        for p in parts:
            # ffmpeg concat demuxer: paths need single quotes escaped
            f.write(f"file '{p.as_posix()}'\n")
    try:
        emit_progress("concat", "拼接成片", overall_pct=90.0, stage_pct=10.0, detail="正在合并所有保留片段")
        cmd = [
            _tool("ffmpeg"), "-y", "-loglevel", "error", "-nostdin",
            "-f", "concat", "-safe", "0",
            "-i", str(list_path),
            "-c", "copy",
            "-movflags", "+faststart",
            str(out),
        ]
        subprocess.run(cmd, check=True)
        emit_progress("concat", "拼接成片", overall_pct=96.0, stage_pct=100.0, detail="片段拼接完成，准备写入时间线")
    finally:
        list_path.unlink(missing_ok=True)


def write_timeline_manifest(path: Path, spans: list[tuple[float, float]], *, total_in: float, total_out: float, fade: float) -> None:
    cursor = 0.0
    clips = []
    for start, end in spans:
        duration = max(0.0, float(end) - float(start))
        clips.append({
            "source_start": round(float(start), 3),
            "source_end": round(float(end), 3),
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
        "fade": float(fade),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


def render_with_filter_concat(video: Path, spans: list[tuple[float, float]], out: Path) -> None:
    if not spans:
        raise ValueError("No spans to render")

    graph_lines: list[str] = []
    for idx, (start, end) in enumerate(spans):
        graph_lines.append(
            f"[0:v]trim=start={start:.6f}:end={end:.6f},setpts=PTS-STARTPTS[v{idx}]"
        )
        graph_lines.append(
            f"[0:a]atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS[a{idx}]"
        )

    if len(spans) == 1:
        graph_lines.append("[v0]null[vout]")
        graph_lines.append("[a0]anull[aout]")
    else:
        concat_inputs = "".join(f"[v{idx}][a{idx}]" for idx in range(len(spans)))
        graph_lines.append(f"{concat_inputs}concat=n={len(spans)}:v=1:a=1[vout][aout]")

    with tempfile.NamedTemporaryFile("w", suffix=".ffgraph", delete=False) as fh:
        graph_path = Path(fh.name)
        fh.write(";\n".join(graph_lines))
        fh.write("\n")

    try:
        total_duration = sum(max(0.0, end - start) for start, end in spans)
        emit_progress("render", "统一渲染成片", overall_pct=26.0, stage_pct=0.0,
                      detail=f"开始统一渲染 · 共 {len(spans)} 段，目标时长 {fmt(total_duration)}")
        cmd = [
            _tool("ffmpeg"), "-y", "-loglevel", "error", "-nostdin",
            "-stats_period", "0.5", "-progress", "pipe:1",
            "-i", str(video),
            "-filter_complex_script", str(graph_path),
            "-map", "[vout]",
            "-map", "[aout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out),
        ]
        _run_ffmpeg_with_progress(
            cmd,
            duration=max(total_duration, 0.001),
            stage="render",
            label="统一渲染成片",
            overall_start=26.0,
            overall_span=69.0,
            detail_fn=lambda seconds, total_seconds, frac: (
                f"已渲染 {fmt(seconds)} / {fmt(total_seconds)}"
            ),
        )
    finally:
        graph_path.unlink(missing_ok=True)


def probe_duration(path: Path) -> float:
    cmd = [
        _tool("ffprobe"), "-v", "error",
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
        print(f"✗ video not found: {video}", file=sys.stderr, flush=True)
        return 1
    if not selections.exists():
        print(f"✗ selections not found: {selections}", file=sys.stderr, flush=True)
        return 1

    data = load_selections(selections)
    emit_progress("prepare", "读取编辑结果", overall_pct=4.0, stage_pct=100.0, detail=f"已读取 {selections.name}")
    all_segs = data["segments"]
    kept = [s for s in all_segs if is_kept(s)]
    if not kept:
        print("✗ No segments marked as kept.", file=sys.stderr, flush=True)
        return 1

    emit_progress("analyze", "分析剪辑区间", overall_pct=8.0, stage_pct=5.0, detail="计算保留文字、停顿和导出区间")
    spans, stats = build_export_spans(video, data, remove_breaths=args.remove_breaths)
    if not spans:
        spans = merge_adjacent(kept)
    emit_progress("analyze", "分析剪辑区间", overall_pct=16.0, stage_pct=100.0,
                  detail=f"已得到 {len(spans)} 个保留片段")
    total_in = sum(float(s["end"]) - float(s["start"]) for s in all_segs)
    total_out = sum(e - s for s, e in spans)

    output_path = args.output or video.with_name(video.stem + ".final.mp4")
    if output_path.is_absolute() and str(output_path).startswith("/Volumes/"):
        output_path = Path("/private/tmp") / output_path.name
    emit_progress("prepare", "准备导出任务", overall_pct=20.0, stage_pct=100.0,
                  detail=f"目标成片 {fmt(total_out)}，共 {len(spans)} 段")
    log_line(f"▶ Video:          {video}")
    log_line(f"▶ Selections:     {selections}")
    log_line(f"▶ Segments in:    {len(all_segs)} ({fmt(total_in)})")
    log_line(f"▶ Kept spans:     {len(spans)} ({fmt(total_out)}, after merging adjacent)")
    if stats.get("breathless"):
        log_line(f"▶ Breathless:     yes · words={stats.get('selected_words', 0)} · filler dropped={stats.get('dropped_filler_words', 0)}")
    elif stats.get("remove_breaths"):
        log_line("▶ Breathless:     requested but unavailable · fallback to segment-level spans")
    else:
        log_line("▶ Breathless:     off · using segment-level spans")
    log_line(f"▶ Fade:           {args.fade}s")
    log_line(f"▶ Output:         {output_path}")
    log_line()

    t0 = time.time()
    if args.fade <= 0:
        for i, (s, e) in enumerate(spans):
            bar = f"  [{i+1:>3}/{len(spans)}]"
            log_line(f"{bar} {fmt(s)} → {fmt(e)}  ({e-s:.1f}s)")
        log_line()
        log_line("⏳ Rendering unified stream…")
        render_with_filter_concat(video, spans, output_path)
        if args.timeline_manifest:
            write_timeline_manifest(args.timeline_manifest, spans, total_in=total_in, total_out=total_out, fade=args.fade)
    else:
        workdir = Path(tempfile.mkdtemp(prefix="podcast_cut_"))
        part_files: list[Path] = []
        part_timeline: list[dict] = []
        try:
            for i, (s, e) in enumerate(spans):
                part = workdir / f"part_{i:04d}.mp4"
                bar = f"  [{i+1:>3}/{len(spans)}]"
                log_line(f"{bar} {fmt(s)} → {fmt(e)}  ({e-s:.1f}s)")
                cut_segment(video, s, e, part, args.fade, index=i + 1, total=len(spans))
                part_files.append(part)
                actual_duration = probe_duration(part) or max(0.0, e - s)
                part_timeline.append({
                    "source_start": round(float(s), 3),
                    "source_end": round(float(e), 3),
                    "actual_duration": round(actual_duration, 3),
                })

            log_line()
            log_line("⏳ Concatenating…")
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
                log_line(f"⚠ temp files kept at {workdir}")
            else:
                shutil.rmtree(workdir, ignore_errors=True)

    elapsed = time.time() - t0
    emit_progress("finalize", "写入预览结果", overall_pct=99.0, stage_pct=100.0, detail=f"输出文件 {output_path.name}")
    log_line()
    log_line(f"✅ Done in {fmt(elapsed)}")
    log_line(f"   {fmt(total_in)} → {fmt(total_out)}  (removed {fmt(total_in - total_out)})")
    log_line(f"   → {output_path}")
    emit_progress("done", "导出完成", overall_pct=100.0, stage_pct=100.0, detail=f"已生成 {output_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
