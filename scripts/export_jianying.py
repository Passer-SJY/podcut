#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile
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


def cutcli_env(*, drafts_dir: Path | None = None) -> dict[str, str]:
    env = tool_env()
    if drafts_dir is not None:
        env["CUT_DRAFTS_DIR"] = str(drafts_dir)
    return env


def safe_stem(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "podcut-jianying-draft"


def unique_draft_id(name: str) -> str:
    base = safe_stem(name)
    if len(base) > 80:
        base = base[:80].rstrip()
    return f"{base}__podcut_{uuid.uuid4().hex[:8]}"


def fmt_hms(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


def probe_video(path: Path) -> dict:
    result = subprocess.run(
        [
            resolve_tool("ffprobe"),
            "-v", "error",
            "-show_entries", "format=duration:stream=index,codec_type,width,height",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
        env=tool_env(),
    )
    info = json.loads(result.stdout or "{}")
    streams = info.get("streams") or []
    fmt = info.get("format") or {}
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "duration_sec": float(fmt.get("duration") or 0.0),
        "duration_us": int(round(float(fmt.get("duration") or 0.0) * 1_000_000)),
        "width": int(v.get("width") or 1920) if v else 1920,
        "height": int(v.get("height") or 1080) if v else 1080,
        "has_audio": bool(a),
    }


def create_lightweight_bootstrap_video(video_info: dict) -> Path:
    width = max(16, int(video_info.get("width") or 1920))
    height = max(16, int(video_info.get("height") or 1080))
    handle = tempfile.NamedTemporaryFile(prefix="podcut-lightweight-bootstrap.", suffix=".mp4", delete=False)
    bootstrap = Path(handle.name)
    handle.close()
    subprocess.run(
        [
            resolve_tool("ffmpeg"),
            "-y",
            "-f", "lavfi",
            "-i", f"color=c=black:s={width}x{height}:r=25",
            "-f", "lavfi",
            "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-t", "0.2",
            "-shortest",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-movflags", "+faststart",
            str(bootstrap),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=tool_env(),
    )
    return bootstrap


def run_json_command(cmd: list[str], *, env: dict[str, str] | None = None) -> dict:
    if cmd and cmd[0] == "cutcli":
        cmd = [resolve_tool("cutcli")] + cmd[1:]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env or tool_env())
    try:
        return json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Expected JSON from command: {' '.join(cmd)}") from exc


def build_video_infos(video: Path, info: dict) -> str:
    payload = [{
        "videoUrl": str(video),
        "width": int(info["width"]),
        "height": int(info["height"]),
        "duration": int(info["duration_us"]),
        "start": 0,
        "end": int(info["duration_us"]),
        "volume": 1,
    }]
    return json.dumps(payload, ensure_ascii=False)


def load_draft_json(path: Path) -> dict:
    return json.loads(path.read_text())


def save_draft_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def resolve_draft_material_path(raw_path: str, draft_path: Path) -> Path | None:
    text = str(raw_path or "").strip()
    if not text:
        return None
    if text.startswith("##_draftpath_placeholder_") and "##/" in text:
        rel = text.split("##/", 1)[1]
        return draft_path / rel
    if text.startswith("##") and "##/" in text:
        rel = text.split("##/", 1)[1]
        return draft_path / rel
    candidate = Path(text).expanduser()
    return candidate if candidate.is_absolute() else (draft_path / candidate)


def _rewrite_draft_resource_path(raw_path: str, new_filename: str) -> str:
    text = str(raw_path or "").strip()
    if "/Resources/" not in text:
        return text
    prefix = text.rsplit("/Resources/", 1)[0]
    return f"{prefix}/Resources/{new_filename}"


def iter_timeline_payload_paths(draft_path: Path) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        if path.exists() and path not in seen:
            paths.append(path)
            seen.add(path)

    for filename in ("draft_info.json", "draft_content.json"):
        add(draft_path / filename)

    project_path = draft_path / "Timelines" / "project.json"
    if project_path.exists():
        try:
            project = load_draft_json(project_path)
        except Exception:
            project = {}
        main_timeline_id = str(project.get("main_timeline_id") or "").strip()
        if main_timeline_id:
            timeline_dir = draft_path / "Timelines" / main_timeline_id
            for filename in ("draft_info.json",):
                add(timeline_dir / filename)

    return paths


def rewrite_timeline_payload(data: dict, *, video_info: dict, spans: list[tuple[float, float]]) -> tuple[dict, int, int]:
    tracks = data.get("tracks") or []
    if not tracks:
        raise RuntimeError("draft timeline payload missing tracks")
    track = tracks[0]
    existing_segments = track.get("segments") or []
    materials = (data.get("materials") or {}).get("videos") or []
    if not existing_segments or not materials:
        raise RuntimeError("draft missing initial video segment/material")

    base_segment = json.loads(json.dumps(existing_segments[0]))
    base_material = json.loads(json.dumps(materials[0]))
    base_material_id = str(base_material.get("id") or "")
    if not base_material_id:
        raise RuntimeError("draft video material missing id")

    timeline_segments = []
    cursor_us = 0
    for idx, (start_sec, end_sec) in enumerate(spans, start=1):
        src_start_us = int(round(float(start_sec) * 1_000_000))
        src_end_us = int(round(float(end_sec) * 1_000_000))
        duration_us = max(0, src_end_us - src_start_us)
        if duration_us <= 0:
            continue
        seg = json.loads(json.dumps(base_segment))
        seg["id"] = str(uuid.uuid4())
        seg["material_id"] = base_material_id
        seg["source_timerange"] = {
            "duration": duration_us,
            "start": src_start_us,
        }
        seg["target_timerange"] = {
            "duration": duration_us,
            "start": cursor_us,
        }
        seg["render_index"] = 14000
        seg["track_render_index"] = 3
        seg["speed"] = 1
        seg["volume"] = 1
        seg["visible"] = True
        seg["extra_material_refs"] = []
        seg["last_nonzero_volume"] = 1
        seg["reverse"] = False
        seg["template_id"] = ""
        seg["template_scene"] = "default"
        timeline_segments.append(seg)
        cursor_us += duration_us

    if not timeline_segments:
        raise RuntimeError("no non-empty spans to export")

    track["segments"] = timeline_segments
    data["duration"] = cursor_us
    data["materials"]["videos"] = [base_material]
    data["relationships"] = []

    base_material["duration"] = int(video_info["duration_us"])
    base_material["width"] = int(video_info["width"])
    base_material["height"] = int(video_info["height"])
    base_material["has_audio"] = bool(video_info.get("has_audio"))
    if isinstance(base_material.get("stable"), dict):
        base_material["stable"]["time_range"] = {
            "duration": int(video_info["duration_us"]),
            "start": 0,
        }

    return data, len(timeline_segments), cursor_us


def rewrite_as_source_timeline(draft_path: Path, *, video_info: dict, spans: list[tuple[float, float]]) -> tuple[int, int, list[str]]:
    updated_files: list[str] = []
    segment_count: int | None = None
    timeline_duration_us: int | None = None
    for draft_json_path in iter_timeline_payload_paths(draft_path):
        payload = load_draft_json(draft_json_path)
        payload, count, duration_us = rewrite_timeline_payload(
            payload,
            video_info=video_info,
            spans=spans,
        )
        save_draft_json(draft_json_path, payload)
        updated_files.append(str(draft_json_path.relative_to(draft_path)))
        if segment_count is None:
            segment_count = count
        if timeline_duration_us is None:
            timeline_duration_us = duration_us

    if segment_count is None or timeline_duration_us is None or not updated_files:
        raise RuntimeError("draft missing draft_info.json / draft_content.json")
    return segment_count, timeline_duration_us, updated_files


def sync_draft_metadata(draft_path: Path, *, draft_name: str) -> None:
    meta_path = draft_path / "draft_meta_info.json"
    if meta_path.exists():
        meta = load_draft_json(meta_path)
        if isinstance(meta, dict):
            meta["draft_name"] = draft_name
            meta["tm_draft_modified"] = max(int(meta.get("tm_draft_modified") or 0), int(meta.get("tm_draft_create") or 0))
            save_draft_json(meta_path, meta)

    project_path = draft_path / "Timelines" / "project.json"
    if project_path.exists():
        project = load_draft_json(project_path)
        timelines = project.get("timelines") or []
        if timelines and isinstance(timelines[0], dict):
            timelines[0]["name"] = draft_name
        save_draft_json(project_path, project)


def remove_local_draft_media(draft_path: Path) -> int:
    draft_info_path = draft_path / "draft_info.json"
    if not draft_info_path.exists():
        return 0
    payload = load_draft_json(draft_info_path)
    materials = (payload.get("materials") or {}).get("videos") or []
    removed = 0
    for material in materials:
        resource_path = resolve_draft_material_path(material.get("path") or material.get("media_path") or "", draft_path)
        if resource_path is None:
            continue
        try:
            if resource_path.exists() or resource_path.is_symlink():
                resource_path.unlink()
                removed += 1
        except FileNotFoundError:
            continue
    return removed


def link_local_draft_media(draft_path: Path, *, source_video: Path) -> int:
    linked = 0
    resources_dir = draft_path / "Resources"
    for draft_json_path in iter_timeline_payload_paths(draft_path):
        payload = load_draft_json(draft_json_path)
        materials = (payload.get("materials") or {}).get("videos") or []
        for material in materials:
            raw_path = material.get("path") or material.get("media_path") or ""
            material_path = resolve_draft_material_path(raw_path, draft_path)
            if material_path is None:
                continue
            if material_path.parent != resources_dir:
                continue
            if material_path.exists() or material_path.is_symlink():
                material_path.unlink()
            material_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(str(source_video), str(material_path))
            except OSError:
                try:
                    os.link(str(source_video), str(material_path))
                except OSError as exc:
                    raise RuntimeError(f"failed to create lightweight media link: {material_path}") from exc
            linked += 1
    return linked


def pack_draft_archive(draft_path: Path, output_path: Path) -> tuple[int, int]:
    files = sorted(path for path in draft_path.rglob("*") if path.is_file())
    if not files:
        raise RuntimeError("draft folder is empty")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    total_bytes = sum(path.stat().st_size for path in files)
    report_step = 32 * 1024 * 1024
    total_units = max(1, math.ceil(total_bytes / report_step))
    packed_bytes = 0
    next_report = report_step

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for path in files:
            rel = path.relative_to(draft_path).as_posix()
            info = zipfile.ZipInfo.from_file(path, arcname=rel)
            info.compress_type = zipfile.ZIP_STORED
            with path.open("rb") as src, zf.open(info, "w", force_zip64=True) as dst:
                while True:
                    chunk = src.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
                    packed_bytes += len(chunk)
                    if packed_bytes >= next_report or packed_bytes == total_bytes:
                        done_units = min(total_units, math.ceil(packed_bytes / report_step))
                        print(f"  [{done_units}/{total_units}] Packing {rel}")
                        next_report = ((packed_bytes // report_step) + 1) * report_step

    return len(files), total_bytes


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("selections", type=Path)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--draft-name", type=str, default="")
    ap.add_argument("--remove-breaths", dest="remove_breaths", action="store_true", default=True)
    ap.add_argument("--keep-breaths", dest="remove_breaths", action="store_false")
    ap.add_argument("--lightweight", action="store_true", help="Only generate a local lightweight draft; do not build a shareable zip")
    args = ap.parse_args(argv)

    video = args.video.resolve()
    selections_path = args.selections.resolve()
    selections = load_selections(selections_path)

    draft_name = (args.draft_name or f"{video.stem} - PodCut剪映草稿").strip()
    internal_draft_id = unique_draft_id(draft_name)
    output_path = (args.output or video.with_name(f"{safe_stem(draft_name)}.jianying-draft.zip")).resolve()
    if not args.lightweight and output_path.suffix.lower() != ".zip":
        output_path = output_path.with_suffix(".zip")
    if args.lightweight and output_path.exists():
        output_path.unlink()

    video_info = probe_video(video)
    spans, stats = build_export_spans(video, selections, remove_breaths=args.remove_breaths)
    if not spans:
        spans = [
            (float(seg["start"]), float(seg["end"]))
            for seg in selections["segments"]
            if "cut" not in (seg.get("tags") or [])
        ]

    kept_total = sum(max(0.0, end - start) for start, end in spans)

    print(f"▶ Video:          {video}")
    print(f"▶ Selections:     {selections_path}")
    print(f"▶ Output:         {output_path if not args.lightweight else '(lightweight local draft only)'}")
    print(f"▶ Kept spans:     {len(spans)} ({fmt_hms(kept_total)})")
    if stats.get("breathless"):
        print(f"▶ Breathless:     yes · words={stats.get('selected_words', 0)} · filler dropped={stats.get('dropped_filler_words', 0)}")
    elif stats.get("remove_breaths"):
        print("▶ Breathless:     requested but unavailable")
    else:
        print("▶ Breathless:     off")
    print()

    print("⏳ Creating standard draft…")
    draft_dir_override = video.parent if args.lightweight else None
    cutcli_runtime_env = cutcli_env(drafts_dir=draft_dir_override)
    draft_meta = run_json_command([
        "cutcli", "draft", "create",
        "--width", str(video_info["width"]),
        "--height", str(video_info["height"]),
        "--name", internal_draft_id,
    ], env=cutcli_runtime_env)
    draft_id = str(draft_meta.get("draftId") or internal_draft_id)
    default_draft_root = (
        Path.home() / "Movies" / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft"
        if not args.lightweight
        else video.parent
    )
    draft_root = Path(
        draft_meta.get("filePath")
        or (default_draft_root / draft_id)
    )
    print(f"   → draft id: {draft_id}")

    print("⏳ Importing source video…")
    subprocess.run(
        [resolve_tool("cutcli"), "videos", "add", draft_id, "--video-infos", build_video_infos(video, video_info)],
        check=True,
        env=cutcli_runtime_env,
    )

    print("⏳ Rebuilding timeline from source cut spans…")
    segment_count, timeline_duration_us, updated_files = rewrite_as_source_timeline(
        draft_root,
        video_info=video_info,
        spans=spans,
    )
    sync_draft_metadata(draft_root, draft_name=draft_name)
    print(f"   → source segments: {segment_count}")
    print(f"   → timeline duration: {fmt_hms(timeline_duration_us / 1_000_000)}")
    print(f"   → synced files: {', '.join(updated_files)}")

    print("⏳ Verifying standard draft…")
    draft_info = run_json_command(["cutcli", "draft", "info", draft_id], env=cutcli_runtime_env)
    print(f"   → draft info duration: {fmt_hms(float(draft_info.get('duration') or 0) / 1_000_000)}")

    if args.lightweight:
        print("⏳ Linking local media to source…")
        linked_count = link_local_draft_media(draft_root, source_video=video)
        print(f"   → linked media: {linked_count}")
        print("⏳ Skipping zip archive…")
        print("   → lightweight mode: draft keeps the shortcut for manual relink")
    else:
        print("⏳ Zipping standard draft…")
        file_count, total_bytes = pack_draft_archive(draft_root, output_path)
        print(f"   → packed files: {file_count}")
        print(f"   → packed size: {total_bytes / (1024 * 1024):.1f} MiB")
    print()
    print("✅ Done")
    print(f"   Mode:         {'lightweight local draft' if args.lightweight else 'source-based timeline draft'}")
    print(f"   Draft folder: {draft_root}")
    if args.lightweight:
        print("   Archive:      (not generated)")
    else:
        print(f"   Archive:      {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
