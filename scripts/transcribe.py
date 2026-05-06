#!/usr/bin/env python3
"""
Transcribe a video with speaker diarization using WhisperX + pyannote.

Usage:
    transcribe.py <video> [--num-speakers N] [--language zh|en|auto]
                          [--model large-v3|medium|small]
                          [--output path/to/transcript.json]

Writes a transcript JSON next to the video (or to --output if given) with the
schema described in the skill's SKILL.md.
"""

from __future__ import annotations

import argparse
import audioop
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

try:
    from opencc import OpenCC as _OpenCC
except Exception:
    try:
        from opencc_python_reimplemented import OpenCC as _OpenCC
    except Exception:
        _OpenCC = None


MODELSCOPE_FASTER_WHISPER_MIRRORS = {
    "large-v3": "pengzhendong/faster-whisper-large-v3",
    "medium": "pengzhendong/faster-whisper-medium",
}
PROGRESS_PREFIX = "__PODCUT_PROGRESS__"
DEFAULT_ZH_INITIAL_PROMPT = (
    "以下内容是双人中文对谈逐字稿，请统一输出简体中文，"
    "保留原始口语表达，不要输出繁体中文。"
)
BOUNDARY_BRIDGE_WORDS = {
    "嗯", "啊", "额", "呃", "哦", "噢", "唔", "对", "好", "行", "是", "不是",
    "ok", "okay",
}
SIMPLIFIED_CONVERTER = _OpenCC("t2s") if _OpenCC is not None else None


def clamp_pct(value: float) -> float:
    return max(0.0, min(100.0, float(value)))


class ProgressReporter:
    """Emit structured progress events that the local server can parse."""

    def __init__(self) -> None:
        self._last_overall = -1.0
        self._last_stage = ""
        self._last_stage_pct = -1.0
        self._last_detail = ""

    def emit(self, stage: str, label: str, overall_pct: float, *,
             stage_pct: float | None = None, detail: str = "") -> None:
        overall_pct = clamp_pct(overall_pct)
        stage_pct = None if stage_pct is None else clamp_pct(stage_pct)

        should_emit = (
            stage != self._last_stage
            or detail != self._last_detail
            or stage_pct is None
            or abs(stage_pct - self._last_stage_pct) >= 1.0
            or abs(overall_pct - self._last_overall) >= 0.5
            or overall_pct in (0.0, 100.0)
        )
        if not should_emit:
            return

        payload = {
            "stage": stage,
            "label": label,
            "overall_pct": round(overall_pct, 2),
            "stage_pct": None if stage_pct is None else round(stage_pct, 2),
            "detail": detail,
        }
        print(f"{PROGRESS_PREFIX}{json.dumps(payload, ensure_ascii=False)}", flush=True)
        self._last_overall = overall_pct
        self._last_stage = stage
        self._last_stage_pct = -1.0 if stage_pct is None else stage_pct
        self._last_detail = detail

    def callback(self, stage: str, label: str, overall_start: float, overall_end: float, *,
                 stage_start: float = 0.0, stage_end: float = 100.0,
                 detail_prefix: str = ""):
        def _inner(raw_pct: float) -> None:
            raw_pct = clamp_pct(raw_pct)
            stage_pct = stage_start + (stage_end - stage_start) * (raw_pct / 100.0)
            overall_pct = overall_start + (overall_end - overall_start) * (stage_pct / 100.0)
            detail = f"{detail_prefix} {raw_pct:.0f}%".strip()
            self.emit(stage, label, overall_pct, stage_pct=stage_pct, detail=detail)
        return _inner


def apply_hf_network_defaults() -> None:
    """Use mirror-friendly HuggingFace defaults for direct CLI runs in China."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    # Prevent large downloads from bypassing the mirror through Xet/S3 URLs.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "0")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def load_env(env_path: Path) -> None:
    """Load HF_TOKEN (and other vars) from the skill's .env file."""
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip())


def is_chinese_language(language: str | None) -> bool:
    norm = str(language or "").strip().lower()
    return norm in {"zh", "zh-cn", "zh-hans", "zh-tw", "zh-hk", "zh-sg", "yue", "cmn"}


def to_simplified_text(text: str, *, force: bool = True) -> str:
    value = str(text or "").strip()
    if not value or not force or SIMPLIFIED_CONVERTER is None:
        return value
    try:
        return str(SIMPLIFIED_CONVERTER.convert(value) or value).strip()
    except Exception:
        return value


def default_initial_prompt(language: str, force_simplified: bool) -> str | None:
    if is_chinese_language(language):
        if force_simplified:
            return DEFAULT_ZH_INITIAL_PROMPT
        return "以下内容是中文对谈逐字稿，请保留原始口语表达。"
    return None


def build_temperature_schedule(base_temperature: float, increment: float | None) -> list[float]:
    base = max(0.0, min(1.0, float(base_temperature)))
    step = max(0.0, float(increment or 0.0))
    if step <= 0.0:
        return [round(base, 2)]

    schedule: list[float] = []
    current = base
    while current <= 1.0001:
        schedule.append(round(current, 2))
        current += step
    return schedule or [round(base, 2)]


def build_asr_options(args: argparse.Namespace) -> dict:
    initial_prompt = str(args.initial_prompt or "").strip() or default_initial_prompt(args.language, args.force_simplified)
    hotwords = str(args.hotwords or "").strip() or None
    return {
        "beam_size": int(args.beam_size),
        "best_of": int(args.best_of),
        "patience": float(args.patience),
        "repetition_penalty": float(args.repetition_penalty),
        "no_repeat_ngram_size": int(args.no_repeat_ngram_size),
        "compression_ratio_threshold": float(args.compression_ratio_threshold),
        "log_prob_threshold": float(args.log_prob_threshold),
        "no_speech_threshold": float(args.no_speech_threshold),
        "condition_on_previous_text": bool(args.condition_on_previous_text),
        "temperatures": build_temperature_schedule(args.temperature, args.temperature_increment_on_fallback),
        "initial_prompt": initial_prompt,
        "hotwords": hotwords,
    }


def build_vad_options(args: argparse.Namespace) -> dict:
    return {
        "chunk_size": int(args.vad_chunk_size),
        "vad_onset": float(args.vad_onset),
        "vad_offset": float(args.vad_offset),
    }


def describe_asr_options(asr_options: dict, vad_options: dict) -> tuple[str, str]:
    decode_summary = (
        f"beam={asr_options['beam_size']} patience={asr_options['patience']}"
        f" rep_penalty={asr_options['repetition_penalty']}"
        f" no_repeat_ngram={asr_options['no_repeat_ngram_size']}"
        f" temp={','.join(f'{t:.1f}' for t in asr_options['temperatures'])}"
    )
    vad_summary = (
        f"chunk={vad_options['chunk_size']}s onset={vad_options['vad_onset']:.2f}"
        f" offset={vad_options['vad_offset']:.2f}"
    )
    return decode_summary, vad_summary


def ensure_ffmpeg() -> None:
    if subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0:
        print("✗ ffmpeg not on PATH. Run setup.sh first.", file=sys.stderr)
        sys.exit(1)


def extract_audio(video: Path, out_wav: Path) -> None:
    """Extract 16kHz mono wav by folding all source channels into one."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video),
        "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)


def probe_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]).decode().strip()
    return float(out)


def fmt_duration(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def estimate_asr_runtime(audio_duration: float, model_name: str, device: str) -> float:
    model_name = (model_name or "").lower()
    if "large" in model_name:
        factor = 0.35
    elif "medium" in model_name:
        factor = 0.24
    else:
        factor = 0.18
    if device != "cpu":
        factor *= 0.6
    return max(45.0, min(audio_duration * factor, 45.0 * 60.0))


def prepare_runtime_dirs(skill_dir: Path) -> Path:
    cache_dir = skill_dir / ".cache"
    mpl_cache = cache_dir / "matplotlib"
    hf_cache = cache_dir / "huggingface"
    hub_cache = hf_cache / "hub"
    for path in (cache_dir, mpl_cache, hf_cache, hub_cache):
        path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    os.environ.setdefault("HF_HOME", str(hf_cache))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hub_cache))
    return hub_cache


def resolve_local_model_path(skill_dir: Path, model_name: str) -> Path | None:
    cache_roots = [
        skill_dir / ".cache" / "huggingface" / "hub",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    for root in cache_roots:
        manual = root / f"models--Systran--faster-whisper-{model_name}" / "snapshots" / "manual"
        if (manual / "model.bin").exists():
            return manual
    return None


def maybe_download_modelscope_mirror(skill_dir: Path, model_name: str) -> Path | None:
    repo_id = MODELSCOPE_FASTER_WHISPER_MIRRORS.get(model_name)
    if not repo_id:
        return None

    manual_dir = (
        skill_dir / ".cache" / "huggingface" / "hub" /
        f"models--Systran--faster-whisper-{model_name}" / "snapshots" / "manual"
    )
    if (manual_dir / "model.bin").exists():
        return manual_dir

    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except Exception as e:
        print(f"   ⚠ ModelScope unavailable ({e}); falling back to HuggingFace download")
        return None

    manual_dir.mkdir(parents=True, exist_ok=True)
    print(f"   → local faster-whisper cache missing; trying ModelScope mirror {repo_id}")
    snapshot_download(
        repo_id,
        local_dir=str(manual_dir),
        allow_patterns=["*.json", "*.txt", "model.bin"],
        max_workers=4,
    )
    if (manual_dir / "model.bin").exists():
        print(f"   → cached mirror model at {manual_dir}")
        return manual_dir

    print("   ⚠ ModelScope mirror download finished without model.bin; falling back to HuggingFace")
    return None


def probe_audio_channels(path: Path) -> int:
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "stream=index,codec_type,channels",
        "-of", "json",
        str(path),
    ]).decode() or "{}")
    streams = info.get("streams") or []
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not audio_stream:
        return 0
    return int(audio_stream.get("channels") or 0)


def extract_audio_channel(video: Path, channel_index: int, out_wav: Path) -> None:
    """Extract one source channel to mono wav without mixing other channels in."""
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video),
        "-map", "0:a:0",
        "-af", f"pan=mono|c0=c{channel_index}",
        "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(out_wav),
    ], check=True)


def describe_audio_strategy(channel_count: int, speaker_mode: str) -> str:
    if speaker_mode == "stereo_channels":
        return "左右声道分别识别并固定映射成两个说话人"
    if channel_count >= 2:
        return "先把左右声道混合成一个单声道，再做统一转写和说话人分离"
    return "单声道直接转写并做说话人分离"


def load_mono_wav_bytes(path: Path) -> tuple[int, int, bytes]:
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        if channels != 1:
            raise ValueError(f"{path.name} is not mono")
        if sample_width != 2:
            raise ValueError(f"{path.name} sample width {sample_width} is unsupported")
        frames = wav_file.readframes(wav_file.getnframes())
    return sample_rate, sample_width, frames


def rms_for_window(frames: bytes, sample_rate: int, sample_width: int,
                   start: float, end: float) -> float:
    total_frames = len(frames) // sample_width
    start_frame = max(0, min(total_frames, int(start * sample_rate)))
    end_frame = max(start_frame + 1, min(total_frames, int(end * sample_rate)))
    chunk = frames[start_frame * sample_width:end_frame * sample_width]
    if not chunk:
        return 0.0
    return float(audioop.rms(chunk, sample_width))


def _channel_energy(left_frames: bytes, right_frames: bytes,
                    sample_rate: int, sample_width: int,
                    start: float, end: float) -> tuple[float, float, float]:
    left_rms = rms_for_window(left_frames, sample_rate, sample_width, start, end)
    right_rms = rms_for_window(right_frames, sample_rate, sample_width, start, end)
    score_db = 20.0 * math.log10((left_rms + 1.0) / (right_rms + 1.0))
    return left_rms, right_rms, score_db


def _dominant_channel(left_rms: float, right_rms: float, score_db: float) -> tuple[str | None, bool]:
    if left_rms < 8 and right_rms < 8:
        return None, False
    if score_db >= 1.8:
        return "left", True
    if score_db <= -1.8:
        return "right", True
    return ("left" if left_rms >= right_rms else "right"), False


def assign_speakers_from_stereo_energy(result: dict, left_wav: Path, right_wav: Path) -> tuple[dict, dict]:
    left_rate, left_width, left_frames = load_mono_wav_bytes(left_wav)
    right_rate, right_width, right_frames = load_mono_wav_bytes(right_wav)
    if left_rate != right_rate or left_width != right_width:
        raise ValueError("left/right channel wav format mismatch")

    speaker_hint_counts: dict[str, dict[str, int]] = {}
    assigned_segments: list[dict] = []
    flat_words: list[dict] = []
    for seg_idx, seg in enumerate(result["segments"]):
        seg_words = []
        raw_words = seg.get("words") or []
        if not raw_words and (seg.get("text") or "").strip():
            raw_words = [{
                "word": str(seg.get("text") or "").strip(),
                "start": seg.get("start"),
                "end": seg.get("end"),
                "speaker": seg.get("speaker") or "UNKNOWN",
            }]
        for word_idx, word in enumerate(raw_words):
            text = str(word.get("word") or word.get("text") or "").strip()
            if not text:
                continue
            start = float(word.get("start") if word.get("start") is not None else seg.get("start") or 0.0)
            end = float(word.get("end") if word.get("end") is not None else start)
            if end <= start:
                end = start + 0.05
            probe_start = max(0.0, start - 0.02)
            probe_end = max(probe_start + 0.03, end + 0.02)
            left_rms, right_rms, score_db = _channel_energy(
                left_frames, right_frames, left_rate, left_width, probe_start, probe_end,
            )
            channel, confident = _dominant_channel(left_rms, right_rms, score_db)
            original_speaker = str(word.get("speaker") or seg.get("speaker") or "UNKNOWN")
            if confident and channel:
                speaker_hint_counts.setdefault(original_speaker, {"left": 0, "right": 0})[channel] += 1
            entry = {
                "id": str(word.get("id") or f"{seg_idx}:w{word_idx}"),
                "text": text,
                "start": start,
                "end": end,
                "channel": channel,
                "speaker": None,
                "score_db": score_db,
                "confident": confident,
                "original_speaker": original_speaker,
            }
            seg_words.append(entry)
            flat_words.append(entry)
        assigned_segments.append({
            **seg,
            "speaker": str(seg.get("speaker") or "UNKNOWN"),
            "channel": seg.get("channel"),
            "words": seg_words,
        })

    speaker_channel_hints: dict[str, str] = {}
    for speaker, counts in speaker_hint_counts.items():
        total = counts["left"] + counts["right"]
        if total < 3:
            continue
        if counts["left"] >= counts["right"] * 1.5:
            speaker_channel_hints[speaker] = "left"
        elif counts["right"] >= counts["left"] * 1.5:
            speaker_channel_hints[speaker] = "right"

    for idx, word in enumerate(flat_words):
        channel = word["channel"]
        if channel is None:
            channel = speaker_channel_hints.get(word["original_speaker"])
        if channel is None and not word["confident"]:
            neighbor_channels = []
            for back in range(max(0, idx - 2), idx):
                if flat_words[back]["channel"]:
                    neighbor_channels.append(flat_words[back]["channel"])
            for ahead in range(idx + 1, min(len(flat_words), idx + 3)):
                if flat_words[ahead]["channel"]:
                    neighbor_channels.append(flat_words[ahead]["channel"])
            if neighbor_channels:
                left_votes = neighbor_channels.count("left")
                right_votes = neighbor_channels.count("right")
                channel = "left" if left_votes >= right_votes else "right"
        if channel is None:
            channel = "left" if word["score_db"] >= 0 else "right"
        word["channel"] = channel

    for idx in range(1, max(0, len(flat_words) - 1)):
        prev_word = flat_words[idx - 1]
        cur_word = flat_words[idx]
        next_word = flat_words[idx + 1]
        if prev_word["channel"] == next_word["channel"] != cur_word["channel"]:
            duration = cur_word["end"] - cur_word["start"]
            prev_gap = max(0.0, cur_word["start"] - prev_word["end"])
            next_gap = max(0.0, next_word["start"] - cur_word["end"])
            if duration <= 0.45 and max(prev_gap, next_gap) <= 0.4:
                cur_word["channel"] = prev_word["channel"]

    speaker_counts = {"SPEAKER_00": 0, "SPEAKER_01": 0}
    confidence_hits = 0
    normalized_segments: list[dict] = []
    for seg in assigned_segments:
        seg_words = []
        left_words = 0
        right_words = 0
        for word in seg.get("words") or []:
            dominant_channel = "left" if word.get("channel") != "right" else "right"
            speaker = "SPEAKER_00" if dominant_channel == "left" else "SPEAKER_01"
            if word.get("confident"):
                confidence_hits += 1
            if dominant_channel == "left":
                left_words += 1
            else:
                right_words += 1
            speaker_counts[speaker] += 1
            seg_words.append({
                "id": word["id"],
                "word": word["text"],
                "text": word["text"],
                "start": round(float(word["start"]), 3),
                "end": round(float(word["end"]), 3),
                "speaker": speaker,
                "channel": dominant_channel,
            })
        dominant_channel = "left" if left_words >= right_words else "right"
        seg_speaker = "SPEAKER_00" if dominant_channel == "left" else "SPEAKER_01"
        normalized_segments.append({
            **seg,
            "speaker": seg_speaker,
            "channel": dominant_channel,
            "words": seg_words,
        })

    stats = {
        "speaker_counts": speaker_counts,
        "confident_words": confidence_hits,
        "total_words": len(flat_words),
        "speaker_channel_hints": speaker_channel_hints,
    }
    return {"segments": normalized_segments}, stats


class AsrHeartbeatProgress:
    """Keep the ASR stage visibly moving when WhisperX callbacks are sparse."""

    def __init__(self, reporter: ProgressReporter, stage: str, label: str,
                 overall_start: float, overall_end: float, *,
                 stage_start: float = 0.0, stage_end: float = 100.0,
                 detail_prefix: str = "", start_detail: str = "",
                 finish_detail: str = "", expected_seconds: float = 300.0,
                 synthetic_start_pct: float = 2.0, synthetic_cap_pct: float = 92.0,
                 tick_seconds: float = 2.0, stale_after: float = 3.5) -> None:
        self.reporter = reporter
        self.stage = stage
        self.label = label
        self.overall_start = overall_start
        self.overall_end = overall_end
        self.stage_start = stage_start
        self.stage_end = stage_end
        self.detail_prefix = detail_prefix or label
        self.start_detail = start_detail or f"{self.detail_prefix} 准备中"
        self.finish_detail = finish_detail or f"{self.detail_prefix} 完成"
        self.expected_seconds = max(30.0, float(expected_seconds))
        self.synthetic_start_pct = clamp_pct(synthetic_start_pct)
        self.synthetic_cap_pct = clamp_pct(max(synthetic_cap_pct, self.synthetic_start_pct))
        self.tick_seconds = max(0.5, float(tick_seconds))
        self.stale_after = max(self.tick_seconds, float(stale_after))
        self._display_pct = 0.0
        self._last_real_pct = 0.0
        self._started_at = 0.0
        self._last_real_at = 0.0
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def _emit_raw(self, raw_pct: float, detail: str) -> None:
        raw_pct = clamp_pct(raw_pct)
        stage_pct = self.stage_start + (self.stage_end - self.stage_start) * (raw_pct / 100.0)
        overall_pct = self.overall_start + (self.overall_end - self.overall_start) * (stage_pct / 100.0)
        self.reporter.emit(self.stage, self.label, overall_pct, stage_pct=stage_pct, detail=detail)

    def _elapsed_text(self) -> str:
        if not self._started_at:
            return "0:00:00"
        return fmt_duration(time.monotonic() - self._started_at)

    def _detail_text(self, raw_pct: float, *, synthetic: bool) -> str:
        approx = "约" if synthetic else ""
        return f"{self.detail_prefix}{approx} {raw_pct:.0f}% · 已运行 {self._elapsed_text()}"

    def _synthetic_pct(self, elapsed_seconds: float) -> float:
        ratio = max(0.0, min(1.0, elapsed_seconds / self.expected_seconds))
        eased = 1.0 - ((1.0 - ratio) ** 2)
        return self.synthetic_start_pct + (self.synthetic_cap_pct - self.synthetic_start_pct) * eased

    def _run(self) -> None:
        while not self._done.wait(self.tick_seconds):
            with self._lock:
                now = time.monotonic()
                if now - self._last_real_at < self.stale_after:
                    continue
                synthetic_pct = self._synthetic_pct(now - self._started_at)
                if synthetic_pct <= self._display_pct + 0.5:
                    continue
                self._display_pct = min(self.synthetic_cap_pct, synthetic_pct)
                display_pct = self._display_pct
            self._emit_raw(display_pct, self._detail_text(display_pct, synthetic=True))

    def start(self) -> None:
        now = time.monotonic()
        with self._lock:
            if self._thread is not None:
                return
            self._started_at = now
            self._last_real_at = now
            self._display_pct = max(self._display_pct, self.synthetic_start_pct)
            thread = threading.Thread(
                target=self._run,
                daemon=True,
                name=f"podcut-{self.stage}-heartbeat",
            )
            self._thread = thread
            display_pct = self._display_pct
        self._emit_raw(display_pct, self.start_detail)
        thread.start()

    def progress_callback(self, raw_pct: float) -> None:
        raw_pct = clamp_pct(raw_pct)
        with self._lock:
            self._last_real_at = time.monotonic()
            self._last_real_pct = max(self._last_real_pct, raw_pct)
            self._display_pct = max(self._display_pct, self._last_real_pct)
            display_pct = self._display_pct
        self._emit_raw(display_pct, self._detail_text(display_pct, synthetic=False))

    def finish(self) -> None:
        self._done.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=self.tick_seconds + 0.2)
        self._emit_raw(100.0, self.finish_detail)

    def abort(self) -> None:
        self._done.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=self.tick_seconds + 0.2)


def transcribe_audio_file(whisperx, asr_model, wav_path: Path, language: str,
                          batch_size: int, progress_callback=None,
                          asr_heartbeat: AsrHeartbeatProgress | None = None) -> tuple[object, dict, str]:
    audio = whisperx.load_audio(str(wav_path))
    callback = progress_callback
    if asr_heartbeat is not None:
        asr_heartbeat.start()
        callback = asr_heartbeat.progress_callback
    try:
        asr_result = asr_model.transcribe(
            audio,
            batch_size=batch_size,
            language=None if language == "auto" else language,
            progress_callback=callback,
        )
    except Exception:
        if asr_heartbeat is not None:
            asr_heartbeat.abort()
        raise
    if asr_heartbeat is not None:
        asr_heartbeat.finish()
    detected_lang = asr_result.get("language", language)
    return audio, asr_result, detected_lang


def align_segments(whisperx, audio, asr_result: dict, detected_lang: str,
                   transcribe_device: str, align_cache: dict[str, tuple],
                   label: str | None = None, progress_callback=None) -> dict:
    prefix = f" for {label}" if label else ""
    try:
        print(f"⏳ Aligning word timestamps{prefix}…")
        if detected_lang not in align_cache:
            align_cache[detected_lang] = whisperx.load_align_model(
                language_code=detected_lang, device=transcribe_device,
            )
        align_model, metadata = align_cache[detected_lang]
        return whisperx.align(
            asr_result["segments"], align_model, metadata, audio,
            device=transcribe_device, return_char_alignments=False,
            progress_callback=progress_callback,
        )
    except Exception as e:
        print(f"   ⚠ alignment skipped ({e}); using segment-level timestamps only")
        return asr_result


def _compose_segment_text(tokens: list[str]) -> str:
    text = ""
    for token in tokens:
        piece = str(token or "").strip()
        if not piece:
            continue
        if not text:
            text = piece
            continue
        if piece in "，。！？；：,.!?;:)】）》」』":
            text += piece
        elif piece[:1].isalnum() and text[-1:].isalnum():
            text += " " + piece
        else:
            text += piece
    return text.strip()


def _normalized_word_token(text: str) -> str:
    return re.sub(r"[\s\.,，。！？!?:：；、“”\"'`~·\-\—…·\(\)（）\[\]【】<>《》]+", "", (text or "").strip()).lower()


def extract_word_rows(result: dict, *, force_simplified: bool = True) -> list[dict]:
    rows: list[dict] = []
    fallback_idx = 0
    for seg in result.get("segments") or []:
        seg_start = float(seg.get("start") or 0.0)
        seg_end = float(seg.get("end") or seg_start)
        seg_speaker = str(seg.get("speaker") or "UNKNOWN")
        seg_channel = seg.get("channel")
        seg_words = seg.get("words") or []
        if not seg_words and (seg.get("text") or "").strip():
            seg_words = [{
                "word": to_simplified_text(seg.get("text") or "", force=force_simplified),
                "start": seg_start,
                "end": seg_end,
                "speaker": seg_speaker,
            }]
        for word in seg_words:
            text = to_simplified_text(word.get("word") or word.get("text") or "", force=force_simplified)
            if not text:
                continue
            start = float(word.get("start") if word.get("start") is not None else seg_start)
            end = float(word.get("end") if word.get("end") is not None else start)
            if end <= start:
                end = min(seg_end, start + 0.05)
            rows.append({
                "id": str(word.get("id") or f"w{fallback_idx}"),
                "text": text,
                "start": round(start, 3),
                "end": round(end, 3),
                "speaker": str(word.get("speaker") or seg_speaker),
                "channel": word.get("channel") or seg_channel,
                "order": fallback_idx,
            })
            fallback_idx += 1
    rows.sort(key=lambda item: (item["start"], item["end"], item.get("order", 0)))
    return rows


def collapse_repeated_word_rows(
    word_rows: list[dict], *,
    min_phrase_words: int = 2,
    max_phrase_words: int = 6,
    max_repeat_gap: float = 0.18,
    max_phrase_span: float = 6.0,
    max_duration_ratio: float = 2.4,
) -> list[dict]:
    if len(word_rows) < min_phrase_words * 2:
        return word_rows

    cleaned: list[dict] = []
    idx = 0
    total = len(word_rows)
    while idx < total:
        remaining = total - idx
        best_size = 0
        max_size = min(max_phrase_words, remaining // 2)
        for size in range(max_size, min_phrase_words - 1, -1):
            first = word_rows[idx:idx + size]
            second = word_rows[idx + size:idx + size * 2]
            first_tokens = [_normalized_word_token(word.get("text") or "") for word in first]
            second_tokens = [_normalized_word_token(word.get("text") or "") for word in second]
            if not all(first_tokens) or first_tokens != second_tokens:
                continue

            first_span = max(0.0, float(first[-1]["end"]) - float(first[0]["start"]))
            second_span = max(0.0, float(second[-1]["end"]) - float(second[0]["start"]))
            repeat_gap = max(0.0, float(second[0]["start"]) - float(first[-1]["end"]))
            shorter = max(0.001, min(first_span, second_span))
            longer = max(first_span, second_span)
            if repeat_gap > max_repeat_gap:
                continue
            if first_span > max_phrase_span or second_span > max_phrase_span:
                continue
            if longer / shorter > max_duration_ratio:
                continue
            best_size = size
            break

        if not best_size:
            cleaned.append(dict(word_rows[idx]))
            idx += 1
            continue

        kept = [dict(word) for word in word_rows[idx:idx + best_size]]
        cleaned.extend(kept)
        idx += best_size
        while idx + best_size <= total:
            candidate = word_rows[idx:idx + best_size]
            keep_tokens = [_normalized_word_token(word.get("text") or "") for word in kept]
            cand_tokens = [_normalized_word_token(word.get("text") or "") for word in candidate]
            candidate_gap = max(0.0, float(candidate[0]["start"]) - float(kept[-1]["end"]))
            if cand_tokens != keep_tokens or candidate_gap > max_repeat_gap:
                break
            idx += best_size

    cleaned.sort(key=lambda item: (item["start"], item["end"], item.get("order", 0)))
    return cleaned


def _speaker_for_channel(channel: str | None) -> str | None:
    if channel == "left":
        return "SPEAKER_00"
    if channel == "right":
        return "SPEAKER_01"
    return None


def stabilize_singleton_channel_flips(
    word_rows: list[dict], *,
    cluster_gap: float = 0.24,
    attach_gap: float = 0.08,
    max_run_words: int = 1,
    max_run_duration: float = 0.9,
) -> list[dict]:
    if len(word_rows) < 3:
        return word_rows

    stabilized = [dict(word) for word in word_rows]

    def _apply_channel(start_idx: int, end_idx: int, channel: str) -> None:
        speaker = _speaker_for_channel(channel)
        for idx in range(start_idx, end_idx + 1):
            stabilized[idx]["channel"] = channel
            if speaker:
                stabilized[idx]["speaker"] = speaker

    cluster_start = 0
    while cluster_start < len(stabilized):
        cluster_end = cluster_start
        while cluster_end + 1 < len(stabilized):
            gap = float(stabilized[cluster_end + 1]["start"]) - float(stabilized[cluster_end]["end"])
            if gap > cluster_gap:
                break
            cluster_end += 1

        cluster = stabilized[cluster_start:cluster_end + 1]
        channels = [word.get("channel") for word in cluster if word.get("channel") in {"left", "right"}]
        if len(cluster) >= 3 and len(set(channels)) >= 2:
            runs: list[tuple[int, int, str]] = []
            run_start = cluster_start
            run_channel = stabilized[cluster_start].get("channel")
            for abs_idx in range(cluster_start + 1, cluster_end + 1):
                channel = stabilized[abs_idx].get("channel")
                if channel == run_channel:
                    continue
                runs.append((run_start, abs_idx - 1, str(run_channel)))
                run_start = abs_idx
                run_channel = channel
            runs.append((run_start, cluster_end, str(run_channel)))

            channel_counts = {"left": 0, "right": 0}
            for start_idx, end_idx, channel in runs:
                if channel in channel_counts:
                    channel_counts[channel] += (end_idx - start_idx + 1)

            majority_channel = "left" if channel_counts["left"] >= channel_counts["right"] else "right"

            for run_idx, (start_idx, end_idx, channel) in enumerate(runs):
                run_len = end_idx - start_idx + 1
                run_duration = max(0.0, float(stabilized[end_idx]["end"]) - float(stabilized[start_idx]["start"]))
                if channel not in {"left", "right"} or run_len > max_run_words or run_duration > max_run_duration:
                    continue

                if run_idx == 0 and len(runs) >= 2:
                    next_start, next_end, next_channel = runs[run_idx + 1]
                    gap = max(0.0, float(stabilized[next_start]["start"]) - float(stabilized[end_idx]["end"]))
                    next_len = next_end - next_start + 1
                    if next_len >= 2 and (run_len + next_len) <= 3 and gap <= attach_gap:
                        _apply_channel(start_idx, end_idx, next_channel)
                    elif next_channel == majority_channel and next_len >= 2 and gap <= attach_gap:
                        _apply_channel(start_idx, end_idx, next_channel)
                elif run_idx == len(runs) - 1 and len(runs) >= 2:
                    prev_start, prev_end, prev_channel = runs[run_idx - 1]
                    gap = max(0.0, float(stabilized[start_idx]["start"]) - float(stabilized[prev_end]["end"]))
                    prev_len = prev_end - prev_start + 1
                    if prev_len >= 2 and (prev_len + run_len) <= 3 and gap <= attach_gap:
                        _apply_channel(start_idx, end_idx, prev_channel)
                    elif prev_channel == majority_channel and prev_len >= 2 and gap <= attach_gap:
                        _apply_channel(start_idx, end_idx, prev_channel)
                else:
                    prev_start, prev_end, prev_channel = runs[run_idx - 1]
                    next_start, next_end, next_channel = runs[run_idx + 1]
                    prev_gap = max(0.0, float(stabilized[start_idx]["start"]) - float(stabilized[prev_end]["end"]))
                    next_gap = max(0.0, float(stabilized[next_start]["start"]) - float(stabilized[end_idx]["end"]))
                    if prev_channel == next_channel and prev_gap <= attach_gap and next_gap <= attach_gap:
                        _apply_channel(start_idx, end_idx, prev_channel)

        cluster_start = cluster_end + 1

    stabilized.sort(key=lambda item: (item["start"], item["end"], item.get("order", 0)))
    return stabilized


def enforce_channel_speaker_consistency(word_rows: list[dict]) -> list[dict]:
    normalized = [dict(word) for word in word_rows]
    for word in normalized:
        speaker = _speaker_for_channel(word.get("channel"))
        if speaker:
            word["speaker"] = speaker
    normalized.sort(key=lambda item: (item["start"], item["end"], item.get("order", 0)))
    return normalized


def repair_boundary_speaker_rows(word_rows: list[dict], *, max_bridge_words: int = 3, max_bridge_duration: float = 0.45) -> list[dict]:
    if len(word_rows) < 3:
        return word_rows

    repaired = [dict(word) for word in word_rows]

    def _is_bridge(text: str) -> bool:
        norm = _normalized_word_token(text)
        return bool(norm) and norm in BOUNDARY_BRIDGE_WORDS

    changed = True
    passes = 0
    while changed and passes < 3:
        changed = False
        passes += 1

        for idx in range(1, len(repaired) - 1):
            prev_word = repaired[idx - 1]
            cur_word = repaired[idx]
            next_word = repaired[idx + 1]
            cur_speaker = str(cur_word.get("speaker") or "UNKNOWN")
            prev_speaker = str(prev_word.get("speaker") or "UNKNOWN")
            next_speaker = str(next_word.get("speaker") or "UNKNOWN")
            if cur_speaker == prev_speaker and cur_speaker == next_speaker:
                continue

            duration = max(0.0, float(cur_word["end"]) - float(cur_word["start"]))
            text = str(cur_word.get("text") or "")
            bridge_like = _is_bridge(text)
            neighbor_match = prev_speaker == next_speaker

            if cur_speaker != prev_speaker and cur_speaker == next_speaker and bridge_like:
                cur_word["speaker"] = prev_speaker
                if not cur_word.get("channel"):
                    cur_word["channel"] = prev_word.get("channel") or next_word.get("channel")
                changed = True
                continue

            if bridge_like:
                if neighbor_match:
                    cur_word["speaker"] = prev_speaker
                    if not cur_word.get("channel"):
                        cur_word["channel"] = prev_word.get("channel") or next_word.get("channel")
                    changed = True
                    continue
                if idx >= 2:
                    prev_prev = repaired[idx - 2]
                    if str(prev_prev.get("speaker") or "UNKNOWN") == prev_speaker and duration <= max_bridge_duration:
                        cur_word["speaker"] = prev_speaker
                        if not cur_word.get("channel"):
                            cur_word["channel"] = prev_word.get("channel") or next_word.get("channel")
                        changed = True
                        continue

        runs: list[list[dict]] = []
        current_run: list[dict] = [repaired[0]]
        for word in repaired[1:]:
            if str(word.get("speaker") or "UNKNOWN") == str(current_run[-1].get("speaker") or "UNKNOWN"):
                current_run.append(word)
            else:
                runs.append(current_run)
                current_run = [word]
        runs.append(current_run)

        for run_idx in range(1, len(runs) - 1):
            run = runs[run_idx]
            prev_run = runs[run_idx - 1]
            next_run = runs[run_idx + 1]
            prev_speaker = str(prev_run[0].get("speaker") or "UNKNOWN")
            next_speaker = str(next_run[0].get("speaker") or "UNKNOWN")
            if prev_speaker != next_speaker:
                continue
            run_words = [w for w in run if str(w.get("text") or "").strip()]
            if not run_words:
                continue
            if not all(_is_bridge(word.get("text") or "") for word in run_words):
                continue
            run_duration = max(0.0, float(run[-1]["end"]) - float(run[0]["start"]))
            if len(run_words) <= max_bridge_words and run_duration <= max_bridge_duration:
                for word in run:
                    word["speaker"] = prev_speaker
                changed = True

    repaired.sort(key=lambda item: (item["start"], item["end"], item.get("order", 0)))
    return repaired


def resegment_word_rows(word_rows: list[dict], *, max_gap: float = 1.1) -> list[dict]:
    if not word_rows:
        return []

    segments: list[dict] = []
    current = {
        "speaker": word_rows[0]["speaker"],
        "channel": word_rows[0].get("channel"),
        "start": float(word_rows[0]["start"]),
        "end": float(word_rows[0]["end"]),
        "words": [word_rows[0]],
    }

    for word in word_rows[1:]:
        gap = float(word["start"]) - float(current["end"])
        same_speaker = str(word["speaker"]) == str(current["speaker"])
        same_channel = word.get("channel") == current.get("channel")
        if same_speaker and same_channel and gap <= max_gap:
            current["words"].append(word)
            current["end"] = max(float(current["end"]), float(word["end"]))
            continue
        segments.append(current)
        current = {
            "speaker": word["speaker"],
            "channel": word.get("channel"),
            "start": float(word["start"]),
            "end": float(word["end"]),
            "words": [word],
        }
    segments.append(current)

    out = []
    for idx, seg in enumerate(segments):
        words = seg["words"]
        out.append({
            "id": idx,
            "start": round(float(seg["start"]), 3),
            "end": round(float(seg["end"]), 3),
            "speaker": str(seg["speaker"]),
            "channel": seg.get("channel"),
            "text": _compose_segment_text([word["text"] for word in words]),
            "words": [
                {
                    "id": f"{idx}:w{word_idx}",
                    "text": str(word["text"]).strip(),
                    "start": round(float(word["start"]), 3),
                    "end": round(float(word["end"]), 3),
                    "speaker": str(word["speaker"]),
                    **({"channel": word.get("channel")} if word.get("channel") else {}),
                }
                for word_idx, word in enumerate(words)
            ],
        })
    return out


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path, help="Path to input video")
    ap.add_argument("--num-speakers", type=int, default=None,
                    help="Known speaker count. Strongly improves diarization — pass it if you know it.")
    ap.add_argument("--min-speakers", type=int, default=None)
    ap.add_argument("--max-speakers", type=int, default=None)
    ap.add_argument("--language", default="zh",
                    help="'zh', 'en', or 'auto'. Default 'zh' (this skill targets Chinese podcasts).")
    ap.add_argument("--model", default="large-v3",
                    help="Whisper model size. large-v3 = best Chinese accuracy; medium ≈ 3× faster.")
    ap.add_argument("--speaker-mode", default="mixdown_diarize", choices=["mixdown_diarize", "stereo_channels"],
                    help="Speaker attribution mode. 'mixdown_diarize' folds channels to mono before diarization.")
    ap.add_argument("--output", type=Path, default=None,
                    help="Output JSON path. Defaults to <video>.transcript.json")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="WhisperX batch size. Lower values are slower but sometimes steadier on long files.")
    ap.add_argument("--beam-size", type=int, default=8,
                    help="Beam width for decode. Higher is slower but can improve Chinese transcript accuracy.")
    ap.add_argument("--best-of", type=int, default=5,
                    help="Candidate count when temperature fallback sampling kicks in.")
    ap.add_argument("--patience", type=float, default=1.2,
                    help="Beam-search patience. Slightly above 1.0 can improve hard dialogue clips.")
    ap.add_argument("--repetition-penalty", type=float, default=1.05,
                    help="Penalty for repeated tokens. Helps reduce duplicated words.")
    ap.add_argument("--no-repeat-ngram-size", type=int, default=4,
                    help="Prevent repeated n-grams in decode. 0 disables the safeguard.")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="Base decode temperature.")
    ap.add_argument("--temperature-increment-on-fallback", type=float, default=0.2,
                    help="If > 0, retry failed chunks with temperature fallback steps up to 1.0.")
    ap.add_argument("--compression-ratio-threshold", type=float, default=2.2,
                    help="Stricter anti-hallucination threshold. Lower can reduce repeated junk.")
    ap.add_argument("--log-prob-threshold", type=float, default=-1.0,
                    help="Reject very low-confidence chunks below this average log prob.")
    ap.add_argument("--no-speech-threshold", type=float, default=0.45,
                    help="Silence threshold for ignoring non-speech chunks.")
    ap.add_argument("--vad-chunk-size", type=int, default=20,
                    help="VAD merge chunk size in seconds. Smaller improves turn boundaries but may reduce context.")
    ap.add_argument("--vad-onset", type=float, default=0.42,
                    help="VAD onset threshold. Lower is more sensitive to soft speech.")
    ap.add_argument("--vad-offset", type=float, default=0.30,
                    help="VAD offset threshold. Lower keeps short tail syllables more easily.")
    ap.add_argument("--initial-prompt", default="",
                    help="Optional custom ASR prompt. For Chinese, leaving blank uses an internal simplified-Chinese prompt.")
    ap.add_argument("--hotwords", default="",
                    help="Optional hotwords / hint phrases for faster-whisper.")
    ap.add_argument("--condition-on-previous-text", dest="condition_on_previous_text", action="store_true",
                    help="Feed previous decoded text into the next chunk. Can help continuity, but may increase looping.")
    ap.add_argument("--no-condition-on-previous-text", dest="condition_on_previous_text", action="store_false",
                    help="Disable previous-text conditioning. This is safer for long dialogue and repetition issues.")
    ap.set_defaults(condition_on_previous_text=False)
    ap.add_argument("--force-simplified", dest="force_simplified", action="store_true",
                    help="Convert transcript output to simplified Chinese when possible.")
    ap.add_argument("--no-force-simplified", dest="force_simplified", action="store_false",
                    help="Keep the model's original Chinese script without simplified conversion.")
    ap.set_defaults(force_simplified=True)
    args = ap.parse_args(argv)

    video = args.video.resolve()
    if not video.exists():
        print(f"✗ video not found: {video}", file=sys.stderr)
        return 1

    skill_dir = Path(__file__).resolve().parent.parent
    prepare_runtime_dirs(skill_dir)

    # Load HF token from skill's .env
    load_env(skill_dir / ".env")
    apply_hf_network_defaults()
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("✗ HF_TOKEN not set. Run setup.sh or add HF_TOKEN to .env.", file=sys.stderr)
        return 1

    ensure_ffmpeg()
    audio_channels = probe_audio_channels(video)

    output_path = args.output or video.with_suffix("").with_name(video.stem + ".transcript.json")
    video_duration = probe_duration(video)
    progress = ProgressReporter()
    progress.emit("prepare", "初始化", 1.0, stage_pct=20.0, detail="读取视频信息")
    asr_options = build_asr_options(args)
    vad_options = build_vad_options(args)
    decode_summary, vad_summary = describe_asr_options(asr_options, vad_options)
    print(f"▶ Video:     {video}")
    print(f"▶ Duration:  {fmt_duration(video_duration)}")
    print(f"▶ Model:     {args.model} · language={args.language}")
    print(f"▶ Speaker mode: {args.speaker_mode}")
    print(f"▶ Audio path: {describe_audio_strategy(audio_channels, args.speaker_mode)}")
    print(f"▶ Decode:    {decode_summary}")
    print(f"▶ VAD:       {vad_summary}")
    if is_chinese_language(args.language):
        script_mode = "简体中文"
        if args.force_simplified and SIMPLIFIED_CONVERTER is None:
            script_mode += "（当前靠提示词约束；安装 OpenCC 后可强制转换）"
        elif args.force_simplified:
            script_mode += "（OpenCC 强制转换）"
        else:
            script_mode = "保留模型原始中文字形"
        print(f"▶ Script:    {script_mode}")
    if args.num_speakers:
        print(f"▶ Speakers:  {args.num_speakers} (fixed)")
    print(f"▶ Output:    {output_path}")
    print()

    # Import heavy deps only now (so --help is fast).
    print("⏳ Loading whisperx…")
    progress.emit("prepare", "初始化", 2.5, stage_pct=55.0, detail="加载 WhisperX 和 Torch")
    import whisperx  # noqa: E402
    import torch  # noqa: E402

    # If we've already pre-downloaded the model (e.g. via ModelScope), use the local
    # directory directly and skip the huggingface_hub fetch entirely.
    if not Path(args.model).exists():
        progress.emit("prepare", "初始化", 3.2, stage_pct=75.0, detail="检查本地语音模型缓存")
        local_model = resolve_local_model_path(skill_dir, args.model)
        if local_model is None:
            local_model = maybe_download_modelscope_mirror(skill_dir, args.model)
        if local_model is not None:
            print(f"   → using local model at {local_model}")
            args.model = str(local_model)
            progress.emit("prepare", "初始化", 4.0, stage_pct=100.0, detail="已找到本地语音模型缓存")

    # macOS: faster-whisper/CTranslate2 is CPU-only; pyannote can use MPS for a speedup.
    transcribe_device = "cpu"
    compute_type = "int8"
    diarize_device = "mps" if torch.backends.mps.is_available() else "cpu"
    detected_lang = args.language
    payload_meta: dict = {
        "speaker_mode": args.speaker_mode,
        "force_simplified": bool(args.force_simplified),
        "asr_config": {
            "batch_size": int(args.batch_size),
            "beam_size": int(args.beam_size),
            "best_of": int(args.best_of),
            "patience": float(args.patience),
            "repetition_penalty": float(args.repetition_penalty),
            "no_repeat_ngram_size": int(args.no_repeat_ngram_size),
            "temperature_schedule": asr_options["temperatures"],
            "compression_ratio_threshold": float(args.compression_ratio_threshold),
            "log_prob_threshold": float(args.log_prob_threshold),
            "no_speech_threshold": float(args.no_speech_threshold),
            "condition_on_previous_text": bool(args.condition_on_previous_text),
            "vad_chunk_size": int(args.vad_chunk_size),
            "vad_onset": float(args.vad_onset),
            "vad_offset": float(args.vad_offset),
            "initial_prompt": asr_options.get("initial_prompt") or "",
            "hotwords": asr_options.get("hotwords") or "",
        },
    }

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmpd:
        if args.speaker_mode == "stereo_channels":
            if audio_channels < 2:
                print("✗ stereo_channels mode needs at least 2 audio channels", file=sys.stderr)
                return 1
            if args.num_speakers and args.num_speakers != 2:
                print("   ⚠ stereo_channels mode ignores num_speakers != 2; using fixed left/right speakers")
            if audio_channels > 2:
                print(f"   ⚠ input has {audio_channels} channels; using channel 0 and 1 as the two speakers")

            left_wav = Path(tmpd) / "audio_left.wav"
            right_wav = Path(tmpd) / "audio_right.wav"
            print("⏳ Extracting stereo channels (left/right)…")
            progress.emit("extract", "提取音频", 5.0, stage_pct=5.0, detail="拆分左右声道")
            extract_audio_channel(video, 0, left_wav)
            progress.emit("extract", "提取音频", 8.0, stage_pct=45.0, detail="左声道提取完成")
            extract_audio_channel(video, 1, right_wav)
            progress.emit("extract", "提取音频", 12.0, stage_pct=100.0, detail="右声道提取完成")

            print(f"⏳ Transcribing with whisper-{args.model} on {transcribe_device}… (this is the slow part)")
            progress.emit("load_model", "加载模型", 13.0, stage_pct=20.0, detail="加载语音识别模型")
            asr_model = whisperx.load_model(
                args.model,
                device=transcribe_device,
                compute_type=compute_type,
                asr_options=asr_options,
                vad_options=vad_options,
                language=None if args.language == "auto" else args.language,
            )
            progress.emit("load_model", "加载模型", 18.0, stage_pct=100.0, detail="语音识别模型已就绪")

            channel_specs = [
                ("SPEAKER_00", "left", left_wav),
                ("SPEAKER_01", "right", right_wav),
            ]
            channel_results = []
            for speaker_id, channel_name, wav_path in channel_specs:
                print(f"⏳ Transcribing {channel_name} channel as {speaker_id}…")
                stage_start = 0.0 if channel_name == "left" else 50.0
                stage_end = 50.0 if channel_name == "left" else 100.0
                channel_label = "左声道" if channel_name == "left" else "右声道"
                transcribe_heartbeat = AsrHeartbeatProgress(
                    progress,
                    "transcribe",
                    "语音转写",
                    18.0,
                    72.0,
                    stage_start=stage_start,
                    stage_end=stage_end,
                    detail_prefix=channel_label,
                    start_detail=f"{channel_label} 开始识别",
                    finish_detail=f"{channel_label} 识别完成",
                    expected_seconds=estimate_asr_runtime(video_duration / 2, args.model, transcribe_device),
                )
                audio, asr_result, channel_lang = transcribe_audio_file(
                    whisperx, asr_model, wav_path, args.language, args.batch_size,
                    asr_heartbeat=transcribe_heartbeat,
                )
                print(f"   → {channel_name}: detected language {channel_lang}, {len(asr_result['segments'])} raw segments")
                channel_results.append({
                    "speaker_id": speaker_id,
                    "channel_name": channel_name,
                    "audio": audio,
                    "asr_result": asr_result,
                    "language": channel_lang,
                })
            del asr_model
            import gc; gc.collect()

            align_cache: dict[str, tuple] = {}
            merged_segments: list[dict] = []
            langs_seen: list[str] = []
            for channel_result in channel_results:
                langs_seen.append(channel_result["language"])
                align_cb = progress.callback(
                    "align", "时间戳对齐", 72.0, 96.0,
                    stage_start=0.0 if channel_result["channel_name"] == "left" else 50.0,
                    stage_end=50.0 if channel_result["channel_name"] == "left" else 100.0,
                    detail_prefix=f"{'左' if channel_result['channel_name'] == 'left' else '右'}声道",
                )
                aligned = align_segments(
                    whisperx,
                    channel_result["audio"],
                    channel_result["asr_result"],
                    channel_result["language"],
                    transcribe_device,
                    align_cache,
                    label=f"{channel_result['channel_name']} channel",
                    progress_callback=align_cb,
                )
                aligned_segments = aligned["segments"] if isinstance(aligned, dict) else aligned
                for seg in aligned_segments:
                    seg_words = []
                    for word in seg.get("words") or []:
                        seg_words.append({
                            **word,
                            "speaker": speaker_id,
                            "channel": channel_name,
                        })
                    merged_segments.append({
                        **seg,
                        "speaker": channel_result["speaker_id"],
                        "channel": channel_result["channel_name"],
                        "words": seg_words or seg.get("words") or [],
                    })
            for align_model, _ in align_cache.values():
                del align_model
            gc.collect()

            merged_segments.sort(key=lambda seg: (float(seg["start"]), float(seg["end"]), seg.get("speaker", "")))
            progress.emit("finalize", "写入结果", 98.0, stage_pct=50.0, detail="合并左右声道时间线")
            final_result = {"segments": merged_segments}
            detected_lang = next((lang for lang in langs_seen if lang and lang != "auto"), args.language)
            payload_meta["channel_map"] = {
                "SPEAKER_00": "left",
                "SPEAKER_01": "right",
            }
        else:
            tmp_wav = Path(tmpd) / "audio.wav"
            left_wav = Path(tmpd) / "audio_left.wav"
            right_wav = Path(tmpd) / "audio_right.wav"
            print("⏳ Extracting audio (16kHz mono)…")
            mix_detail = "混合左右声道到单声道" if audio_channels >= 2 else "提取 16kHz 单声道音频"
            progress.emit("extract", "提取音频", 4.5, stage_pct=5.0, detail=mix_detail)
            extract_audio(video, tmp_wav)
            if audio_channels >= 2:
                extract_audio_channel(video, 0, left_wav)
                extract_audio_channel(video, 1, right_wav)
            progress.emit("extract", "提取音频", 10.0, stage_pct=100.0, detail="音频提取完成")

            # --- 1. Whisper transcription ------------------------------------
            print(f"⏳ Transcribing with whisper-{args.model} on {transcribe_device}… (this is the slow part)")
            progress.emit("load_model", "加载模型", 11.0, stage_pct=20.0, detail="加载语音识别模型")
            asr_model = whisperx.load_model(
                args.model,
                device=transcribe_device,
                compute_type=compute_type,
                asr_options=asr_options,
                vad_options=vad_options,
                language=None if args.language == "auto" else args.language,
            )
            progress.emit("load_model", "加载模型", 18.0, stage_pct=100.0, detail="语音识别模型已就绪")
            transcribe_heartbeat = AsrHeartbeatProgress(
                progress,
                "transcribe",
                "语音转写",
                18.0,
                72.0,
                detail_prefix="语音识别进度",
                start_detail="语音识别已开始，正在切分语音块",
                finish_detail="语音识别完成",
                expected_seconds=estimate_asr_runtime(video_duration, args.model, transcribe_device),
            )
            audio, asr_result, detected_lang = transcribe_audio_file(
                whisperx, asr_model, tmp_wav, args.language, args.batch_size,
                asr_heartbeat=transcribe_heartbeat,
            )
            print(f"   → detected language: {detected_lang}, {len(asr_result['segments'])} raw segments")

            # Free up RAM before loading alignment model
            del asr_model
            import gc; gc.collect()

            # --- 2. Word-level alignment -------------------------------------
            aligned = align_segments(
                whisperx, audio, asr_result, detected_lang, transcribe_device, {},
                progress_callback=progress.callback(
                    "align", "时间戳对齐", 72.0, 86.0,
                    detail_prefix="对齐进度",
                ),
            )

            # --- 3. Speaker diarization --------------------------------------
            # Cache the post-Whisper result so if diarization fails we can retry
            # without redoing the 20+ minute Whisper pass.
            cache_path = video.with_name(video.stem + ".whisper-cache.json")
            try:
                cache_path.write_text(json.dumps({
                    "language": detected_lang,
                    "duration": round(float(video_duration), 3),
                    "model": args.model,
                    "force_simplified": bool(args.force_simplified),
                    "segments": aligned["segments"] if "segments" in aligned else aligned,
                }, ensure_ascii=False, default=str))
                print(f"   → cached Whisper output to {cache_path.name}")
            except Exception as e:
                print(f"   ⚠ couldn't cache Whisper output: {e}")

            print(f"⏳ Running speaker diarization on {diarize_device}…")
            progress.emit("diarize", "说话人分离", 86.0, stage_pct=5.0, detail=f"加载说话人分离模型（{diarize_device}）")
            from whisperx.diarize import DiarizationPipeline, assign_word_speakers
            try:
                # whisperx/pyannote versions differ on the auth kwarg name — try both.
                try:
                    diarize_model = DiarizationPipeline(
                        use_auth_token=hf_token, device=diarize_device,
                    )
                except TypeError:
                    diarize_model = DiarizationPipeline(
                        token=hf_token, device=diarize_device,
                    )
                diarize_kwargs = {}
                if args.num_speakers:
                    diarize_kwargs["num_speakers"] = args.num_speakers
                else:
                    if args.min_speakers:
                        diarize_kwargs["min_speakers"] = args.min_speakers
                    if args.max_speakers:
                        diarize_kwargs["max_speakers"] = args.max_speakers
                    if not args.min_speakers and not args.max_speakers and audio_channels >= 2:
                        diarize_kwargs["num_speakers"] = 2
                        print("   → stereo source detected; defaulting diarization to 2 speakers")
                diarize_segments = diarize_model(
                    str(tmp_wav),
                    progress_callback=progress.callback(
                        "diarize", "说话人分离", 86.0, 96.0,
                        detail_prefix="声纹分析",
                    ),
                    **diarize_kwargs,
                )
                final_result = assign_word_speakers(diarize_segments, aligned)
            except Exception as e:
                print(f"   ⚠ diarization failed ({e}); saving transcript without speaker labels — you can relabel in the editor")
                final_result = aligned if isinstance(aligned, dict) and "segments" in aligned else {"segments": aligned}
                for seg in final_result["segments"]:
                    seg["speaker"] = "SPEAKER_00"
                progress.emit("diarize", "说话人分离", 96.0, stage_pct=100.0, detail="说话人分离失败，已退回单说话人结果")

            if audio_channels >= 2 and len(final_result.get("segments", [])) > 0:
                try:
                    energy_result, energy_stats = assign_speakers_from_stereo_energy(final_result, left_wav, right_wav)
                    distinct_speakers = {
                        seg.get("speaker", "UNKNOWN")
                        for seg in energy_result["segments"]
                        if (seg.get("text") or "").strip()
                    }
                    if len(distinct_speakers) >= 2 or len({k for k, v in energy_stats["speaker_counts"].items() if v > 0}) >= 2:
                        final_result = energy_result
                        payload_meta["speaker_assignment"] = "stereo_word_energy_refine"
                        progress.emit("diarize", "说话人分离", 97.0, stage_pct=100.0, detail="已结合左右声道修正说话人")
                        print(
                            "   → refined speakers with stereo energy:"
                            f" left={energy_stats['speaker_counts']['SPEAKER_00']},"
                            f" right={energy_stats['speaker_counts']['SPEAKER_01']},"
                            f" confident_words={energy_stats['confident_words']}/{energy_stats['total_words']}"
                        )
                    else:
                        print("   ⚠ stereo energy refine did not find a stable two-speaker split; keeping diarization result")
                except Exception as e:
                    print(f"   ⚠ stereo energy refine skipped ({e})")

    # --- Build output JSON --------------------------------------------------
    progress.emit("finalize", "写入结果", 98.0, stage_pct=70.0, detail="生成 transcript.json")
    word_rows = extract_word_rows(final_result, force_simplified=args.force_simplified)
    word_rows = collapse_repeated_word_rows(word_rows)
    word_rows = stabilize_singleton_channel_flips(word_rows)
    word_rows = repair_boundary_speaker_rows(word_rows)
    word_rows = enforce_channel_speaker_consistency(word_rows)
    out_segments = resegment_word_rows(word_rows)
    if not out_segments:
        out_segments = [{
            "id": 0,
            "start": 0.0,
            "end": round(float(video_duration), 3),
            "speaker": "UNKNOWN",
            "text": "",
            "words": [],
        }]

    speakers_seen = sorted({s["speaker"] for s in out_segments})
    payload = {
        "video_path": str(video),
        "duration": probe_duration(video),
        "language": detected_lang,
        **({"script_variant": "zh-Hans"} if args.force_simplified and is_chinese_language(detected_lang) else {}),
        "num_speakers": len(speakers_seen),
        "speakers": speakers_seen,
        "model": args.model,
        "word_level": True,
        **payload_meta,
        "segments": out_segments,
    }

    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    progress.emit("finalize", "写入结果", 100.0, stage_pct=100.0, detail=f"已保存到 {output_path.name}")

    elapsed = time.time() - t0
    print()
    print(f"✅ Done in {fmt_duration(elapsed)}")
    print(f"   {len(out_segments)} segments, {len(speakers_seen)} speakers: {', '.join(speakers_seen)}")
    print(f"   Saved to {output_path}")
    print()
    print("Next:  open ~/.claude/skills/podcast-cutter/editor/index.html")
    return 0


if __name__ == "__main__":
    sys.exit(run())
