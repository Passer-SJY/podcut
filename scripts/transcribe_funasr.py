#!/usr/bin/env python3
"""
Experimental FunASR transcription backend for PodCut.

Current goal:
  - better Chinese ASR than WhisperX on two-person dialogue
  - preserve the existing transcript/selections JSON contract
  - keep the stable WhisperX path untouched
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

from transcribe import (
    AsrHeartbeatProgress,
    ProgressReporter,
    apply_hf_network_defaults,
    assign_speakers_from_stereo_energy,
    collapse_repeated_word_rows,
    enforce_channel_speaker_consistency,
    ensure_ffmpeg,
    extract_audio,
    extract_audio_channel,
    fmt_duration,
    is_chinese_language,
    load_env,
    prepare_runtime_dirs,
    probe_audio_channels,
    probe_duration,
    repair_boundary_speaker_rows,
    resegment_word_rows,
    stabilize_singleton_channel_flips,
    to_simplified_text,
)

FUNASR_DEFAULT_MODEL_ZH = "paraformer-zh"
FUNASR_DEFAULT_MODEL_EN = "paraformer-en"
FUNASR_DEFAULT_VAD_MODEL = "fsmn-vad"
FUNASR_DEFAULT_PUNC_MODEL_ZH = "ct-punc-c"
FUNASR_DEFAULT_PUNC_MODEL_EN = "ct-punc"
FUNASR_DEFAULT_SPK_MODEL = "cam++"
PUNCTUATION_CHARS = "，。！？；：,.!?;:、（）()[]【】<>《》“”\"'‘’"


def preferred_torch_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_funasr_model(model: str, language: str) -> str:
    requested = str(model or "").strip()
    if requested and requested not in {"large-v3", "medium", "small"}:
        return requested
    if str(language or "").strip().lower() == "en":
        return FUNASR_DEFAULT_MODEL_EN
    return FUNASR_DEFAULT_MODEL_ZH


def resolve_funasr_punc_model(language: str) -> str:
    if str(language or "").strip().lower() == "en":
        return FUNASR_DEFAULT_PUNC_MODEL_EN
    return FUNASR_DEFAULT_PUNC_MODEL_ZH


def estimate_funasr_runtime(audio_duration: float, model_name: str, device: str) -> float:
    model_name = str(model_name or "").lower()
    if "paraformer" in model_name:
        factor = 0.16
    elif "sensevoice" in model_name:
        factor = 0.10
    else:
        factor = 0.18
    if device != "cpu":
        factor *= 0.7
    return max(25.0, min(audio_duration * factor, 30.0 * 60.0))


def build_segment_text(tokens: list[str]) -> str:
    text = ""
    prev_ascii = False
    for token in tokens:
        piece = str(token or "").strip()
        if not piece:
            continue
        ascii_token = bool(re.fullmatch(r"[A-Za-z0-9]+", piece))
        if not text:
            text = piece
            prev_ascii = ascii_token
            continue
        if piece in "，。！？；：,.!?;:)】）》」』":
            text += piece
        elif ascii_token and prev_ascii:
            text += " " + piece
        else:
            text += piece
        prev_ascii = ascii_token
    return text.strip()


def strip_sentence_punctuation(text: str) -> list[str]:
    return [char for char in str(text or "").strip() if char and not char.isspace() and char not in PUNCTUATION_CHARS]


def bucket_chars_to_timestamps(chars: list[str], count: int) -> list[str]:
    if count <= 0:
        return []
    if not chars:
        return ["" for _ in range(count)]
    if count == 1:
        return ["".join(chars)]
    if count >= len(chars):
        padded = chars[:]
        while len(padded) < count:
            padded.append("")
        return padded

    out: list[str] = []
    total = len(chars)
    cursor = 0
    for idx in range(count):
        next_cursor = round(total * (idx + 1) / count)
        if next_cursor <= cursor:
            next_cursor = min(total, cursor + 1)
        out.append("".join(chars[cursor:next_cursor]))
        cursor = next_cursor
    return out


def tokenize_sentence_for_timestamps(raw_text: str, display_text: str, timestamp_count: int) -> list[str]:
    if timestamp_count <= 0:
        return []
    raw = str(raw_text or "").strip()
    if raw:
        parts = [part for part in raw.split() if part]
        if len(parts) == timestamp_count:
            return parts
        compact_parts = [part for part in parts if part not in PUNCTUATION_CHARS]
        if len(compact_parts) == timestamp_count:
            return compact_parts

    chars = strip_sentence_punctuation(display_text)
    if len(chars) == timestamp_count:
        return chars

    buckets = bucket_chars_to_timestamps(chars, timestamp_count)
    if any(bucket.strip() for bucket in buckets):
        return buckets

    text = str(display_text or raw).strip()
    if timestamp_count == 1:
        return [text]
    return [text] + ["" for _ in range(timestamp_count - 1)]


def merge_ascii_words(words: list[dict]) -> list[dict]:
    if len(words) < 2:
        return words

    merged: list[dict] = [dict(words[0])]
    for word in words[1:]:
        current = dict(word)
        prev = merged[-1]
        prev_text = str(prev.get("text") or "")
        cur_text = str(current.get("text") or "")
        gap = float(current.get("start") or 0.0) - float(prev.get("end") or 0.0)
        if (
            re.fullmatch(r"[A-Za-z0-9]+", prev_text)
            and re.fullmatch(r"[A-Za-z0-9]+", cur_text)
            and gap <= 0.25
        ):
            prev["text"] = prev_text + cur_text
            prev["end"] = current.get("end", prev.get("end"))
            continue
        merged.append(current)
    return merged


def normalize_timestamp_pair(pair) -> tuple[float, float] | None:
    if not isinstance(pair, (list, tuple)) or len(pair) < 2:
        return None
    try:
        start_ms = float(pair[0])
        end_ms = float(pair[1])
    except (TypeError, ValueError):
        return None
    start = round(start_ms / 1000.0, 3)
    end = round(end_ms / 1000.0, 3)
    if end <= start:
        end = round(start + 0.05, 3)
    return start, end


def speaker_label_map(sentence_info: list[dict]) -> dict[str, str]:
    raw_ids: list[str] = []
    for item in sentence_info:
        if item.get("spk") is None:
            continue
        raw_ids.append(str(item.get("spk")))

    def sort_key(value: str):
        if value.isdigit():
            return (0, int(value))
        return (1, value)

    return {raw_id: f"SPEAKER_{idx:02d}" for idx, raw_id in enumerate(sorted(set(raw_ids), key=sort_key))}


def build_words_for_sentence(item: dict, speaker: str, *, force_simplified: bool) -> list[dict]:
    timestamps = [normalize_timestamp_pair(ts) for ts in (item.get("timestamp") or [])]
    timestamps = [ts for ts in timestamps if ts is not None]
    if not timestamps:
        text = to_simplified_text(item.get("raw_text") or item.get("text") or "", force=force_simplified)
        if not text:
            return []
        start = round(float(item.get("start", 0)) / 1000.0, 3)
        end = round(float(item.get("end", start * 1000 + 50)) / 1000.0, 3)
        if end <= start:
            end = round(start + 0.05, 3)
        return [{
            "text": text,
            "start": start,
            "end": end,
            "speaker": speaker,
        }]

    display_text = to_simplified_text(item.get("text") or item.get("raw_text") or "", force=force_simplified)
    raw_text = to_simplified_text(item.get("raw_text") or "", force=force_simplified)
    tokens = tokenize_sentence_for_timestamps(raw_text, display_text, len(timestamps))
    if len(tokens) != len(timestamps):
        tokens = bucket_chars_to_timestamps(strip_sentence_punctuation(display_text), len(timestamps))
    words: list[dict] = []
    for token, ts in zip(tokens, timestamps):
        if not ts:
            continue
        start, end = ts
        token_text = to_simplified_text(token, force=force_simplified)
        if not token_text:
            continue
        words.append({
            "text": token_text,
            "start": start,
            "end": end,
            "speaker": speaker,
        })
    return merge_ascii_words(words)


def normalize_funasr_result(result_payload: dict, *, force_simplified: bool) -> dict:
    sentence_info = list(result_payload.get("sentence_info") or [])
    segments: list[dict] = []
    spk_map = speaker_label_map(sentence_info)

    if sentence_info:
        for idx, item in enumerate(sentence_info):
            speaker = spk_map.get(str(item.get("spk")), "SPEAKER_00")
            words = build_words_for_sentence(item, speaker, force_simplified=force_simplified)
            text = to_simplified_text(item.get("text") or item.get("raw_text") or "", force=force_simplified)
            start = round(float(item.get("start", 0)) / 1000.0, 3)
            end = round(float(item.get("end", 0)) / 1000.0, 3)
            if words:
                start = min(start or words[0]["start"], words[0]["start"])
                end = max(end or words[-1]["end"], words[-1]["end"])
                text = build_segment_text([word["text"] for word in words])
            if not text and not words:
                continue
            if end <= start:
                end = round(start + 0.05, 3)
            segments.append({
                "id": idx,
                "start": start,
                "end": end,
                "speaker": speaker,
                "text": text,
                "words": [
                    {
                        "id": f"{idx}:w{word_idx}",
                        "text": word["text"],
                        "start": round(float(word["start"]), 3),
                        "end": round(float(word["end"]), 3),
                        "speaker": speaker,
                    }
                    for word_idx, word in enumerate(words)
                ],
            })
    else:
        text = to_simplified_text(result_payload.get("text") or "", force=force_simplified)
        words = build_words_for_sentence(result_payload, "SPEAKER_00", force_simplified=force_simplified)
        if words:
            start = words[0]["start"]
            end = words[-1]["end"]
            text = build_segment_text([word["text"] for word in words])
        else:
            start = 0.0
            end = 0.0
        if text or words:
            segments.append({
                "id": 0,
                "start": start,
                "end": max(end, start + 0.05 if text else end),
                "speaker": "SPEAKER_00",
                "text": text,
                "words": [
                    {
                        "id": f"0:w{word_idx}",
                        "text": word["text"],
                        "start": round(float(word["start"]), 3),
                        "end": round(float(word["end"]), 3),
                        "speaker": "SPEAKER_00",
                    }
                    for word_idx, word in enumerate(words)
                ],
            })

    return {"segments": segments}


def load_funasr_model(args: argparse.Namespace, *, enable_speaker: bool, device: str):
    from funasr import AutoModel

    model_name = resolve_funasr_model(args.model, args.language)
    punc_model = resolve_funasr_punc_model(args.language)
    kwargs = {
        "model": model_name,
        "vad_model": FUNASR_DEFAULT_VAD_MODEL,
        "punc_model": punc_model,
        "device": device,
        "disable_pbar": True,
        "ncpu": max(os.cpu_count() or 4, 1),
    }
    if enable_speaker:
        kwargs["spk_model"] = FUNASR_DEFAULT_SPK_MODEL
        kwargs["spk_mode"] = "punc_segment"
    return AutoModel(**kwargs), model_name, punc_model


def run_funasr_generate(model, wav_path: Path, *, heartbeat: AsrHeartbeatProgress | None, cfg: dict) -> dict:
    if heartbeat is not None:
        heartbeat.start()
    try:
        results = model.generate(input=str(wav_path), **cfg)
    except Exception:
        if heartbeat is not None:
            heartbeat.abort()
        raise
    if heartbeat is not None:
        heartbeat.finish()
    if isinstance(results, list) and results:
        return dict(results[0])
    if isinstance(results, dict):
        return results
    return {"text": "", "timestamp": []}


def merge_channel_segments(channel_segments: list[dict]) -> dict:
    merged = sorted(channel_segments, key=lambda seg: (float(seg["start"]), float(seg["end"]), str(seg.get("speaker") or "")))
    return {"segments": merged}


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path, help="Path to input video")
    ap.add_argument("--num-speakers", type=int, default=None)
    ap.add_argument("--language", default="zh")
    ap.add_argument("--model", default=FUNASR_DEFAULT_MODEL_ZH,
                    help="FunASR model alias. Recommended: paraformer-zh")
    ap.add_argument("--speaker-mode", default="mixdown_diarize", choices=["mixdown_diarize", "stereo_channels"])
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--force-simplified", dest="force_simplified", action="store_true")
    ap.add_argument("--no-force-simplified", dest="force_simplified", action="store_false")
    ap.set_defaults(force_simplified=True)
    args = ap.parse_args(argv)

    video = args.video.resolve()
    if not video.exists():
        print(f"✗ video not found: {video}", file=sys.stderr)
        return 1

    skill_dir = Path(__file__).resolve().parent.parent
    prepare_runtime_dirs(skill_dir)
    load_env(skill_dir / ".env")
    apply_hf_network_defaults()

    ensure_ffmpeg()
    audio_channels = probe_audio_channels(video)
    output_path = args.output or video.with_suffix("").with_name(video.stem + ".transcript.json")
    video_duration = probe_duration(video)
    progress = ProgressReporter()
    progress.emit("prepare", "初始化", 1.0, stage_pct=20.0, detail="读取视频信息")

    import torch

    device = preferred_torch_device()
    model_name = resolve_funasr_model(args.model, args.language)
    print(f"▶ Video:     {video}")
    print(f"▶ Duration:  {fmt_duration(video_duration)}")
    print(f"▶ Backend:   FunASR Paraformer")
    print(f"▶ Model:     {model_name} · language={args.language}")
    print(f"▶ Speaker mode: {args.speaker_mode}")
    print(f"▶ Device:    {device}")
    if is_chinese_language(args.language):
        print(f"▶ Script:    {'简体中文（OpenCC 强制转换）' if args.force_simplified else '保留模型原始中文字形'}")
    if args.num_speakers:
        print(f"▶ Speakers:  {args.num_speakers} (hint)")
    print(f"▶ Output:    {output_path}")
    print()

    detected_lang = args.language if args.language != "auto" else "zh"
    payload_meta: dict = {
        "speaker_mode": args.speaker_mode,
        "force_simplified": bool(args.force_simplified),
        "asr_backend": "funasr_paraformer",
        "asr_config": {
            "model": model_name,
            "vad_model": FUNASR_DEFAULT_VAD_MODEL,
            "punc_model": resolve_funasr_punc_model(detected_lang),
            "spk_model": FUNASR_DEFAULT_SPK_MODEL if args.speaker_mode == "mixdown_diarize" else "",
            "device": device,
        },
    }

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        left_wav = tmp_dir / "audio_left.wav"
        right_wav = tmp_dir / "audio_right.wav"

        if args.speaker_mode == "stereo_channels":
            if audio_channels < 2:
                print("✗ stereo_channels mode needs at least 2 audio channels", file=sys.stderr)
                return 1
            progress.emit("extract", "提取音频", 4.5, stage_pct=5.0, detail="拆分左右声道")
            extract_audio_channel(video, 0, left_wav)
            progress.emit("extract", "提取音频", 8.0, stage_pct=45.0, detail="左声道提取完成")
            extract_audio_channel(video, 1, right_wav)
            progress.emit("extract", "提取音频", 10.0, stage_pct=100.0, detail="右声道提取完成")

            print("⏳ Loading FunASR model…")
            progress.emit("load_model", "加载模型", 12.0, stage_pct=20.0, detail="加载 FunASR 模型")
            model, model_name, punc_model = load_funasr_model(args, enable_speaker=False, device=device)
            payload_meta["asr_config"]["model"] = model_name
            payload_meta["asr_config"]["punc_model"] = punc_model
            progress.emit("load_model", "加载模型", 18.0, stage_pct=100.0, detail="FunASR 模型已就绪")

            merged_segments: list[dict] = []
            channel_specs = [
                ("SPEAKER_00", "left", left_wav),
                ("SPEAKER_01", "right", right_wav),
            ]
            for speaker_id, channel_name, wav_path in channel_specs:
                print(f"⏳ Transcribing {channel_name} channel with FunASR…")
                stage_start = 0.0 if channel_name == "left" else 50.0
                stage_end = 50.0 if channel_name == "left" else 100.0
                heartbeat = AsrHeartbeatProgress(
                    progress,
                    "transcribe",
                    "语音转写",
                    18.0,
                    82.0,
                    stage_start=stage_start,
                    stage_end=stage_end,
                    detail_prefix=f"{'左' if channel_name == 'left' else '右'}声道识别进度",
                    start_detail=f"{'左' if channel_name == 'left' else '右'}声道开始识别",
                    finish_detail=f"{'左' if channel_name == 'left' else '右'}声道识别完成",
                    expected_seconds=estimate_funasr_runtime(video_duration / 2, model_name, device),
                )
                result_payload = run_funasr_generate(
                    model,
                    wav_path,
                    heartbeat=heartbeat,
                    cfg={
                        "sentence_timestamp": True,
                        "return_raw_text": True,
                    },
                )
                normalized = normalize_funasr_result(result_payload, force_simplified=args.force_simplified)
                for seg in normalized["segments"]:
                    seg["speaker"] = speaker_id
                    seg["channel"] = channel_name
                    for word in seg.get("words") or []:
                        word["speaker"] = speaker_id
                        word["channel"] = channel_name
                    merged_segments.append(seg)

            final_result = merge_channel_segments(merged_segments)
            payload_meta["channel_map"] = {
                "SPEAKER_00": "left",
                "SPEAKER_01": "right",
            }
        else:
            tmp_wav = tmp_dir / "audio.wav"
            print("⏳ Extracting audio (16kHz mono)…")
            mix_detail = "混合左右声道到单声道" if audio_channels >= 2 else "提取 16kHz 单声道音频"
            progress.emit("extract", "提取音频", 4.5, stage_pct=5.0, detail=mix_detail)
            extract_audio(video, tmp_wav)
            if audio_channels >= 2:
                extract_audio_channel(video, 0, left_wav)
                extract_audio_channel(video, 1, right_wav)
            progress.emit("extract", "提取音频", 10.0, stage_pct=100.0, detail="音频提取完成")

            print("⏳ Loading FunASR model…")
            progress.emit("load_model", "加载模型", 12.0, stage_pct=20.0, detail="加载 FunASR 模型")
            model, model_name, punc_model = load_funasr_model(args, enable_speaker=True, device=device)
            payload_meta["asr_config"]["model"] = model_name
            payload_meta["asr_config"]["punc_model"] = punc_model
            progress.emit("load_model", "加载模型", 18.0, stage_pct=100.0, detail="FunASR 模型已就绪")

            heartbeat = AsrHeartbeatProgress(
                progress,
                "transcribe",
                "语音转写",
                18.0,
                82.0,
                detail_prefix="FunASR 识别进度",
                start_detail="FunASR 已开始识别",
                finish_detail="FunASR 识别完成",
                expected_seconds=estimate_funasr_runtime(video_duration, model_name, device),
            )
            result_payload = run_funasr_generate(
                model,
                tmp_wav,
                heartbeat=heartbeat,
                cfg={
                    "sentence_timestamp": True,
                    "return_raw_text": True,
                    "return_spk_res": True,
                    "preset_spk_num": args.num_speakers or (2 if audio_channels >= 2 else None),
                },
            )
            final_result = normalize_funasr_result(result_payload, force_simplified=args.force_simplified)

            if audio_channels >= 2 and len(final_result.get("segments", [])) > 0:
                progress.emit("diarize", "说话人分离", 86.0, stage_pct=20.0, detail="结合左右声道修正说话人")
                try:
                    energy_result, energy_stats = assign_speakers_from_stereo_energy(final_result, left_wav, right_wav)
                    distinct_speakers = {
                        seg.get("speaker", "UNKNOWN")
                        for seg in energy_result["segments"]
                        if (seg.get("text") or "").strip()
                    }
                    if len(distinct_speakers) >= 2 or len({k for k, v in energy_stats["speaker_counts"].items() if v > 0}) >= 2:
                        final_result = energy_result
                        payload_meta["speaker_assignment"] = "funasr_spk_plus_stereo_energy_refine"
                        print(
                            "   → refined speakers with stereo energy:"
                            f" left={energy_stats['speaker_counts']['SPEAKER_00']},"
                            f" right={energy_stats['speaker_counts']['SPEAKER_01']},"
                            f" confident_words={energy_stats['confident_words']}/{energy_stats['total_words']}"
                        )
                    else:
                        payload_meta["speaker_assignment"] = "funasr_spk_model"
                except Exception as exc:  # noqa: BLE001
                    print(f"   ⚠ stereo energy refine skipped ({exc})")
                progress.emit("diarize", "说话人分离", 96.0, stage_pct=100.0, detail="说话人修正完成")

    progress.emit("finalize", "写入结果", 98.0, stage_pct=60.0, detail="生成 transcript.json")
    word_rows = []
    fallback_order = 0
    for seg in final_result.get("segments") or []:
        seg_start = float(seg.get("start") or 0.0)
        seg_end = float(seg.get("end") or seg_start)
        seg_speaker = str(seg.get("speaker") or "SPEAKER_00")
        seg_channel = seg.get("channel")
        words = seg.get("words") or []
        if not words and (seg.get("text") or "").strip():
            words = [{
                "text": seg.get("text"),
                "start": seg_start,
                "end": seg_end,
                "speaker": seg_speaker,
                "channel": seg_channel,
            }]
        for word in words:
            text = to_simplified_text(word.get("text") or word.get("word") or "", force=args.force_simplified)
            if not text:
                continue
            start = round(float(word.get("start") if word.get("start") is not None else seg_start), 3)
            end = round(float(word.get("end") if word.get("end") is not None else seg_end), 3)
            if end <= start:
                end = round(start + 0.05, 3)
            word_rows.append({
                "id": str(word.get("id") or f"w{fallback_order}"),
                "text": text,
                "start": start,
                "end": end,
                "speaker": str(word.get("speaker") or seg_speaker),
                "channel": word.get("channel") or seg_channel,
                "order": fallback_order,
            })
            fallback_order += 1

    word_rows = collapse_repeated_word_rows(word_rows)
    word_rows = stabilize_singleton_channel_flips(word_rows)
    word_rows = repair_boundary_speaker_rows(word_rows)
    word_rows = enforce_channel_speaker_consistency(word_rows)
    out_segments = resegment_word_rows(word_rows)
    for seg in out_segments:
        seg["text"] = build_segment_text([str(word.get("text") or "").strip() for word in (seg.get("words") or []) if str(word.get("text") or "").strip()])
    if not out_segments:
        out_segments = [{
            "id": 0,
            "start": 0.0,
            "end": round(float(video_duration), 3),
            "speaker": "UNKNOWN",
            "text": "",
            "words": [],
        }]

    speakers_seen = sorted({seg["speaker"] for seg in out_segments})
    payload = {
        "video_path": str(video),
        "duration": probe_duration(video),
        "language": detected_lang,
        **({"script_variant": "zh-Hans"} if args.force_simplified and is_chinese_language(detected_lang) else {}),
        "num_speakers": len(speakers_seen),
        "speakers": speakers_seen,
        "model": model_name,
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
    return 0


if __name__ == "__main__":
    sys.exit(run())
