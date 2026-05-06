from __future__ import annotations

import json
import re
from pathlib import Path


CUT_TAG = "cut"
DEFAULT_GAP_TOLERANCE = 0.05
WORD_LEFT_PAD = 0.035
WORD_RIGHT_PAD = 0.055
PAUSE_RENDER_THRESHOLD = 0.20
PAUSE_KEEP_THRESHOLD = 0.12

_STRIP_RE = re.compile(r"[\s\.,，。！？!?:：；、“”\"'`~·\-\—…·\(\)（）\[\]【】<>《》]+")
_FILLER_SOUND_RE = re.compile(r"^(?:[嗯啊呃额哦噢唔哎诶欸哈嘿嗯哼]+|uh+|um+|er+|ah+|eh+|mm+|hmm+)$", re.IGNORECASE)
_ASCII_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'\-]*$")
_FILLER_PHRASES = {
    "那个",
    "那个那个",
    "然后呢",
    "你知道",
    "怎么说呢",
    "ok",
    "okay",
}
_SENTENCE_ENDERS = {"。", "！", "!", "？", "?", "…"}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_selections(path: Path) -> dict:
    data = load_json(path)
    return normalize_selection_payload(data, source_path=path)


def merge_adjacent(
    segments: list[dict] | list[tuple[float, float]],
    gap_tolerance: float = DEFAULT_GAP_TOLERANCE,
) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    for item in sorted(segments, key=lambda s: s[0] if isinstance(s, tuple) else s["start"]):
        if isinstance(item, tuple):
            start, end = float(item[0]), float(item[1])
        else:
            start, end = float(item["start"]), float(item["end"])
        if end <= start:
            continue
        if spans and start - spans[-1][1] <= gap_tolerance:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end))
        else:
            spans.append((start, end))
    return spans


def _normalize_token(text: str) -> str:
    return _STRIP_RE.sub("", (text or "").strip()).lower()


def _expected_word_duration(word: dict) -> float:
    norm = word.get("norm") or _normalize_token(word.get("text") or "")
    if not norm:
        return 0.0
    ascii_like = bool(re.search(r"[A-Za-z0-9]", norm))
    units = max(1, len(norm))
    if ascii_like:
        return min(1.4, 0.16 + units * 0.12)
    return min(1.1, 0.12 + units * 0.18)


def _trimmed_word_end(word: dict) -> float:
    start = float(word["start"])
    end = float(word["end"])
    raw_duration = end - start
    expected = _expected_word_duration(word)
    if expected <= 0:
        return end
    if raw_duration > expected * 1.5 and raw_duration - expected > 0.18:
        return start + expected
    return end


def _word_source_paths(video: Path) -> list[Path]:
    base = video.with_name(video.stem)
    return [
        base.with_name(base.name + ".transcript.json"),
        base.with_name(base.name + ".whisper-cache.json"),
    ]


def _extract_words_from_segments(segments: list[dict], *, fallback_speaker: str = "UNKNOWN") -> list[dict]:
    words: list[dict] = []
    for seg in segments:
        seg_start = float(seg.get("start") or 0.0)
        seg_end = float(seg.get("end") or seg_start)
        seg_speaker = str(seg.get("speaker") or fallback_speaker)
        for idx, word in enumerate(seg.get("words") or []):
            raw_text = str(word.get("word") or word.get("text") or "").strip()
            if not raw_text:
                continue
            start = float(word.get("start") if word.get("start") is not None else seg_start)
            end = float(word.get("end") if word.get("end") is not None else start)
            if end <= start:
                end = min(seg_end, start + 0.05)
            words.append({
                "id": str(word.get("id") or f"{seg.get('id', 'seg')}:{idx}"),
                "text": raw_text,
                "norm": _normalize_token(raw_text),
                "start": start,
                "end": end,
                "speaker": str(word.get("speaker") or seg_speaker),
                "channel": word.get("channel") or seg.get("channel"),
            })
    words.sort(key=lambda item: (item["start"], item["end"], item["text"]))
    deduped: list[dict] = []
    seen: set[tuple[float, float, str, str]] = set()
    for word in words:
        key = (round(word["start"], 3), round(word["end"], 3), word["text"], word["speaker"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(word)
    return deduped


def load_source_words(video: Path) -> tuple[list[dict], str | None]:
    for path in _word_source_paths(video):
        if not path.exists():
            continue
        try:
            data = load_json(path)
        except Exception:
            continue
        words = _extract_words_from_segments(data.get("segments") or [])
        if words:
            return words, path.name
    return [], None


def _coerce_words_for_segment(seg: dict, video_path: Path | None) -> list[dict]:
    words = _extract_words_from_segments([seg], fallback_speaker=str(seg.get("speaker") or "UNKNOWN"))
    if words:
        return words
    if not video_path:
        return []
    all_words, _ = load_source_words(video_path)
    if not all_words:
        return []
    start = float(seg.get("start") or 0.0)
    end = float(seg.get("end") or start)
    speaker = str(seg.get("speaker") or "UNKNOWN")
    selected = []
    for idx, word in enumerate(all_words):
        midpoint = (float(word["start"]) + float(word["end"])) / 2.0
        if start - 0.02 <= midpoint <= end + 0.02:
            selected.append({
                **word,
                "id": f"{seg.get('id', 'seg')}:bw{idx}",
                "speaker": speaker,
            })
    return selected


def _looks_like_filler(words: list[dict], start_idx: int) -> int:
    max_len = min(4, len(words) - start_idx)
    for length in range(max_len, 0, -1):
        chunk = words[start_idx:start_idx + length]
        text = "".join(word["norm"] for word in chunk if word["norm"])
        if not text:
            continue
        duration = float(chunk[-1]["end"]) - float(chunk[0]["start"])
        if text in _FILLER_PHRASES and duration <= min(1.2, 0.45 + len(text) * 0.20):
            return length
        if _FILLER_SOUND_RE.match(text) and duration <= 1.2:
            return length
    return 0


def _compose_text(tokens: list[str]) -> str:
    text = ""
    for token in tokens:
        raw = str(token or "")
        if not raw:
            continue
        stripped = raw.strip()
        if not stripped:
            continue
        if not text:
            text = stripped
            continue
        if stripped in "，。！？；：,.!?;:)】）》」』":
            text += stripped
        elif _ASCII_TOKEN_RE.match(stripped) and _ASCII_TOKEN_RE.search(text[-1:]):
            text += " " + stripped
        elif _ASCII_TOKEN_RE.match(stripped) and text and text[-1].isalnum():
            text += " " + stripped
        else:
            text += stripped
    return text.strip()


def _items_match_segment(seg: dict, items: list[dict]) -> bool:
    if not items:
        return False
    seg_start = float(seg.get("start") or 0.0)
    seg_end = float(seg.get("end") or seg_start)
    if seg_end <= seg_start:
        return False
    word_items = [item for item in items if str(item.get("type") or "word") == "word"]
    relevant = word_items or items
    if not relevant:
        return False

    overlap = 0
    far_out = 0
    for item in relevant:
        start = float(item.get("start") if item.get("start") is not None else seg_start)
        end = float(item.get("end") if item.get("end") is not None else start)
        if end < start:
            end = start
        if end >= seg_start - 0.2 and start <= seg_end + 0.2:
            overlap += 1
        if start > seg_end + 2.0 or end < seg_start - 2.0:
            far_out += 1

    overlap_ratio = overlap / max(1, len(relevant))
    far_out_ratio = far_out / max(1, len(relevant))
    return overlap_ratio >= 0.55 and far_out_ratio <= 0.25


def _pause_label(duration: float) -> str:
    return f"[…{duration:.1f}s]"


def build_segment_items(seg: dict, *, video_path: Path | None = None) -> list[dict]:
    words = _coerce_words_for_segment(seg, video_path)
    if not words:
        text = str(seg.get("text") or "").strip()
        if not text:
            return []
        return [{
            "id": f"{seg.get('id', 'seg')}:legacy",
            "type": "word",
            "text": text,
            "start": float(seg.get("start") or 0.0),
            "end": float(seg.get("end") or 0.0),
            "cut": False,
            "cut_reason": "",
            "source": "legacy",
            "speaker": str(seg.get("speaker") or "UNKNOWN"),
        }]

    filler_ranges: list[tuple[int, int]] = []
    idx = 0
    while idx < len(words):
        filler_len = _looks_like_filler(words, idx)
        if filler_len:
            filler_ranges.append((idx, idx + filler_len))
            idx += filler_len
            continue
        idx += 1

    filler_indexes = {item_idx for start, end in filler_ranges for item_idx in range(start, end)}
    seg_id = seg.get("id", "seg")
    items: list[dict] = []
    previous_end = float(seg.get("start") or words[0]["start"])
    pause_idx = 0
    for word_idx, word in enumerate(words):
        start = float(word["start"])
        end = max(start, _trimmed_word_end(word))
        gap = max(0.0, start - previous_end)
        if gap >= PAUSE_RENDER_THRESHOLD:
            items.append({
                "id": f"{seg_id}:p{pause_idx}",
                "type": "pause",
                "text": _pause_label(gap),
                "start": previous_end,
                "end": start,
                "cut": True,
                "cut_reason": "pause",
                "source": "auto_pause",
                "speaker": str(seg.get("speaker") or word.get("speaker") or "UNKNOWN"),
            })
            pause_idx += 1
        items.append({
            "id": f"{seg_id}:w{word_idx}",
            "type": "word",
            "text": str(word["text"]).strip(),
            "start": start,
            "end": end,
            "cut": word_idx in filler_indexes,
            "cut_reason": "filler" if word_idx in filler_indexes else "",
            "source": "auto_filler" if word_idx in filler_indexes else "transcript",
            "speaker": str(word.get("speaker") or seg.get("speaker") or "UNKNOWN"),
        })
        previous_end = max(previous_end, end)

    trailing_gap = max(0.0, float(seg.get("end") or previous_end) - previous_end)
    if trailing_gap >= PAUSE_RENDER_THRESHOLD:
        items.append({
            "id": f"{seg_id}:p{pause_idx}",
            "type": "pause",
            "text": _pause_label(trailing_gap),
            "start": previous_end,
            "end": float(seg.get("end") or previous_end),
            "cut": True,
            "cut_reason": "pause",
            "source": "auto_pause",
            "speaker": str(seg.get("speaker") or "UNKNOWN"),
        })
    return items


def render_segment_text(seg: dict, *, include_cut: bool = False, include_pause: bool = False) -> str:
    items = seg.get("items") or []
    if not items:
        return str(seg.get("text") or "").strip()
    tokens: list[str] = []
    for item in items:
        if item.get("type") == "pause":
            if include_pause and (include_cut or not item.get("cut")):
                tokens.append(str(item.get("text") or "").strip())
            continue
        if include_cut or not item.get("cut"):
            tokens.append(str(item.get("text") or "").strip())
    rendered = _compose_text(tokens)
    return rendered or str(seg.get("text") or "").strip()


def normalize_selection_payload(data: dict, *, source_path: Path | None = None) -> dict:
    segments = data.get("segments")
    if not isinstance(segments, list):
        raise ValueError("payload missing 'segments' array")

    video_path = data.get("video_path")
    video = Path(video_path).expanduser() if video_path else None
    looks_like_transcript = any("words" in (seg or {}) for seg in segments) or "language" in data or "model" in data
    has_items = any(isinstance((seg or {}).get("items"), list) for seg in segments)
    has_real_word_level = has_items or any(bool((seg or {}).get("words")) for seg in segments)

    normalized_segments = []
    for idx, seg in enumerate(segments):
        seg_id = int(seg.get("id", idx)) if str(seg.get("id", idx)).isdigit() else idx
        items = seg.get("items") if has_items else None
        if items and not _items_match_segment(seg, items):
            items = None
        if not items:
            items = build_segment_items(seg, video_path=video)
        norm_items = []
        for item_idx, item in enumerate(items):
            item_type = str(item.get("type") or "word")
            start = float(item.get("start") if item.get("start") is not None else seg.get("start", 0.0))
            end = float(item.get("end") if item.get("end") is not None else start)
            if end < start:
                end = start
            norm_items.append({
                "id": str(item.get("id") or f"{seg_id}:{item_type[0]}{item_idx}"),
                "type": item_type,
                "text": str(item.get("text") or "").strip(),
                "start": round(start, 3),
                "end": round(end, 3),
                "cut": bool(item.get("cut", False)),
                "cut_reason": str(item.get("cut_reason") or ""),
                "source": str(item.get("source") or ("transcript" if item_type == "word" else "auto_pause")),
                "speaker": str(item.get("speaker") or seg.get("speaker") or "UNKNOWN"),
            })
        start = float(seg.get("start") if seg.get("start") is not None else (norm_items[0]["start"] if norm_items else 0.0))
        end = float(seg.get("end") if seg.get("end") is not None else (norm_items[-1]["end"] if norm_items else start))
        normalized_segments.append({
            "id": seg_id,
            "start": round(start, 3),
            "end": round(end, 3),
            "speaker": str(seg.get("speaker") or "UNKNOWN"),
            "text": str(seg.get("text") or render_segment_text({"items": norm_items})).strip(),
            "tags": [str(tag) for tag in (seg.get("tags") or [])],
            "items": norm_items,
        })

    speaker_names = data.get("speaker_names") or {}
    normalized = {
        "schema_version": 2,
        "video_path": str(video) if video else str(data.get("video_path") or ""),
        "duration": float(data.get("duration") or max((seg["end"] for seg in normalized_segments), default=0.0)),
        "language": str(data.get("language") or "zh"),
        "num_speakers": int(data.get("num_speakers") or len({seg["speaker"] for seg in normalized_segments}) or 1),
        "speakers": data.get("speakers") or sorted({seg["speaker"] for seg in normalized_segments}),
        "model": str(data.get("model") or ""),
        "speaker_names": {str(k): str(v) for k, v in speaker_names.items()},
        "segments": normalized_segments,
        "analysis": data.get("analysis") or {},
        "supports_word_editing": has_real_word_level,
        "source_kind": "transcript" if has_real_word_level and looks_like_transcript else ("legacy_transcript" if looks_like_transcript else "selections"),
    }
    if "channel_map" in data:
        normalized["channel_map"] = data.get("channel_map") or {}
    if source_path is not None:
        normalized["source_path"] = str(source_path)
    return normalized


def is_kept(seg: dict) -> bool:
    if CUT_TAG in (seg.get("tags") or []):
        return False
    items = seg.get("items") or []
    if not items:
        return True
    return any((item.get("end", 0) > item.get("start", 0)) and not item.get("cut") for item in items)


def build_llm_text_view(selections: dict) -> tuple[str, dict]:
    lines: list[str] = []
    item_lookup: dict[str, dict] = {}
    for seg in selections.get("segments") or []:
        item_refs = []
        for item in seg.get("items") or []:
            item_lookup[str(item["id"])] = item
            if item.get("cut"):
                continue
            if item.get("type") == "pause":
                continue
            item_refs.append(str(item["id"]))
        rendered = render_segment_text(seg, include_cut=False, include_pause=False)
        if not rendered:
            continue
        lines.append(f"[SEG {seg['id']}] ({seg['speaker']}) {rendered}")
        lines.append(f"ITEM_IDS: {' '.join(item_refs)}")
    return "\n".join(lines), item_lookup


def extract_json_object(text: str) -> dict:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        return json.loads(raw[start:end + 1])
    raise ValueError("LLM response does not contain valid JSON")


def apply_analysis_patch(selections: dict, patch: dict) -> dict:
    updated = json.loads(json.dumps(selections, ensure_ascii=False))
    by_segment = {int(seg["id"]): seg for seg in updated.get("segments") or []}
    for patch_seg in patch.get("segments") or []:
        try:
            seg_id = int(patch_seg.get("id"))
        except Exception:
            continue
        if seg_id not in by_segment:
            continue
        target = by_segment[seg_id]
        if "tags" in patch_seg:
            target["tags"] = [str(tag) for tag in (patch_seg.get("tags") or [])]
        item_map = {str(item["id"]): item for item in target.get("items") or []}
        for patch_item in patch_seg.get("items") or []:
            item_id = str(patch_item.get("id") or "")
            if item_id not in item_map:
                continue
            target_item = item_map[item_id]
            if "cut" in patch_item:
                target_item["cut"] = bool(patch_item.get("cut"))
            target_item["cut_reason"] = str(patch_item.get("cut_reason") or ("llm_delete" if target_item.get("cut") else ""))
            target_item["source"] = "llm" if target_item.get("cut") else target_item.get("source") or "llm"
    updated["analysis"] = patch.get("summary") or {}
    return normalize_selection_payload(updated)


def _item_kept_for_export(item: dict, *, remove_breaths: bool) -> bool:
    cut = bool(item.get("cut"))
    if not cut:
        return True
    if remove_breaths:
        return False
    source = str(item.get("source") or "")
    reason = str(item.get("cut_reason") or "")
    return source in {"auto_pause", "auto_filler"} or reason in {"pause", "filler"}


def _spans_from_items(segments: list[dict], *, remove_breaths: bool) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    for seg in segments:
        if CUT_TAG in (seg.get("tags") or []):
            continue
        items = seg.get("items") or []
        if not items:
            spans.append((float(seg["start"]), float(seg["end"])))
            continue
        for item in items:
            if not _item_kept_for_export(item, remove_breaths=remove_breaths):
                continue
            start = float(item.get("start") or 0.0)
            end = float(item.get("end") or start)
            if end <= start:
                continue
            if item.get("type") == "word":
                left = WORD_LEFT_PAD
                right = 0.12 if str(item.get("text") or "") in _SENTENCE_ENDERS else WORD_RIGHT_PAD
                start = max(float(seg["start"]), start - left)
                end = min(float(seg["end"]), end + right)
            if spans and start - spans[-1][1] <= 0.08:
                spans[-1] = (spans[-1][0], max(spans[-1][1], end))
            else:
                spans.append((start, end))
    return merge_adjacent(spans, gap_tolerance=0.06)


def build_export_spans(
    video: Path,
    selections: dict,
    *,
    remove_breaths: bool = True,
    gap_tolerance: float = DEFAULT_GAP_TOLERANCE,
) -> tuple[list[tuple[float, float]], dict]:
    normalized = normalize_selection_payload(selections)
    stats = {
        "kept_segments": 0,
        "windows": 0,
        "words_source": None,
        "selected_words": 0,
        "dropped_filler_words": 0,
        "breathless": False,
        "remove_breaths": remove_breaths,
    }

    if any(seg.get("items") for seg in normalized.get("segments") or []):
        spans = _spans_from_items(normalized["segments"], remove_breaths=remove_breaths)
        stats["kept_segments"] = sum(1 for seg in normalized["segments"] if is_kept(seg))
        stats["windows"] = len(spans)
        stats["selected_words"] = sum(1 for seg in normalized["segments"] for item in (seg.get("items") or []) if item.get("type") == "word" and not item.get("cut"))
        stats["dropped_filler_words"] = sum(1 for seg in normalized["segments"] for item in (seg.get("items") or []) if item.get("type") == "word" and item.get("cut_reason") == "filler")
        stats["breathless"] = any(
            item.get("type") in {"word", "pause"} and item.get("cut")
            for seg in normalized["segments"]
            for item in (seg.get("items") or [])
        )
        return spans, stats

    kept_segments = [seg for seg in normalized.get("segments", []) if is_kept(seg)]
    merged_windows = merge_adjacent(kept_segments, gap_tolerance=gap_tolerance)
    stats["kept_segments"] = len(kept_segments)
    stats["windows"] = len(merged_windows)
    return merged_windows, stats
