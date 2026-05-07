#!/usr/bin/env python3
"""
Local HTTP server + editor — turns podcast-cutter into a single-page app.

Endpoints
    GET  /                       editor HTML
    GET  /api/state              which video/transcript is loaded
    GET  /api/video              streams the current video (Range-aware)
    GET  /api/transcript         the current transcript JSON, if any
    POST /api/jobs               { type: "transcribe" | "cut" | "jianying", params: {...} }
    GET  /api/jobs/<id>          { status, progress, stdout_tail, result }
    POST /api/suggest            {speaker_weights, target_ratio, strip_fillers}
    GET  /api/download/<token>   download a finished export artifact
    POST /api/save-selections    persists the editor's selections.json next to video

Everything is localhost. No external network. No API keys.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from urllib import error as urlerror
from urllib import request as urlrequest

from config_store import load_prompt_config, save_prompt_config
from timeline_utils import (
    apply_analysis_patch,
    build_export_spans,
    build_llm_text_view,
    extract_json_object,
    load_json,
    load_selections,
    normalize_selection_payload,
    render_segment_text,
)

SKILL_DIR = Path(__file__).resolve().parent.parent
EDITOR_HTML = SKILL_DIR / "editor" / "index.html"
CACHE_DIR = SKILL_DIR / ".cache"
MPLCONFIGDIR = CACHE_DIR / "matplotlib"
TRANSCRIBE_PROGRESS_PREFIX = "__PODCUT_PROGRESS__"
CUT_PROGRESS_PREFIX = "__PODCUT_CUT_PROGRESS__"
ANALYZE_DEBUG_DIR = Path("/private/tmp/podcut-analyze")

# Where to find python for spawning subprocesses (transcribe.py, cut.py).
# Native install: lives in <skill>/.venv/bin/python.
# Docker: no venv; the Dockerfile sets PODCUT_VENV_PYTHON=/usr/local/bin/python.
# Fall back to whatever Python is already running this server.
_default_venv = SKILL_DIR / ".venv" / "bin" / "python"
VENV_PYTHON = Path(os.environ.get("PODCUT_VENV_PYTHON") or
                   (_default_venv if _default_venv.exists() else sys.executable))


def _preferred_tool_bin_paths() -> list[str]:
    """Return bin dirs that should come first on PATH for subprocesses.
    Prefer the project-local environment, then Homebrew's ffmpeg@7 on macOS."""
    paths: list[str] = []

    venv_bin = SKILL_DIR / ".venv" / "bin"
    if (venv_bin / "ffmpeg").exists():
        paths.append(str(venv_bin))

    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["brew", "--prefix", "ffmpeg@7"],
                stderr=subprocess.DEVNULL, text=True, timeout=3,
            ).strip()
            bin_dir = Path(out) / "bin"
            if (bin_dir / "ffmpeg").exists():
                paths.append(str(bin_dir))
        except (subprocess.SubprocessError, FileNotFoundError, OSError):
            pass

    return paths


def _augmented_env(extra: dict | None = None) -> dict:
    """Build a subprocess env that can find ffmpeg/ffprobe and any extra vars."""
    env = os.environ.copy()
    current_path = env.get("PATH", "")
    for bin_dir in reversed(_preferred_tool_bin_paths()):
        if not current_path.startswith(f"{bin_dir}:") and current_path != bin_dir:
            current_path = f"{bin_dir}:{current_path}" if current_path else bin_dir
    env["PATH"] = current_path
    env.setdefault("PYTHONUNBUFFERED", "1")
    if not env.get("MPLCONFIGDIR"):
        MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
        env["MPLCONFIGDIR"] = str(MPLCONFIGDIR)
    if extra:
        env.update(extra)
    return env


# ============================================================================
# Session state (single active video per server)
# ============================================================================

class State:
    def __init__(self) -> None:
        self.video_path: Path | None = None
        self.transcript_path: Path | None = None
        self.jobs: dict[str, Job] = {}
        self.downloads: dict[str, Path] = {}
        self.lock = threading.Lock()


class JobCancelled(Exception):
    pass


class Job:
    def __init__(self, job_type: str, params: dict) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.type = job_type
        self.params = params
        self.video_path = str(STATE.video_path) if STATE.video_path else None
        self.status = "pending"    # pending | running | done | error | cancelled
        self.progress = 0.0        # 0..1
        self.phase = ""
        self.phase_label = ""
        self.phase_progress = 0.0  # 0..1
        self.phase_detail = ""
        self.stdout: list[str] = []
        self.result: dict | None = None
        self.error: str | None = None
        self.started_at = time.time()
        self.cancel_event = threading.Event()
        self.cancel_requested = False
        self.worker_thread: threading.Thread | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.proc_label = ""
        self._lock = threading.Lock()

    def log(self, line: str) -> None:
        self.stdout.append(line)
        if len(self.stdout) > 200:
            self.stdout = self.stdout[-200:]

    def bind_process(self, proc: subprocess.Popen[str], label: str = "") -> None:
        with self._lock:
            self.proc = proc
            self.proc_label = label
        if self.cancel_event.is_set():
            _terminate_process_tree(proc)

    def release_process(self, proc: subprocess.Popen[str] | None = None) -> None:
        with self._lock:
            if proc is None or self.proc is proc:
                self.proc = None
                self.proc_label = ""

    def request_cancel(self) -> bool:
        with self._lock:
            if self.status not in ("pending", "running"):
                return False
            first_request = not self.cancel_requested
            self.cancel_requested = True
            self.cancel_event.set()
            self.phase = "cancel"
            self.phase_label = "正在停止"
            self.phase_detail = "正在终止当前任务，请稍候…"
            proc = self.proc
            proc_label = self.proc_label
        if first_request:
            self.log("⏹ 已请求停止当前任务")
        if proc is not None:
            if proc_label:
                self.phase_detail = f"正在终止 {proc_label}…"
            _terminate_process_tree(proc)
        return True

    def mark_cancelled(self, detail: str = "任务已停止") -> None:
        with self._lock:
            self.cancel_requested = True
            self.cancel_event.set()
            self.status = "cancelled"
            self.error = None
            self.phase = "cancelled"
            self.phase_label = "已停止"
            self.phase_progress = 1.0
            self.phase_detail = detail
            self.proc = None
            self.proc_label = ""

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "video_path": self.video_path,
            "status": self.status,
            "progress": self.progress,
            "phase": self.phase,
            "phase_label": self.phase_label,
            "phase_progress": self.phase_progress,
            "phase_detail": self.phase_detail,
            "stdout_tail": "\n".join(self.stdout[-30:]),
            "result": self.result,
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "started_at": self.started_at,
            "elapsed": int(time.time() - self.started_at),
        }


STATE = State()


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    def _kill() -> None:
        try:
            if proc.poll() is not None:
                return
            if sys.platform != "win32":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except ProcessLookupError:
                    return
                except Exception:
                    proc.terminate()
            else:
                proc.terminate()
            deadline = time.time() + 1.5
            while time.time() < deadline:
                if proc.poll() is not None:
                    return
                time.sleep(0.1)
            if proc.poll() is None:
                if sys.platform != "win32":
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        return
                else:
                    proc.kill()
        except Exception:
            return

    threading.Thread(target=_kill, daemon=True, name=f"kill-{proc.pid}").start()


def ensure_job_not_cancelled(job: Job, detail: str = "任务已停止") -> None:
    if job.cancel_event.is_set():
        raise JobCancelled(detail)


def list_jobs(*, statuses: tuple[str, ...] | None = None, limit: int | None = None) -> list[Job]:
    jobs = list(STATE.jobs.values())
    if statuses:
        allowed = set(statuses)
        jobs = [job for job in jobs if job.status in allowed]
    jobs.sort(key=lambda job: job.started_at, reverse=True)
    if limit is not None:
        return jobs[:limit]
    return jobs


def transcript_path_for(video: Path) -> Path:
    return video.with_suffix("").with_name(video.stem + ".transcript.json")


def selections_path_for(video: Path) -> Path:
    return video.with_name(video.stem + ".selections.json")


def read_transcript_payload(path: Path) -> dict:
    return normalize_selection_payload(load_json(path), source_path=path)


def read_selections_payload(path: Path) -> dict:
    return load_selections(path)


def restore_active_video(raw_path: str | None) -> bool:
    raw = (raw_path or "").strip()
    if not raw:
        return False
    try:
        path = Path(raw).expanduser().resolve()
    except OSError:
        return False
    if not path.exists() or not path.is_file():
        return False
    STATE.video_path = path
    guess = transcript_path_for(path)
    STATE.transcript_path = guess if guess.exists() else None
    return True


def restore_active_video_from_payload(body: dict | None) -> bool:
    if STATE.video_path:
        return True
    payload = body or {}
    params = payload.get("params") or {}
    selections = payload.get("selections") or {}
    candidates = [
        payload.get("video_path"),
        params.get("video_path"),
        selections.get("video_path"),
    ]
    for candidate in candidates:
        if restore_active_video(candidate):
            return True
    return False


def persist_selections(payload: dict, *, video: Path | None = None) -> tuple[Path, dict]:
    video = video or STATE.video_path
    if not video:
        raise ValueError("No video selected")
    normalized = normalize_selection_payload(payload)
    path = selections_path_for(video)
    path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2))
    return path, normalized


def load_active_edit_payload() -> dict:
    video = STATE.video_path
    if not video:
        raise ValueError("No video selected")
    sel_path = selections_path_for(video)
    if sel_path.exists():
        return read_selections_payload(sel_path)
    transcript = STATE.transcript_path or transcript_path_for(video)
    if transcript.exists():
        return read_transcript_payload(transcript)
    raise FileNotFoundError("No transcript or selections found")


def _chat_completions_url(base_url: str) -> str:
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise ValueError("LLM base_url is empty")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def resolve_llm_profile(provider: dict) -> dict:
    model = str(provider.get("model") or "").strip().lower()
    profile = {
        "context_tokens": 128_000,
        "max_output_tokens": 16_384,
        "request_max_tokens": 8_192,
        "chunk_max_segments": 18,
        "chunk_max_chars": 8_000,
        "request_timeout_seconds": 180,
    }

    if model == "deepseek-v4-flash":
        profile.update({
            "context_tokens": 128_000,
            "max_output_tokens": 16_384,
            "request_max_tokens": 8_192,
            "chunk_max_segments": 36,
            "chunk_max_chars": 18_000,
            "request_timeout_seconds": 180,
        })
    elif model == "deepseek-chat":
        profile.update({
            "context_tokens": 128_000,
            "max_output_tokens": 16_384,
            "request_max_tokens": 12_288,
            "chunk_max_segments": 48,
            "chunk_max_chars": 24_000,
            "request_timeout_seconds": 240,
        })
    elif model in {"deepseek-v4-pro", "deepseek-reasoner"}:
        profile.update({
            "context_tokens": 256_000,
            "max_output_tokens": 24_576,
            "request_max_tokens": 12_288,
            "chunk_max_segments": 40,
            "chunk_max_chars": 20_000,
            "request_timeout_seconds": 300,
        })

    def _int_override(key: str, fallback_key: str) -> None:
        raw = provider.get(key)
        if raw in (None, "", 0, "0"):
            return
        try:
            value = max(1, int(raw))
        except (TypeError, ValueError):
            return
        profile[fallback_key] = value

    _int_override("context_tokens", "context_tokens")
    _int_override("max_output_tokens", "max_output_tokens")
    _int_override("max_tokens", "request_max_tokens")
    _int_override("chunk_max_segments", "chunk_max_segments")
    _int_override("chunk_max_chars", "chunk_max_chars")
    _int_override("request_timeout_seconds", "request_timeout_seconds")

    profile["request_max_tokens"] = min(profile["request_max_tokens"], profile["max_output_tokens"])
    return profile


def provider_supports_json_mode(provider: dict) -> bool:
    model = str(provider.get("model") or "").strip().lower()
    base_url = str(provider.get("base_url") or "").strip().lower()
    return (
        model.startswith("deepseek")
        or "api.deepseek.com" in base_url
        or "api.openai.com" in base_url
    )


def resolve_chunk_request_max_tokens(profile: dict, chunk_segments: list[dict]) -> int:
    seg_count = max(1, len(chunk_segments or []))
    kept_word_count = 0
    for seg in chunk_segments or []:
        for item in (seg.get("items") or []):
            if item.get("type") == "pause" or item.get("cut"):
                continue
            kept_word_count += 1
    estimated = 1024 + seg_count * 96 + min(2048, kept_word_count * 4)
    estimated = max(2048, min(int(profile.get("request_max_tokens") or 4096), estimated))
    return min(estimated, int(profile.get("max_output_tokens") or estimated))


def call_openai_compatible_chat(provider: dict, *, system_prompt: str, user_prompt: str, content: str,
                                max_tokens: int = 4096, timeout_seconds: int = 180,
                                wait_callback=None, json_mode: bool = False,
                                cancel_event: threading.Event | None = None) -> str:
    api_key = str(provider.get("api_key") or "").strip()
    model = str(provider.get("model") or "").strip()
    base_url = str(provider.get("base_url") or "").strip()
    if not api_key or not model or not base_url:
        raise ValueError("LLM 配置不完整，请填写 base_url / api_key / model")

    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": max(512, int(max_tokens or 0)),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{user_prompt}\n\n以下是可编辑逐字稿：\n{content}"},
        ],
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urlrequest.Request(
        _chat_completions_url(base_url),
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    result: dict[str, object] = {"raw": None, "error": None}

    def _request_worker() -> None:
        try:
            with urlrequest.urlopen(req, timeout=max(30, int(timeout_seconds or 0))) as resp:
                result["raw"] = resp.read().decode("utf-8")
        except urlerror.HTTPError as exc:
            body = exc.read().decode("utf-8", "ignore")
            result["error"] = RuntimeError(f"LLM HTTP {exc.code}: {body[:400]}")
        except urlerror.URLError as exc:
            result["error"] = RuntimeError(f"LLM 请求失败: {exc.reason}")
        except Exception as exc:  # noqa: BLE001
            result["error"] = exc

    worker = threading.Thread(target=_request_worker, daemon=True)
    worker.start()
    wait_started = time.time()
    last_wait_notice = -1
    while worker.is_alive():
        worker.join(timeout=1.0)
        if cancel_event and cancel_event.is_set():
            raise JobCancelled("大模型分析已停止")
        if worker.is_alive() and wait_callback:
            elapsed = int(time.time() - wait_started)
            if elapsed != last_wait_notice and (elapsed <= 5 or elapsed % 3 == 0):
                last_wait_notice = elapsed
                try:
                    wait_callback(elapsed)
                except Exception:
                    pass

    if result["error"] is not None:
        raise result["error"]  # type: ignore[misc]
    raw = str(result.get("raw") or "")

    payload = json.loads(raw)
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError("LLM response missing choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        chunks = []
        for item in content:
            if item.get("type") == "text":
                chunks.append(item.get("text") or "")
        return "\n".join(chunks).strip()
    return str(content or "").strip()


def save_analyze_debug_response(job: Job, *, chunk_index: int, attempt: int, raw_content: str, reason: str = "") -> Path:
    ANALYZE_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    path = ANALYZE_DEBUG_DIR / f"{job.id}-chunk{chunk_index:02d}-attempt{attempt}.txt"
    prefix = f"# reason: {reason}\n\n" if reason else ""
    path.write_text(prefix + (raw_content or ""))
    return path


def split_segments_for_llm(segments: list[dict], *, max_segments: int = 18, max_chars: int = 8000) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    current: list[dict] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_chars
        if current:
            chunks.append(current)
        current = []
        current_chars = 0

    for seg in segments:
        rendered = render_segment_text(seg, include_cut=False, include_pause=False).strip()
        if not rendered:
            continue
        item_ids = [
            str(item.get("id") or "")
            for item in (seg.get("items") or [])
            if not item.get("cut") and item.get("type") != "pause"
        ]
        estimate = len(rendered) + sum(len(item_id) + 1 for item_id in item_ids) + 48
        if current and (len(current) >= max_segments or current_chars + estimate > max_chars):
            flush()
        current.append(seg)
        current_chars += estimate

    flush()
    return chunks


# ============================================================================
# Suggestion algorithm
# ============================================================================

_FILLER_RE = re.compile(r"^[嗯啊哦呃唔对好是的哈呵呀嘿噢ok\s,.，。、!?！？\-—…]*$", re.IGNORECASE)
_BACKCHANNEL_RE = re.compile(r"^(嗯+|啊+|哦+|唔+|对+|好+|行+|是+|ok(?:ay)?|收到|明白|可以|没事|然后呢)[\s,.，。、!?！？\-—…]*$", re.IGNORECASE)
_QUESTION_HINTS = ("?", "？", "吗", "么", "呢", "什么", "为什么", "怎么", "咋", "是不是", "能不能", "可不可以", "要不要")
_EMPHASIS = ["其实", "但是", "不过", "最重要", "最关键", "核心", "关键", "一句话",
             "记住", "必须", "千万", "真的", "绝对", "归根结底", "说白了", "本质"]
_ANSWER_HINTS = (
    "因为", "所以", "其实", "我觉得", "我认为", "我的意思", "简单说", "说白了",
    "核心是", "关键是", "本质上", "首先", "其次", "一方面", "另一方面", "总结一下",
)
_EMOTION_HINTS = (
    "太", "特别", "非常", "真的", "巨", "超", "兴奋", "激动", "开心", "高兴", "感动",
    "泪目", "难过", "痛苦", "崩溃", "焦虑", "害怕", "恐惧", "紧张", "压力", "委屈",
    "愤怒", "生气", "震惊", "惊讶", "离谱", "后悔", "庆幸", "失望", "绝望", "喜欢",
    "讨厌", "烦", "难受", "笑死", "哭", "好爽", "幸福", "炸了", "麻了",
)
_HOST_SETUP_HINTS = (
    "那我们", "那我", "我们再", "接下来", "然后我们", "先聊", "再说回", "回到刚才",
    "我想问", "我再问", "我先问", "想先问", "刚才提到", "你刚才提到", "展开讲讲",
)
_HOST_BRIDGE_HINTS = (
    "对", "是", "好", "行", "明白", "ok", "okey", "那", "然后", "所以",
)


def _compact_text(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _question_score(text: str, compact: str | None = None) -> float:
    text = (text or "").strip()
    compact = compact or _compact_text(text)
    score = 0.0
    if not text:
        return score
    if "?" in text or "？" in text:
        score += 1.4
    score += sum(0.45 for hint in _QUESTION_HINTS if hint in text)
    if any(hint in text for hint in ("我想问", "我再问", "我先问", "你觉得", "你怎么看", "你会不会", "你会怎么")):
        score += 0.9
    if len(compact) <= 18 and compact.endswith(("吗", "么", "呢")):
        score += 0.35
    return score


def _answer_score(text: str, compact: str | None = None) -> float:
    text = (text or "").strip()
    compact = compact or _compact_text(text)
    score = 0.0
    if not text:
        return score
    score += sum(0.55 for hint in _ANSWER_HINTS if hint in text)
    score += sum(0.35 for hint in ("比如", "举个例子", "意思是", "换句话说", "就是说") if hint in text)
    if compact.startswith(("因为", "其实", "我觉得", "我认为", "首先", "核心", "关键", "本质")):
        score += 0.7
    if len(compact) > 20:
        score += 0.35
    if len(compact) > 36:
        score += 0.25
    if _question_score(text, compact) >= 1.0:
        score -= 0.8
    return max(0.0, score)


def _emotion_score(text: str, compact: str | None = None, dur: float = 0.0) -> float:
    text = (text or "").strip()
    compact = compact or _compact_text(text)
    score = 0.0
    if not text:
        return score
    if "!" in text or "！" in text:
        score += 1.0
    if re.search(r"(.)\1{2,}", compact):
        score += 0.45
    if re.search(r"(太|特别|非常|真的|巨|超).{0,4}(好|痛苦|崩溃|难受|离谱|开心|激动|生气|焦虑|夸张|爽)", text):
        score += 0.9
    score += sum(0.45 for hint in _EMOTION_HINTS if hint in text)
    if any(word in text for word in _EMPHASIS):
        score += 0.35
    if 2.0 <= dur <= 18.0 and len(compact) >= 8:
        score += 0.2
    if _question_score(text, compact) >= 1.0:
        score -= 0.35
    if _is_host_setup_turn({"text": text, "duration": dur, "compact": compact}):
        score -= 0.55
    return max(0.0, score)


def _looks_like_question(text: str) -> bool:
    text = (text or "").strip()
    return _question_score(text) >= 1.0


def _is_answer_like_turn(turn: dict) -> bool:
    text = turn.get("text") or ""
    compact = turn.get("compact") or _compact_text(text)
    dur = float(turn.get("duration") or 0.0)
    return _answer_score(text, compact) >= 0.5 or (dur >= 2.0 and len(compact) >= 12)


def _build_turns(segments: list[dict], gap_tolerance: float = 0.8) -> list[dict]:
    turns: list[dict] = []
    ordered = sorted(segments, key=lambda s: (float(s["start"]), float(s["end"]), s.get("id", 0)))
    for seg in ordered:
        start = float(seg["start"])
        end = float(seg["end"])
        speaker = seg.get("speaker", "UNKNOWN")
        if not turns:
            turns.append({"speaker": speaker, "segments": [seg], "start": start, "end": end})
            continue
        prev = turns[-1]
        if prev["speaker"] == speaker and start - float(prev["end"]) <= gap_tolerance:
            prev["segments"].append(seg)
            prev["end"] = max(float(prev["end"]), end)
        else:
            turns.append({"speaker": speaker, "segments": [seg], "start": start, "end": end})

    for turn in turns:
        turn["duration"] = sum(max(0.0, float(s["end"]) - float(s["start"])) for s in turn["segments"])
        turn["text"] = " ".join((s.get("text") or "").strip() for s in turn["segments"]).strip()
        turn["compact"] = _compact_text(turn["text"])
    return turns


def _is_filler_turn(turn: dict, strip_fillers: bool) -> bool:
    return bool(strip_fillers and float(turn["duration"]) < 2.8 and _FILLER_RE.match(turn["text"]))


def _is_backchannel_turn(turn: dict) -> bool:
    return bool(
        float(turn["duration"]) < 2.8
        and len(turn.get("compact") or "") <= 10
        and _BACKCHANNEL_RE.match(turn["text"])
    )


def _is_host_setup_turn(turn: dict) -> bool:
    text = (turn.get("text") or "").strip()
    compact = turn.get("compact") or _compact_text(text)
    if not text:
        return False
    if any(hint in text for hint in _HOST_SETUP_HINTS):
        return True
    if _looks_like_question(text) and len(compact) < 20:
        return True
    if len(compact) < 14 and any(compact.startswith(h) for h in _HOST_BRIDGE_HINTS):
        return True
    return False


def _collect_continuation_indices(turns: list[dict], start_idx: int) -> list[int]:
    """Merge A / short backchannel / A patterns into one content unit."""
    indices = [start_idx]
    speaker = turns[start_idx]["speaker"]
    cursor = start_idx
    while cursor + 2 < len(turns):
        bridge = turns[cursor + 1]
        nxt = turns[cursor + 2]
        if nxt["speaker"] != speaker or bridge["speaker"] == speaker:
            break
        if not _is_backchannel_turn(bridge):
            break
        if float(bridge["start"]) - float(turns[cursor]["end"]) > 1.6:
            break
        if float(nxt["start"]) - float(bridge["end"]) > 1.8:
            break
        indices.append(cursor + 2)
        cursor += 2
    return indices


def _score_turn(turn: dict, prev_turn: dict | None, next_turn: dict | None,
                prev_prev_turn: dict | None, next_next_turn: dict | None,
                speaker_weights: dict[str, float], strip_fillers: bool) -> float:
    text = turn["text"]
    dur = float(turn["duration"])
    speaker = turn["speaker"]
    compact = turn.get("compact") or _compact_text(text)
    score = float(speaker_weights.get(speaker, 1.0))
    question_score = _question_score(text, compact)
    answer_score = _answer_score(text, compact)
    emotion_score = _emotion_score(text, compact, dur)

    if _is_filler_turn(turn, strip_fillers):
        score *= 0.04
    elif dur < 1.2 and len(compact) < 8:
        score *= 0.55

    # "嗯/对/好" style interjections between two longer turns are good cut targets.
    if (
        _is_backchannel_turn(turn)
        and prev_turn and next_turn
        and prev_turn["speaker"] == next_turn["speaker"] != speaker
    ):
        score *= 0.18

    if question_score >= 1.0:
        score *= 1.6
        if next_turn and next_turn["speaker"] != speaker:
            score *= 1.15
        if len(compact) < 20:
            score *= 0.92
    elif prev_turn and prev_turn["speaker"] != speaker and _looks_like_question(prev_turn["text"]):
        score *= 1.18

    if answer_score > 0:
        score *= 1.0 + min(0.18, answer_score * 0.05)

    # If a tiny backchannel splits one speaker's longer thought into two turns,
    # protect the continued answer instead of treating it as a separate weak fragment.
    if (
        prev_turn and prev_prev_turn
        and prev_turn["speaker"] != speaker
        and prev_prev_turn["speaker"] == speaker
        and float(prev_turn["duration"]) < 2.5
        and _is_backchannel_turn(prev_turn)
    ):
        score *= 1.25
    if (
        next_turn and next_next_turn
        and next_turn["speaker"] != speaker
        and next_next_turn["speaker"] == speaker
        and float(next_turn["duration"]) < 2.5
        and _is_backchannel_turn(next_turn)
    ):
        score *= 1.15

    if any(e in text for e in _EMPHASIS):
        score *= 1.35

    if _is_host_setup_turn(turn):
        score *= 0.72

    if emotion_score > 0:
        score *= 1.0 + min(0.22, emotion_score * 0.05)

    if dur > 8 and len(compact) > 30:
        score *= 1.15

    if prev_turn and prev_turn["speaker"] != speaker:
        score *= 1.05
    if next_turn and next_turn["speaker"] != speaker:
        score *= 1.05

    return score


def _build_units(turns: list[dict], turn_scores: list[float], strip_fillers: bool) -> list[dict]:
    """Build cut/keep units that preserve question-answer context and continued answers."""
    units: list[dict] = []
    consumed: set[int] = set()

    def make_unit(indices: list[int], kind: str) -> dict:
        unit_turns = [turns[idx] for idx in indices]
        segs = [seg for turn in unit_turns for seg in turn["segments"]]
        duration = sum(float(turn["duration"]) for turn in unit_turns)
        text = " ".join(turn["text"] for turn in unit_turns if turn["text"]).strip()
        score_sum = sum(turn_scores[idx] * max(1.0, float(turns[idx]["duration"])) for idx in indices)
        density = score_sum / max(duration, 0.001)

        if kind == "filler":
            score_sum *= 0.08
            density *= 0.08
        elif kind == "backchannel":
            score_sum *= 0.18
            density *= 0.18
        elif kind == "continued_answer":
            score_sum *= 1.12
            density *= 1.12
        elif kind == "qa":
            score_sum *= 1.22
            density *= 1.22

        if kind == "qa":
            lead_turn = unit_turns[0]
            if _is_host_setup_turn(lead_turn) and len(unit_turns) > 1:
                score_sum *= 1.08
                density *= 1.08

        emphasis_hits = sum(1 for word in _EMPHASIS if word in text)
        if emphasis_hits:
            boost = 1.0 + min(0.3, 0.08 * emphasis_hits)
            score_sum *= boost
            density *= boost

        return {
            "kind": kind,
            "turn_indices": indices,
            "segments": segs,
            "duration": duration,
            "text": text,
            "cut_penalty": score_sum,
            "density": density,
            "bins": max(1, int(round(duration))),
        }

    for i, turn in enumerate(turns):
        if i in consumed:
            continue

        indices: list[int] = []
        kind = "content"
        if _is_filler_turn(turn, strip_fillers):
            indices = [i]
            kind = "filler"
        elif _is_backchannel_turn(turn):
            indices = [i]
            kind = "backchannel"
        elif _looks_like_question(turn["text"]):
            response_idx = i + 1
            while response_idx < len(turns) and _is_backchannel_turn(turns[response_idx]):
                response_idx += 1
            if response_idx < len(turns) and turns[response_idx]["speaker"] != turn["speaker"]:
                indices = [i]
                for idx in _collect_continuation_indices(turns, response_idx):
                    if idx not in consumed:
                        indices.append(idx)
                kind = "qa"

        if not indices:
            indices = [idx for idx in _collect_continuation_indices(turns, i) if idx not in consumed]
            kind = "continued_answer" if len(indices) > 1 else "content"

        if not indices:
            indices = [i]
        for idx in indices:
            consumed.add(idx)
        units.append(make_unit(indices, kind))

    return units


def _select_cut_units(units: list[dict], target_cut_dur: float) -> set[int]:
    if target_cut_dur <= 0 or not units:
        return set()

    candidates = [unit for unit in units if float(unit["duration"]) > 0.05]
    if not candidates:
        return set()

    target_bins = max(1, int(round(target_cut_dur)))
    total_bins = sum(unit["bins"] for unit in candidates)
    slack = max(6, min(45, int(target_bins * 0.12)))
    cap = min(total_bins, target_bins + slack)
    if cap <= 0:
        return set()

    inf = float("inf")
    best = [inf] * (cap + 1)
    parent: list[tuple[int, int] | None] = [None] * (cap + 1)
    best[0] = 0.0

    for idx, unit in enumerate(candidates):
        bins = unit["bins"]
        if bins > cap:
            continue
        penalty = float(unit["cut_penalty"])
        for filled in range(cap - bins, -1, -1):
            if best[filled] == inf:
                continue
            nxt = filled + bins
            nxt_penalty = best[filled] + penalty
            if nxt_penalty + 1e-9 < best[nxt]:
                best[nxt] = nxt_penalty
                parent[nxt] = (filled, idx)

    def objective(filled: int) -> float:
        if best[filled] == inf:
            return inf
        miss = max(0, target_bins - filled)
        overshoot = max(0, filled - target_bins)
        return best[filled] + miss * 0.35 + overshoot * 0.18

    chosen_filled = min(range(cap + 1), key=objective)
    chosen: set[int] = set()
    cursor = chosen_filled
    while cursor > 0 and parent[cursor] is not None:
        prev, idx = parent[cursor]
        chosen.add(idx)
        cursor = prev

    chosen_duration = sum(float(candidates[idx]["duration"]) for idx in chosen)
    if chosen_duration + max(4.0, target_cut_dur * 0.15) < target_cut_dur:
        kind_rank = {"filler": 0, "backchannel": 1, "content": 2, "continued_answer": 3, "qa": 4}
        remainder = sorted(
            ((idx, unit) for idx, unit in enumerate(candidates) if idx not in chosen),
            key=lambda item: (
                kind_rank.get(item[1]["kind"], 9),
                float(item[1]["cut_penalty"]) / max(0.25, float(item[1]["duration"])),
                float(item[1]["cut_penalty"]),
            ),
        )
        for idx, unit in remainder:
            if chosen_duration >= target_cut_dur * 0.92:
                break
            remaining = target_cut_dur - chosen_duration
            if remaining <= 0:
                break
            if (
                unit["kind"] == "qa"
                and chosen_duration >= target_cut_dur * 0.75
            ):
                continue
            if (
                float(unit["duration"]) > max(12.0, remaining * 2.4)
                and float(unit["density"]) > 0.95
            ):
                continue
            chosen.add(idx)
            chosen_duration += float(unit["duration"])

    return {seg["id"] for unit_idx, unit in enumerate(candidates) if unit_idx in chosen for seg in unit["segments"]}


def _reserve_backbone_units(units: list[dict], cuts: set[int]) -> set[int]:
    """Keep a minimum dialogue backbone so aggressive ratios do not erase the whole interview."""
    protected: set[int] = set()
    candidates = [
        unit for unit in units
        if unit["kind"] in ("qa", "continued_answer", "content")
        and float(unit["duration"]) >= 3.0
    ]
    candidates.sort(
        key=lambda unit: (
            float(unit["cut_penalty"]),
            float(unit["density"]),
            float(unit["duration"]),
        ),
        reverse=True,
    )
    for unit in candidates[: max(2, min(6, len(candidates) // 5 or 2))]:
        protected.update(seg["id"] for seg in unit["segments"])
    return cuts - protected


def _highlight_segment_score(seg: dict) -> float:
    text = (seg.get("text") or "").strip()
    dur = max(0.0, float(seg["end"]) - float(seg["start"]))
    compact = _compact_text(text)
    score = dur
    if _FILLER_RE.match(text):
        score -= 5.0
    if dur < 2.5 and _BACKCHANNEL_RE.match(text):
        score -= 3.0
    if _looks_like_question(text):
        score -= 1.6
    if _is_host_setup_turn({"text": text, "duration": dur, "compact": compact}):
        score -= 3.2
    if any(word in text for word in _EMPHASIS):
        score += 2.0
    if len(compact) > 18:
        score += 1.0
    if len(compact) > 35:
        score += 0.6
    if any(word in text for word in ("因为", "所以", "其实", "关键", "核心", "本质", "问题", "我们发现")):
        score += 0.8
    score += min(2.0, _emotion_score(text, compact, dur) * 0.75)
    return score


def _detect_semantic_tags(segments: list[dict], turns: list[dict], units: list[dict],
                          cuts: set[int], strip_fillers: bool) -> tuple[set[int], set[int], set[int]]:
    questions: set[int] = set()
    answers: set[int] = set()
    emotions: set[int] = set()

    for unit in units:
        if unit["kind"] != "qa" or not unit["turn_indices"]:
            continue
        question_turn = turns[unit["turn_indices"][0]]
        if _question_score(question_turn["text"], question_turn.get("compact")) >= 1.0:
            questions.update(seg["id"] for seg in question_turn["segments"])
        for idx in unit["turn_indices"][1:]:
            turn = turns[idx]
            if _is_filler_turn(turn, strip_fillers) or _is_backchannel_turn(turn):
                continue
            if _question_score(turn["text"], turn.get("compact")) >= 1.0:
                continue
            if _is_answer_like_turn(turn):
                answers.update(seg["id"] for seg in turn["segments"])

    for idx, turn in enumerate(turns):
        if _question_score(turn["text"], turn.get("compact")) < 1.0 or _is_backchannel_turn(turn):
            continue
        questions.update(seg["id"] for seg in turn["segments"])
        response_idx = idx + 1
        while response_idx < len(turns) and _is_backchannel_turn(turns[response_idx]):
            response_idx += 1
        if response_idx >= len(turns) or turns[response_idx]["speaker"] == turn["speaker"]:
            continue
        for cont_idx in _collect_continuation_indices(turns, response_idx):
            response_turn = turns[cont_idx]
            if _is_filler_turn(response_turn, strip_fillers) or _is_backchannel_turn(response_turn):
                continue
            if _question_score(response_turn["text"], response_turn.get("compact")) >= 1.0:
                continue
            if _is_answer_like_turn(response_turn):
                answers.update(seg["id"] for seg in response_turn["segments"])

    emotion_candidates: list[tuple[float, float, dict]] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        dur = max(0.0, float(seg["end"]) - float(seg["start"]))
        compact = _compact_text(text)
        if not text:
            continue
        if dur < 1.0 and _BACKCHANNEL_RE.match(text):
            continue
        score = _emotion_score(text, compact, dur)
        if seg["id"] in answers:
            score += 0.25
        if seg["id"] in cuts:
            score *= 0.82
        if score >= 1.25:
            emotion_candidates.append((score, dur, seg))

    emotion_candidates.sort(key=lambda item: (item[0], item[1], len(_compact_text(item[2].get("text") or ""))), reverse=True)
    limit = max(1, min(14, round(len(segments) * 0.08))) if emotion_candidates else 0
    taken_slots: list[tuple[float, str]] = []
    for score, _, seg in emotion_candidates:
        if len(emotions) >= limit:
            break
        seg_start = float(seg["start"])
        seg_speaker = seg.get("speaker", "")
        if any(abs(seg_start - existing_start) < 1.2 and seg_speaker == existing_speaker for existing_start, existing_speaker in taken_slots):
            continue
        emotions.add(seg["id"])
        taken_slots.append((seg_start, seg_speaker))

    return questions, answers, emotions


def suggest_tags(segments: list[dict], speaker_weights: dict[str, float],
                 target_ratio: float, strip_fillers: bool) -> list[dict]:
    """Score conversation units, then cut low-value units before selecting highlights.
    Returns [{id, tags: [cut? highlight?]}] for segments that got a suggestion."""
    total = sum(float(s["end"]) - float(s["start"]) for s in segments) or 1.0
    turns = _build_turns(segments)
    if not turns:
        return []

    scored_turns: list[tuple[dict, float]] = []
    turn_scores: list[float] = []
    for i, turn in enumerate(turns):
        prev_turn = turns[i - 1] if i > 0 else None
        next_turn = turns[i + 1] if i + 1 < len(turns) else None
        prev_prev_turn = turns[i - 2] if i > 1 else None
        next_next_turn = turns[i + 2] if i + 2 < len(turns) else None
        score = _score_turn(
            turn,
            prev_turn,
            next_turn,
            prev_prev_turn,
            next_next_turn,
            speaker_weights,
            strip_fillers,
        )
        scored_turns.append((turn, score))
        turn_scores.append(score)

    # Target cut duration
    target_keep_dur = total * max(0.05, min(0.99, target_ratio))
    target_cut_dur = total - target_keep_dur

    units = _build_units(turns, turn_scores, strip_fillers)
    cuts = _select_cut_units(units, target_cut_dur)
    cuts = _reserve_backbone_units(units, cuts)
    questions, answers, emotions = _detect_semantic_tags(segments, turns, units, cuts, strip_fillers)

    # Highlights: rank kept content units, then pick the most quote-like segment from each.
    keepers = [
        unit for unit in units
        if unit["kind"] not in ("filler", "backchannel")
        and float(unit["duration"]) >= 3.0
        and all(seg["id"] not in cuts for seg in unit["segments"])
    ]
    keepers.sort(key=lambda unit: (float(unit["cut_penalty"]), float(unit["density"]), float(unit["duration"])), reverse=True)
    n_highlights = max(1, min(12, round(len(keepers) * 0.08))) if keepers else 0
    highlights: set[int] = set()
    for unit in keepers[:n_highlights]:
        best_seg = max(unit["segments"], key=_highlight_segment_score)
        if _highlight_segment_score(best_seg) > 0.5:
            highlights.add(best_seg["id"])

    out: list[dict] = []
    for s in segments:
        tags: list[str] = []
        if s["id"] in cuts:
            tags.append("cut")
        if s["id"] in highlights:
            tags.append("highlight")
        if s["id"] in questions:
            tags.append("question")
        if s["id"] in answers:
            tags.append("answer")
        if s["id"] in emotions:
            tags.append("emotion")
        if tags:
            out.append({"id": s["id"], "tags": tags})
    return out


# ============================================================================
# Job runner (subprocess + progress parsing)
# ============================================================================

def run_transcribe(job: Job) -> None:
    ensure_job_not_cancelled(job)
    video = STATE.video_path
    if not video:
        job.status = "error"; job.error = "No video selected"
        return
    params = job.params
    # Output transcript next to the video so subsequent runs can auto-load.
    out_path = video.with_suffix("").with_name(video.stem + ".transcript.json")
    asr_backend = str(params.get("asr_backend") or "whisperx").strip()
    script_name = "transcribe_funasr.py" if asr_backend == "funasr_paraformer" else "transcribe.py"
    cmd = [str(VENV_PYTHON), str(SKILL_DIR / "scripts" / script_name),
           str(video), "--output", str(out_path)]
    if params.get("num_speakers"):
        cmd += ["--num-speakers", str(params["num_speakers"])]

    def add_value(flag: str, key: str) -> None:
        value = params.get(key)
        if value is None or value == "":
            return
        cmd.extend([flag, str(value)])

    add_value("--language", "language")
    add_value("--model", "model")
    add_value("--speaker-mode", "speaker_mode")

    if asr_backend == "whisperx":
        add_value("--batch-size", "batch_size")
        add_value("--beam-size", "beam_size")
        add_value("--best-of", "best_of")
        add_value("--patience", "patience")
        add_value("--repetition-penalty", "repetition_penalty")
        add_value("--no-repeat-ngram-size", "no_repeat_ngram_size")
        add_value("--temperature", "temperature")
        add_value("--temperature-increment-on-fallback", "temperature_increment_on_fallback")
        add_value("--compression-ratio-threshold", "compression_ratio_threshold")
        add_value("--log-prob-threshold", "log_prob_threshold")
        add_value("--no-speech-threshold", "no_speech_threshold")
        add_value("--vad-chunk-size", "vad_chunk_size")
        add_value("--vad-onset", "vad_onset")
        add_value("--vad-offset", "vad_offset")
        add_value("--initial-prompt", "initial_prompt")
        add_value("--hotwords", "hotwords")

        if "condition_on_previous_text" in params:
            cmd.append("--condition-on-previous-text" if params.get("condition_on_previous_text") else "--no-condition-on-previous-text")
    if "force_simplified" in params:
        cmd.append("--force-simplified" if params.get("force_simplified") else "--no-force-simplified")

    # Use hf-mirror.com by default — HuggingFace is often unreachable from China.
    # Users can override by exporting HF_ENDPOINT before running start.sh.
    # _augmented_env() also prepends ffmpeg@7's bin to PATH so the right ffmpeg is used.
    env = _augmented_env({
        "HF_ENDPOINT": os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
        # Disable Xet backend (cas-bridge.xethub.hf.co) which bypasses the mirror
        # and fails frequently on networks that can't reach AWS S3 reliably.
        "HF_HUB_DISABLE_XET": "1",
        "HF_XET_HIGH_PERFORMANCE": "0",
        # Also disable fast hf_transfer which sometimes hangs on flaky networks.
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
    })

    job.log(f"$ HF_ENDPOINT={env['HF_ENDPOINT']} {' '.join(cmd)}")
    job.phase = "prepare"
    job.phase_label = "初始化"
    job.phase_progress = 0.0
    job.phase_detail = "准备启动转录进程"
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
        start_new_session=True,
    )
    job.bind_process(proc, "转录进程")
    # Poor-man's progress: parse the progress phases out of the stdout lines.
    PHASES = [
        ("Loading whisperx", ("prepare", "初始化", 0.05, "加载 WhisperX")),
        ("Loading FunASR", ("prepare", "初始化", 0.05, "加载 FunASR")),
        ("Extracting audio", ("extract", "提取音频", 0.10, "提取转录所需音频")),
        ("Extracting stereo channels", ("extract", "提取音频", 0.10, "拆分左右声道")),
        ("Transcribing", ("transcribe", "语音转写", 0.20, "开始语音转写")),
        ("detected language", ("transcribe", "语音转写", 0.72, "语音转写完成")),
        ("Aligning word timestamps", ("align", "时间戳对齐", 0.80, "正在细化时间戳")),
        ("Running speaker diarization", ("diarize", "说话人分离", 0.88, "分析说话人切换")),
        ("✅ Done", ("finalize", "写入结果", 1.00, "转录完成")),
    ]
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        if line.startswith(TRANSCRIBE_PROGRESS_PREFIX):
            try:
                payload = json.loads(line[len(TRANSCRIBE_PROGRESS_PREFIX):])
            except json.JSONDecodeError:
                job.log(line)
                continue
            overall_pct = float(payload.get("overall_pct") or 0.0)
            stage_pct = payload.get("stage_pct")
            job.progress = max(job.progress, max(0.0, min(1.0, overall_pct / 100.0)))
            job.phase = str(payload.get("stage") or job.phase or "")
            job.phase_label = str(payload.get("label") or job.phase_label or "")
            if stage_pct is not None:
                job.phase_progress = max(0.0, min(1.0, float(stage_pct) / 100.0))
            job.phase_detail = str(payload.get("detail") or job.phase_detail or "")
            continue
        job.log(line)
        for needle, meta in PHASES:
            if needle in line and meta[2] > job.progress:
                job.phase, job.phase_label, job.progress, job.phase_detail = meta
                job.phase_progress = 0.0 if job.progress < 1.0 else 1.0
                break
        ensure_job_not_cancelled(job, "转录已停止")
    proc.wait()
    job.release_process(proc)
    ensure_job_not_cancelled(job, "转录已停止")
    if proc.returncode != 0:
        job.status = "error"; job.error = f"{script_name} exited {proc.returncode}"
        return

    STATE.transcript_path = out_path
    transcript_payload = read_transcript_payload(out_path)
    sel_path, _ = persist_selections(transcript_payload, video=video)
    ensure_job_not_cancelled(job, "转录已停止")
    job.progress = 1.0
    job.phase = "finalize"
    job.phase_label = "写入结果"
    job.phase_progress = 1.0
    job.phase_detail = f"已生成 {out_path.name}"
    job.status = "done"
    job.result = {
        "transcript_path": str(out_path),
        "selections_path": str(sel_path),
    }


def _run_cut_like_job(job: Job, *, preview: bool = False) -> None:
    ensure_job_not_cancelled(job)
    video = STATE.video_path
    if not video:
        job.status = "error"; job.error = "No video selected"
        return
    selections = job.params.get("selections")
    if not selections:
        job.status = "error"; job.error = "Missing selections payload"
        return

    job.phase = "prepare"
    job.phase_label = "写入编辑结果"
    job.phase_progress = 0.2
    job.phase_detail = "正在保存当前页面上的修改状态"
    job.progress = max(job.progress, 0.02)
    sel_path, normalized = persist_selections(selections, video=video)
    ensure_job_not_cancelled(job, "导出任务已停止")
    job.phase = "analyze"
    job.phase_label = "分析剪辑区间"
    job.phase_progress = 0.0
    job.phase_detail = "计算保留文字、停顿和最终导出片段"
    job.progress = max(job.progress, 0.05)
    spans, span_stats = build_export_spans(video, normalized, remove_breaths=job.params.get("remove_breaths", True))
    preview_timeline = []
    preview_cursor = 0.0
    for start, end in spans:
        duration = max(0.0, float(end) - float(start))
        if duration <= 0:
            continue
        preview_timeline.append({
            "source_start": round(float(start), 3),
            "source_end": round(float(end), 3),
            "preview_start": round(preview_cursor, 3),
            "preview_end": round(preview_cursor + duration, 3),
        })
        preview_cursor += duration
        ensure_job_not_cancelled(job, "导出任务已停止")
    job.phase_progress = 1.0
    job.phase_detail = f"已生成 {len(spans)} 个保留片段，目标成片 {preview_cursor:.1f}s"
    job.progress = max(job.progress, 0.14)

    fmt = str(job.params.get("format", "mp4")).lower()
    if fmt not in ("mp4", "mov"):
        fmt = "mp4"
    if preview:
        out_path = Path("/private/tmp") / f"{video.stem}.{job.id}.preview.{fmt}"
    else:
        out_path = video.with_name(f"{video.stem}.final.{fmt}")
    manifest_path = out_path.parent / f"{out_path.name}.timeline.json"
    cmd = [str(VENV_PYTHON), str(SKILL_DIR / "scripts" / "cut.py"),
           str(video), str(sel_path), "--output", str(out_path)]
    if "fade" in job.params:
        cmd += ["--fade", str(job.params["fade"])]
    if not job.params.get("remove_breaths", True):
        cmd += ["--keep-breaths"]
    cmd += ["--timeline-manifest", str(manifest_path)]

    job.log(f"$ {' '.join(cmd)}")
    # cut.py shells out to ffmpeg, so it also needs ffmpeg@7 on PATH (Mac).
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=_augmented_env({"PODCUT_PROGRESS": "1"}),
        start_new_session=True,
    )
    job.bind_process(proc, "成片导出进程")

    # Progress from cut.py's "[ x/ N]" lines
    bar_re = re.compile(r"\[\s*(\d+)/\s*(\d+)\]")
    saw_structured_progress = False
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        if line.startswith(CUT_PROGRESS_PREFIX):
            saw_structured_progress = True
            try:
                payload = json.loads(line[len(CUT_PROGRESS_PREFIX):])
            except json.JSONDecodeError:
                job.log(line)
                continue
            overall_pct = payload.get("overall_pct")
            stage_pct = payload.get("stage_pct")
            if overall_pct is not None:
                job.progress = max(job.progress, max(0.0, min(1.0, float(overall_pct) / 100.0)))
            job.phase = str(payload.get("stage") or job.phase or "")
            job.phase_label = str(payload.get("label") or job.phase_label or "")
            if stage_pct is not None:
                job.phase_progress = max(0.0, min(1.0, float(stage_pct) / 100.0))
            job.phase_detail = str(payload.get("detail") or job.phase_detail or "")
            continue
        job.log(line)
        m = bar_re.search(line) if not saw_structured_progress else None
        if m:
            i, n = int(m.group(1)), int(m.group(2))
            # segments done = first 85%, remaining 15% = concat
            job.progress = 0.85 * (i / max(n, 1))
            job.phase = "render"
            job.phase_label = "生成成片片段"
            job.phase_progress = i / max(n, 1)
            job.phase_detail = line.strip()
        elif "Concatenating" in line:
            job.progress = 0.92
            job.phase = "concat"
            job.phase_label = "拼接成片"
            job.phase_progress = 0.9
            job.phase_detail = "正在合并所有保留片段"
        elif "Rendering unified stream" in line:
            job.phase = "render"
            job.phase_label = "统一渲染成片"
            job.phase_progress = max(job.phase_progress, 0.01)
            job.phase_detail = "正在把所有保留片段一次性渲染成最终预览"
        elif "✅ Done" in line:
            job.progress = 1.0
            job.phase = "done"
            job.phase_label = "导出完成"
            job.phase_progress = 1.0
            job.phase_detail = f"已生成 {out_path.name}"
        ensure_job_not_cancelled(job, "导出任务已停止")

    proc.wait()
    job.release_process(proc)
    ensure_job_not_cancelled(job, "导出任务已停止")
    if proc.returncode != 0:
        job.status = "error"; job.error = f"cut.py exited {proc.returncode}"
        return

    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
            manifest_clips = manifest.get("clips") or []
            if manifest_clips:
                preview_timeline = [{
                    "source_start": round(float(item.get("source_start") or 0.0), 3),
                    "source_end": round(float(item.get("source_end") or 0.0), 3),
                    "preview_start": round(float(item.get("preview_start") or 0.0), 3),
                    "preview_end": round(float(item.get("preview_end") or 0.0), 3),
                    "actual_duration": round(float(item.get("actual_duration") or 0.0), 3),
                } for item in manifest_clips]
        except Exception:
            pass

    token = uuid.uuid4().hex[:16]
    STATE.downloads[token] = out_path
    ensure_job_not_cancelled(job, "导出任务已停止")
    job.progress = 1.0
    job.status = "done"
    result = {
        "path": str(out_path),
        "size": out_path.stat().st_size,
        "download_url": f"/api/download/{token}",
        "selections_path": str(sel_path),
        "cut_segments": sum(1 for seg in normalized["segments"] if "cut" in (seg.get("tags") or [])),
        "spans": [[round(float(start), 3), round(float(end), 3)] for start, end in spans],
        "preview_timeline": preview_timeline,
        "span_stats": span_stats,
    }
    if preview:
        result["inline_url"] = f"/api/download/{token}?inline=1"
        result["preview"] = True
    job.result = result


def run_cut(job: Job) -> None:
    _run_cut_like_job(job, preview=False)


def run_preview(job: Job) -> None:
    _run_cut_like_job(job, preview=True)


def run_jianying(job: Job) -> None:
    ensure_job_not_cancelled(job)
    video = STATE.video_path
    if not video:
        job.status = "error"; job.error = "No video selected"
        return
    selections = job.params.get("selections")
    if not selections:
        job.status = "error"; job.error = "Missing selections payload"
        return

    sel_path, _ = persist_selections(selections, video=video)
    ensure_job_not_cancelled(job, "剪映导出已停止")

    draft_name = str(job.params.get("draft_name") or f"{video.stem} - PodCut剪映草稿").strip()
    lightweight = bool(job.params.get("lightweight", False))
    safe_name = re.sub(r'[\\/:*?"<>|]+', "_", draft_name).strip() or f"{video.stem}-jianying-draft"
    out_path = video.with_name(f"{safe_name}.jianying-draft.zip")
    cmd = [
        str(VENV_PYTHON),
        str(SKILL_DIR / "scripts" / "export_jianying.py"),
        str(video),
        str(sel_path),
        "--output",
        str(out_path),
        "--draft-name",
        draft_name,
    ]
    if not job.params.get("remove_breaths", True):
        cmd += ["--keep-breaths"]
    if lightweight:
        cmd += ["--lightweight"]

    job.log(f"$ {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=_augmented_env(),
        start_new_session=True,
    )
    job.bind_process(proc, "剪映导出进程")

    job.phase = "prepare"
    job.phase_label = "准备导出"
    job.phase_progress = 0.0
    job.phase_detail = "准备生成剪映标准草稿"
    draft_folder_path = ""

    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        job.log(line)
        if line.startswith("⏳ Cutting no-breaths clip"):
            job.phase = "render"
            job.phase_label = "生成无气口成片"
            job.phase_progress = 0.0
            job.phase_detail = "先把保留片段拼成一个可直接使用的成片"
            job.progress = max(job.progress, 0.08)
        elif line.startswith("▶ Kept spans:"):
            job.phase_detail = line
            job.progress = max(job.progress, 0.12)
        elif line.startswith("  ["):
            m = re.search(r"\[\s*(\d+)/\s*(\d+)\]", line)
            if m:
                i, n = int(m.group(1)), int(m.group(2))
                frac = i / max(n, 1)
                job.phase_progress = frac
                job.progress = max(job.progress, 0.12 + 0.48 * frac)
                job.phase_detail = line.strip()
        elif "Concatenating" in line:
            job.phase = "concat"
            job.phase_label = "拼接无气口成片"
            job.phase_progress = 0.9
            job.phase_detail = "正在合并所有保留片段"
            job.progress = max(job.progress, 0.64)
        elif line.startswith("⏳ Probing rendered clip"):
            job.phase = "probe"
            job.phase_label = "校验成片"
            job.phase_progress = 0.0
            job.phase_detail = "读取无气口成片的真实时长和分辨率"
            job.progress = max(job.progress, 0.70)
        elif line.startswith("⏳ Creating standard draft"):
            job.phase = "draft_create"
            job.phase_label = "创建剪映草稿"
            job.phase_progress = 0.15
            job.phase_detail = "创建标准剪映工程目录"
            job.progress = max(job.progress, 0.76)
        elif "→ draft id:" in line:
            job.phase_progress = 0.45
            job.phase_detail = line.strip()
            job.progress = max(job.progress, 0.80)
        elif line.startswith("   Draft folder:"):
            draft_folder_path = line.split(":", 1)[1].strip()
        elif line.startswith("⏳ Adding video to standard draft"):
            job.phase = "draft_fill"
            job.phase_label = "写入时间线"
            job.phase_progress = 0.65
            job.phase_detail = "把无气口成片放进剪映标准草稿"
            job.progress = max(job.progress, 0.86)
        elif line.startswith("⏳ Verifying standard draft"):
            job.phase = "draft_verify"
            job.phase_label = "校验剪映草稿"
            job.phase_progress = 0.82
            job.phase_detail = "确认时间线元数据和时长"
            job.progress = max(job.progress, 0.90)
        elif "→ timeline duration:" in line:
            job.phase_progress = 0.9
            job.phase_detail = line.strip()
            job.progress = max(job.progress, 0.93)
        elif line.startswith("⏳ Zipping standard draft"):
            job.phase = "zip"
            job.phase_label = "打包剪映工程"
            job.phase_progress = 0.95
            job.phase_detail = "生成可导入剪映的 zip 文件"
            job.progress = max(job.progress, 0.96)
        elif line.startswith("⏳ Relinking local draft media"):
            job.phase = "relink"
            job.phase_label = "链接原素材"
            job.phase_progress = 0.92
            job.phase_detail = "把本地草稿里的资源改为链接原始素材"
            job.progress = max(job.progress, 0.95)
        elif line.startswith("⏳ Linking local media to source"):
            job.phase = "lightweight"
            job.phase_label = "生成轻量草稿"
            job.phase_progress = 0.95
            job.phase_detail = "把草稿内媒体替换成指向原片的链接文件"
            job.progress = max(job.progress, 0.97)
        elif line.startswith("⏳ Skipping zip archive"):
            job.phase = "lightweight"
            job.phase_label = "生成轻量草稿"
            job.phase_progress = 0.98
            job.phase_detail = "已跳过 zip 打包，保留可手动删除的快捷方式"
            job.progress = max(job.progress, 0.99)
        elif line.startswith("✅ Done"):
            job.phase = "done"
            job.phase_label = "导出完成"
            job.phase_progress = 1.0
            job.phase_detail = "已生成本地轻量草稿" if lightweight else f"已生成 {out_path.name}"
            job.progress = 1.0
        ensure_job_not_cancelled(job, "剪映导出已停止")

    proc.wait()
    job.release_process(proc)
    ensure_job_not_cancelled(job, "剪映导出已停止")
    if proc.returncode != 0:
        job.status = "error"; job.error = f"export_jianying.py exited {proc.returncode}"
        return

    ensure_job_not_cancelled(job, "剪映导出已停止")
    job.progress = 1.0
    job.status = "done"
    result = {
        "mode": "lightweight" if lightweight else "shareable",
        "path": str(out_path),
        "draft_dir": draft_folder_path,
        "draft_name": draft_name,
        "selections_path": str(sel_path),
    }
    if not lightweight:
        token = uuid.uuid4().hex[:16]
        STATE.downloads[token] = out_path
        result["size"] = out_path.stat().st_size
        result["download_url"] = f"/api/download/{token}"
    job.result = result


def run_analyze(job: Job) -> None:
    ensure_job_not_cancelled(job)
    video = STATE.video_path
    if not video:
        job.status = "error"; job.error = "No video selected"
        return

    selections = job.params.get("selections")
    if not selections:
        try:
            selections = load_active_edit_payload()
        except Exception as exc:  # noqa: BLE001
            job.status = "error"; job.error = str(exc)
            return

    sel_path, normalized = persist_selections(selections, video=video)
    ensure_job_not_cancelled(job, "大模型分析已停止")
    prompt_config = load_prompt_config()
    template_id = str(job.params.get("template_id") or prompt_config.get("selected_template_id") or "")
    templates = {str(item["id"]): item for item in prompt_config.get("templates") or []}
    template = templates.get(template_id) or next(iter(templates.values()), None)
    system_prompt = str(job.params.get("system_prompt") or prompt_config.get("system_prompt") or "").strip()
    user_prompt = str(job.params.get("user_prompt") or (template or {}).get("prompt") or "").strip()
    if not user_prompt:
        job.status = "error"; job.error = "没有可用的用户提示词模板"
        return
    llm_profile = resolve_llm_profile(prompt_config.get("provider") or {})
    provider = prompt_config.get("provider") or {}
    json_mode = provider_supports_json_mode(provider)

    llm_text, _ = build_llm_text_view(normalized)
    if not llm_text.strip():
        job.status = "error"; job.error = "当前没有可分析的可保留文本"
        return
    llm_chunks = split_segments_for_llm(
        normalized.get("segments") or [],
        max_segments=int(llm_profile["chunk_max_segments"]),
        max_chars=int(llm_profile["chunk_max_chars"]),
    )
    if not llm_chunks:
        job.status = "error"; job.error = "当前没有可分析的可保留段落"
        return

    job.phase = "prepare"
    job.phase_label = "准备分析"
    job.phase_progress = 0.0
    job.phase_detail = f"模板：{(template or {}).get('name', '未命名模板')} · 共 {len(llm_chunks)} 批"
    job.progress = 0.08
    job.log(f"Using template: {(template or {}).get('name', '未命名模板')}")
    job.log(f"LLM chunk count: {len(llm_chunks)}")
    job.log(
        "LLM profile: "
        f"context={llm_profile['context_tokens']}, "
        f"max_output={llm_profile['max_output_tokens']}, "
        f"request_max_tokens={llm_profile['request_max_tokens']}, "
        f"chunk_max_segments={llm_profile['chunk_max_segments']}, "
        f"chunk_max_chars={llm_profile['chunk_max_chars']}"
    )

    try:
        merged_payload = normalized
        chunk_summaries: list[dict] = []
        total_chunks = max(1, len(llm_chunks))
        for idx, chunk_segments in enumerate(llm_chunks, start=1):
            ensure_job_not_cancelled(job, "大模型分析已停止")
            chunk_payload = {**merged_payload, "segments": chunk_segments}
            chunk_text, _ = build_llm_text_view(chunk_payload)
            if not chunk_text.strip():
                continue
            request_max_tokens = resolve_chunk_request_max_tokens(llm_profile, chunk_segments)
            chunk_char_count = len(chunk_text)
            job.phase = "llm"
            job.phase_label = "调用大模型"
            job.phase_progress = (idx - 1) / total_chunks
            job.phase_detail = f"第 {idx}/{total_chunks} 批：发送逐字稿和提示词"
            job.progress = 0.18 + 0.52 * ((idx - 1) / total_chunks)
            job.log(
                f"LLM chunk {idx}/{total_chunks} request: "
                f"segments={len(chunk_segments)}, chars={chunk_char_count}, max_tokens={request_max_tokens}"
            )
            patch = None
            last_parse_error: Exception | None = None
            for attempt in (1, 2):
                attempt_note = (
                    ""
                    if attempt == 1 else
                    "\n\n上一次你的返回不是合法 JSON。"
                    "这一次不要输出任何解释、Markdown、代码块或额外文本。"
                    "只返回一个完整 JSON object。"
                    "所有字符串内部的双引号必须正确转义。"
                    "如果某个 segment 没有修改，就不要返回它。"
                )
                raw_content = call_openai_compatible_chat(
                    provider,
                    system_prompt=system_prompt,
                    user_prompt=(
                        f"{user_prompt}\n\n"
                        f"注意：这只是全部内容的第 {idx}/{total_chunks} 批。"
                        f"请只处理当前这一批里出现的 [SEG id]，不要省略当前批次的段落。"
                        f"必须返回合法 JSON。"
                        f"{attempt_note}"
                    ),
                    content=chunk_text,
                    max_tokens=request_max_tokens if attempt == 1 else max(2048, min(request_max_tokens, 4096)),
                    timeout_seconds=int(llm_profile["request_timeout_seconds"]),
                    wait_callback=lambda elapsed, idx=idx, total_chunks=total_chunks, attempt=attempt: setattr(
                        job,
                        "phase_detail",
                        f"第 {idx}/{total_chunks} 批：等待模型返回（第 {attempt} 次，已等待 {elapsed}s）",
                    ),
                    json_mode=json_mode,
                    cancel_event=job.cancel_event,
                )
                ensure_job_not_cancelled(job, "大模型分析已停止")
                job.log(f"LLM chunk {idx}/{total_chunks} response received (attempt {attempt})")
                job.phase_detail = f"第 {idx}/{total_chunks} 批：解析并合并 JSON"
                job.phase_progress = min(0.98, (idx - 0.35) / total_chunks)
                try:
                    patch = extract_json_object(raw_content)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_parse_error = exc
                    debug_path = save_analyze_debug_response(
                        job,
                        chunk_index=idx,
                        attempt=attempt,
                        raw_content=raw_content,
                        reason=str(exc),
                    )
                    job.log(
                        f"LLM chunk {idx}/{total_chunks} invalid JSON on attempt {attempt}; "
                        f"saved {debug_path}"
                    )
            if patch is None:
                raise last_parse_error or ValueError(f"chunk {idx} returned no valid JSON")
            if patch.get("summary"):
                chunk_summaries.append({
                    "chunk_index": idx,
                    "summary": patch.get("summary"),
                })
            merged_payload = apply_analysis_patch(merged_payload, patch)
            ensure_job_not_cancelled(job, "大模型分析已停止")

        merged_payload["analysis"] = {
            "mode": "chunked_llm",
            "chunk_count": len(llm_chunks),
            "chunk_summaries": chunk_summaries,
            "llm_profile": llm_profile,
        }
        merged_path, merged_payload = persist_selections(merged_payload, video=video)
        ensure_job_not_cancelled(job, "大模型分析已停止")
    except JobCancelled as exc:
        job.mark_cancelled(str(exc) or "大模型分析已停止")
        job.log(str(exc) or "大模型分析已停止")
        return
    except Exception as exc:  # noqa: BLE001
        job.status = "error"; job.error = f"analyze failed: {exc}"
        job.log(f"ERROR: {exc}")
        return

    job.phase = "finalize"
    job.phase_label = "应用分析结果"
    job.phase_progress = 1.0
    job.phase_detail = f"已更新 {merged_path.name}"
    job.progress = 1.0
    job.status = "done"
    job.result = {
        "selections_path": str(merged_path),
        "analysis": merged_payload.get("analysis") or {},
        "template_id": template_id,
    }


def start_job(job: Job) -> None:
    def _wrap():
        job.status = "running"
        try:
            if job.type == "transcribe":
                run_transcribe(job)
            elif job.type == "cut":
                run_cut(job)
            elif job.type == "preview":
                run_preview(job)
            elif job.type == "jianying":
                run_jianying(job)
            elif job.type == "analyze":
                run_analyze(job)
            else:
                job.status = "error"; job.error = f"Unknown job type: {job.type}"
        except JobCancelled as exc:
            detail = str(exc) or "任务已停止"
            job.mark_cancelled(detail)
            job.log(detail)
        except Exception as exc:  # noqa: BLE001
            job.status = "error"; job.error = f"{type(exc).__name__}: {exc}"
            job.log(f"ERROR: {exc}")
    t = threading.Thread(target=_wrap, daemon=True, name=f"job-{job.id}")
    job.worker_thread = t
    t.start()


# ============================================================================
# HTTP handler
# ============================================================================

_RANGE_RE = re.compile(r"bytes=(\d+)-(\d*)")


class Handler(BaseHTTPRequestHandler):
    server_version = "PodcastCutter/1.0"

    # Quiet down default logging; keep one-line summary only
    def log_message(self, fmt, *args):
        sys.stderr.write(f"[{self.log_date_time_string()}] {fmt % args}\n")

    # ------------------------- helpers -------------------------

    def _json(self, code: int, data) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _text(self, code: int, content_type: str, body: bytes, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, path: Path, content_type: str | None = None, extra: dict | None = None) -> None:
        """Stream a file with Range support (needed for <video> scrubbing)."""
        if not path.exists():
            return self._json(404, {"error": f"not found: {path}"})
        size = path.stat().st_size
        if content_type is None:
            content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"

        range_hdr = self.headers.get("Range")
        if range_hdr:
            m = _RANGE_RE.match(range_hdr)
            if m:
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
                end = min(end, size - 1)
                if start > end:
                    self.send_response(416); self.end_headers(); return
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-store")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                with path.open("rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(64 * 1024, remaining))
                        if not chunk: break
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            return
                        remaining -= len(chunk)
                return

        # Full file
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        with path.open("rb") as f:
            while True:
                chunk = f.read(64 * 1024)
                if not chunk: break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0: return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw)
        except Exception:
            return {}

    # ------------------------- routing -------------------------

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query or "")
        try:
            if path == "/" or path == "/index.html":
                return self._serve_file(EDITOR_HTML, "text/html; charset=utf-8")
            if path == "/api/state":
                return self._api_state()
            if path == "/api/video":
                if not STATE.video_path:
                    return self._json(404, {"error": "no video"})
                return self._serve_file(STATE.video_path)
            if path == "/api/transcript":
                if not STATE.transcript_path or not STATE.transcript_path.exists():
                    return self._json(404, {"error": "no transcript"})
                return self._serve_file(STATE.transcript_path, "application/json; charset=utf-8")
            if path == "/api/selections":
                if not STATE.video_path:
                    return self._json(404, {"error": "no video"})
                sel_path = selections_path_for(STATE.video_path)
                if not sel_path.exists():
                    return self._json(404, {"error": "no selections"})
                payload = read_selections_payload(sel_path)
                sel_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
                return self._json(200, payload)
            if path == "/api/config/prompts":
                return self._json(200, load_prompt_config())
            if path == "/api/jobs":
                return self._api_jobs()
            if path.startswith("/api/jobs/"):
                jid = path[len("/api/jobs/"):]
                job = STATE.jobs.get(jid)
                if not job:
                    return self._json(404, {"error": "no such job"})
                return self._json(200, job.as_dict())
            if path.startswith("/api/download/"):
                token = path[len("/api/download/"):]
                fp = STATE.downloads.get(token)
                if not fp or not fp.exists():
                    return self._json(404, {"error": "no such download"})
                inline = query.get("inline", ["0"])[0] == "1"
                extra = None if inline else {"Content-Disposition": f'attachment; filename="{fp.name}"'}
                ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
                return self._serve_file(fp, ctype, extra=extra)
        except Exception as exc:  # noqa: BLE001
            return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
        return self._json(404, {"error": f"unknown route: {path}"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
            if path == "/api/jobs":
                return self._api_start_job(body)
            if path == "/api/suggest":
                return self._api_suggest(body)
            if path == "/api/save-selections":
                return self._api_save_selections(body)
            if path == "/api/config/prompts":
                return self._api_save_prompt_config(body)
            if path == "/api/pick-video":
                return self._api_pick_video()
            if path == "/api/set-video":
                return self._api_set_video(body)
        except Exception as exc:  # noqa: BLE001
            return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
        return self._json(404, {"error": f"unknown route: {path}"})

    def do_DELETE(self):
        path = urlparse(self.path).path
        try:
            if path.startswith("/api/jobs/"):
                jid = path[len("/api/jobs/"):]
                return self._api_cancel_job(jid)
        except Exception as exc:  # noqa: BLE001
            return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
        return self._json(404, {"error": f"unknown route: {path}"})

    def _api_pick_video(self):
        """Open macOS native file picker via osascript. Blocks until user picks or cancels."""
        script = (
            'POSIX path of (choose file with prompt "选择要处理的视频文件" '
            'of type {"public.movie","mp4","mov","m4v","mkv","avi","webm"})'
        )
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True, text=True, timeout=600,
            )
        except subprocess.TimeoutExpired:
            return self._json(408, {"error": "picker timed out"})
        if result.returncode != 0:
            # User cancelled (returncode 1 with "User canceled" message)
            return self._json(200, {"cancelled": True})
        picked = result.stdout.strip()
        if not picked:
            return self._json(200, {"cancelled": True})
        return self._activate_video(Path(picked))

    def _api_set_video(self, body: dict):
        """Manually set video path (also accepts paste-in path input)."""
        raw = (body.get("path") or "").strip()
        if not raw:
            return self._json(400, {"error": "missing path"})
        return self._activate_video(Path(raw).expanduser())

    def _activate_video(self, path: Path):
        path = path.resolve()
        if not path.exists():
            return self._json(404, {"error": f"file not found: {path}"})
        if not path.is_file():
            return self._json(400, {"error": f"not a file: {path}"})
        restore_active_video(str(path))
        sel_guess = selections_path_for(path)
        return self._json(200, {
            "video_path": str(path),
            "video_name": path.name,
            "has_transcript": bool(STATE.transcript_path),
            "has_selections": bool(sel_guess.exists()),
        })

    # ------------------------- handlers ------------------------

    def _api_state(self):
        video = STATE.video_path
        transcript = STATE.transcript_path
        # Auto-detect existing transcript next to the video
        if video and not transcript:
            guess = transcript_path_for(video)
            if guess.exists():
                STATE.transcript_path = guess
                transcript = guess
        selections = None
        if video:
            sel_guess = selections_path_for(video)
            if sel_guess.exists():
                selections = sel_guess
        active_jobs = [job.as_dict() for job in list_jobs(statuses=("pending", "running"), limit=3)]
        recent_jobs = [job.as_dict() for job in list_jobs(limit=5)]
        data = {
            "video_path": str(video) if video else None,
            "video_name": video.name if video else None,
            "video_url": "/api/video" if video else None,
            "transcript_path": str(transcript) if transcript else None,
            "transcript_url": "/api/transcript" if transcript else None,
            "selections_path": str(selections) if selections else None,
            "selections_url": "/api/selections" if selections else None,
            "has_transcript": bool(transcript and transcript.exists()),
            "has_selections": bool(selections and selections.exists()),
            "active_job": active_jobs[0] if active_jobs else None,
            "active_jobs": active_jobs,
            "recent_job": recent_jobs[0] if recent_jobs else None,
        }
        return self._json(200, data)

    def _api_jobs(self):
        return self._json(200, {
            "active": [job.as_dict() for job in list_jobs(statuses=("pending", "running"), limit=5)],
            "recent": [job.as_dict() for job in list_jobs(limit=12)],
        })

    def _api_start_job(self, body: dict):
        job_type = body.get("type")
        if job_type not in ("transcribe", "cut", "preview", "jianying", "analyze"):
            return self._json(400, {"error": f"invalid job type: {job_type}"})
        if job_type in ("cut", "preview", "jianying", "analyze"):
            restore_active_video_from_payload(body)
        job = Job(job_type, body.get("params") or {})
        # Export/analyze jobs capture selections from the request body.
        if job_type in ("cut", "preview", "jianying", "analyze"):
            job.params["selections"] = body.get("selections")
        job.video_path = str(STATE.video_path) if STATE.video_path else None
        if job_type == "cut":
            job.params["fade"] = body.get("fade", 0.15)
            job.params["format"] = body.get("format", "mp4")
            job.params["remove_breaths"] = bool(body.get("remove_breaths", True))
        elif job_type == "preview":
            job.params["fade"] = body.get("fade", 0.0)
            job.params["format"] = "mp4"
            job.params["remove_breaths"] = bool(body.get("remove_breaths", True))
        elif job_type == "jianying":
            job.params["draft_name"] = body.get("draft_name", "")
            job.params["remove_breaths"] = bool(body.get("remove_breaths", True))
            job.params["lightweight"] = bool(body.get("lightweight", False))
        elif job_type == "analyze":
            job.params["template_id"] = body.get("template_id", "")
            job.params["user_prompt"] = body.get("user_prompt", "")
            job.params["system_prompt"] = body.get("system_prompt", "")
        STATE.jobs[job.id] = job
        start_job(job)
        return self._json(200, {"job_id": job.id})

    def _api_cancel_job(self, job_id: str):
        job = STATE.jobs.get(job_id)
        if not job:
            return self._json(404, {"error": "no such job"})
        if job.status in ("done", "error", "cancelled"):
            return self._json(200, {"ok": False, "status": job.status, "job": job.as_dict()})
        accepted = job.request_cancel()
        return self._json(200, {"ok": accepted, "status": "cancelling", "job": job.as_dict()})

    def _api_suggest(self, body: dict):
        # Prefer segments from request body (works when transcript lives only in the browser).
        # Fall back to the server-tracked transcript file.
        segs = body.get("segments")
        if not segs:
            if not STATE.transcript_path or not STATE.transcript_path.exists():
                return self._json(400, {"error": "no transcript loaded (pass segments in body or load one server-side)"})
            segs = json.loads(STATE.transcript_path.read_text()).get("segments", [])
        weights = body.get("speaker_weights") or {}
        target = float(body.get("target_ratio", 0.7))
        strip = bool(body.get("strip_fillers", True))
        suggestions = suggest_tags(segs, weights, target, strip)
        return self._json(200, {"suggestions": suggestions,
                                "meta": {
                                    "total_segments": len(segs),
                                    "target_ratio": target,
                                    "suggested_cuts": sum(1 for s in suggestions if "cut" in s["tags"]),
                                    "suggested_highlights": sum(1 for s in suggestions if "highlight" in s["tags"]),
                                    "suggested_questions": sum(1 for s in suggestions if "question" in s["tags"]),
                                    "suggested_answers": sum(1 for s in suggestions if "answer" in s["tags"]),
                                    "suggested_emotions": sum(1 for s in suggestions if "emotion" in s["tags"]),
                                }})

    def _api_save_selections(self, body: dict):
        if not STATE.video_path:
            restore_active_video_from_payload(body)
        if not STATE.video_path:
            return self._json(400, {"error": "no video"})
        sel_path, normalized = persist_selections(body, video=STATE.video_path)
        return self._json(200, {"path": str(sel_path), "schema_version": normalized.get("schema_version", 1)})

    def _api_save_prompt_config(self, body: dict):
        normalized = save_prompt_config(body)
        return self._json(200, normalized)


# ============================================================================
# Entrypoint
# ============================================================================

def find_free_port(preferred: int) -> int:
    import socket
    for port in [preferred] + list(range(8787, 8800)):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred  # fall back; will error at bind time


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, default=None, help="Source video path (optional — can also pick in the browser)")
    ap.add_argument("--transcript", type=Path, default=None, help="Pre-existing transcript.json (optional)")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--open", action="store_true", help="Open the editor in the default browser")
    args = ap.parse_args()

    video = None
    if args.video:
        video = args.video.resolve()
        if not video.exists():
            print(f"✗ video not found: {video}", file=sys.stderr)
            return 1
        STATE.video_path = video

    # Auto-pick up existing transcript if not given
    if args.transcript:
        STATE.transcript_path = args.transcript.resolve()
    elif video:
        guess = video.with_suffix("").with_name(video.stem + ".transcript.json")
        if guess.exists():
            STATE.transcript_path = guess

    # Ensure editor file exists
    if not EDITOR_HTML.exists():
        print(f"✗ editor HTML missing at {EDITOR_HTML}", file=sys.stderr)
        return 1

    port = find_free_port(args.port)
    url = f"http://127.0.0.1:{port}/"
    print()
    print("━" * 50)
    print(f"  🎬  Podcast Cutter")
    if video:
        print(f"  video:      {video.name}")
    else:
        print(f"  video:      (none — pick one in the editor)")
    if STATE.transcript_path:
        print(f"  transcript: {STATE.transcript_path.name}  (loaded)")
    else:
        print(f"  transcript: (none — click 开始转录 in the editor)")
    print(f"  editor:     {url}")
    print("━" * 50)
    print()
    print("Press Ctrl-C to stop the server.")
    print()

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True

    if args.open:
        # Open after a short delay so the first request hits a running server
        def _open():
            time.sleep(0.4)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
