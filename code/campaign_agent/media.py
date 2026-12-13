"""Local media inspection helpers with safe multimodal OpenCode integration.

Supports newline-separated image catalog entries, local image verification via
Pillow, representative timestamped video frame extraction via ``ffmpeg``
(including the bundled ``imageio-ffmpeg`` binary when system ``ffmpeg`` or
``ffprobe`` is absent), and secret-safe invocation of the configured OpenCode
multimodal CLI.  When tools, decoders, or files are unavailable or unsupported,
helpers fail gracefully with explicit ``unavailable`` / ``missing`` statuses
instead of fabricating visual claims.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, UnidentifiedImageError

from .model import DEFAULT_MODEL, MEDIA_PROMPT, PROMPT_VERSION, JsonCache, extract_json_object

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".m4v"}

SAFE_ENV_KEYS = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TEMP",
    "TMP",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "XDG_STATE_HOME",
    "XDG_RUNTIME_DIR",
)

_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._:-]+(?:#[A-Za-z0-9._-]+)?$")
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_SECRET_PATTERNS = (
    (re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"\b(?:sk|rk|pk)-(?:proj-|live-|test-)?[A-Za-z0-9_-]{12,}\b"), "[REDACTED]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}\b"), "[REDACTED]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED]"),
    (
        re.compile(r"(?i)\b((?:api[_-]?key|token|secret|password|authorization)\s*[:=]\s*)([^\s,;\"']+)"),
        r"\1[REDACTED]",
    ),
)


def redact_secrets(text: str | None) -> str:
    """Scrub token-like values from CLI output or error text."""
    cleaned = str(text or "")
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def sanitized_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build a minimal environment without forwarding unrelated secret vars."""
    env = {key: os.environ[key] for key in SAFE_ENV_KEYS if key in os.environ}
    env["NO_COLOR"] = "1"
    if extra:
        env.update(extra)
    return env


def _is_truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _format_timestamp_sec(seconds: float) -> str:
    return f"{max(0.0, seconds):.2f}s"


def _format_timestamp_mmss(seconds: float) -> str:
    total = max(0.0, float(seconds))
    mins = int(total // 60)
    secs = total - mins * 60
    if abs(secs - round(secs)) < 0.005:
        return f"{mins:02d}:{int(round(secs)):02d}"
    return f"{mins:02d}:{secs:04.1f}"


def _short_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:8]


def split_media_paths(
    media_path_cell: str | Iterable[str | Path] | None,
    dataset_root: str | Path | None = None,
) -> list[Path]:
    """Split newline-separated media catalog paths and enforce optional root bounds."""
    if not media_path_cell:
        return []
    if isinstance(media_path_cell, (str, Path)):
        raw_items = str(media_path_cell).splitlines()
    else:
        raw_items = [str(item) for item in media_path_cell]

    root = Path(dataset_root).resolve() if dataset_root is not None else None
    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_items:
        item = raw.strip()
        if not item:
            continue
        if root is not None:
            candidate = (root / item).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                continue
        else:
            candidate = Path(item).expanduser().resolve()
        if candidate not in seen:
            seen.add(candidate)
            resolved.append(candidate)
    return resolved


def inspect_image_file(path: str | Path) -> dict[str, Any]:
    """Verify a local image file with Pillow and return factual metadata."""
    img_path = Path(path)
    if not img_path.is_file():
        return {"ok": False, "path": str(img_path), "error": "image file not found"}
    if img_path.suffix.lower() not in IMAGE_SUFFIXES:
        return {"ok": False, "path": str(img_path), "error": f"unsupported image suffix: {img_path.suffix or 'none'}"}
    try:
        size = img_path.stat().st_size
    except OSError as exc:
        return {"ok": False, "path": str(img_path), "error": f"stat failed: {exc}"}
    if size <= 0:
        return {"ok": False, "path": str(img_path), "error": "empty image file"}
    try:
        with Image.open(img_path) as img:
            img.verify()
        with Image.open(img_path) as img:
            fmt = img.format
            width, height = img.size
            mode = img.mode
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return {"ok": False, "path": str(img_path), "error": f"unreadable image: {exc}"}
    return {
        "ok": True,
        "path": str(img_path),
        "format": fmt,
        "width": width,
        "height": height,
        "mode": mode,
        "bytes": size,
    }


def _imageio_ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg  # type: ignore import-not-found

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return exe if exe and Path(exe).is_file() else None
    except Exception:
        return None


def find_ffmpeg() -> tuple[str | None, str | None]:
    """Locate an available ffmpeg executable (including imageio-ffmpeg) and optional ffprobe."""
    candidates = [
        os.environ.get("CAMPAIGN_FFMPEG"),
        shutil.which("ffmpeg"),
        "/tmp/opencode/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
        _imageio_ffmpeg_exe(),
    ]
    ffmpeg = next((str(c) for c in candidates if c and Path(c).is_file()), None)

    probe_candidates = [
        os.environ.get("CAMPAIGN_FFPROBE"),
        shutil.which("ffprobe"),
        "/tmp/opencode/bin/ffprobe",
        "/usr/local/bin/ffprobe",
        "/usr/bin/ffprobe",
    ]
    ffprobe = next((str(c) for c in probe_candidates if c and Path(c).is_file()), None)
    if ffmpeg and not ffprobe:
        sibling = Path(ffmpeg).with_name("ffprobe")
        if sibling.is_file():
            ffprobe = str(sibling)
    return ffmpeg, ffprobe


def probe_video_duration(
    path: str | Path,
    *,
    ffmpeg: str | None = None,
    ffprobe: str | None = None,
) -> float | None:
    """Return video duration in seconds using ffprobe, ffmpeg header parsing, or imageio-ffmpeg."""
    video_path = Path(path)
    if not video_path.is_file():
        return None

    env = sanitized_subprocess_env()
    if ffprobe:
        try:
            completed = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(video_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            value = float(completed.stdout.strip())
            if value > 0:
                return value
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass

    if ffmpeg:
        try:
            completed = subprocess.run(
                [ffmpeg, "-hide_banner", "-i", str(video_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            match = _DURATION_RE.search(completed.stderr or "")
            if match:
                hours, mins, secs = int(match.group(1)), int(match.group(2)), float(match.group(3))
                value = hours * 3600.0 + mins * 60.0 + secs
                if value > 0:
                    return value
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass

    try:
        import imageio_ffmpeg  # type: ignore import-not-found

        _, secs = imageio_ffmpeg.count_frames_and_secs(str(video_path))
        if secs and float(secs) > 0:
            return float(secs)
    except Exception:
        pass
    return None


def select_representative_timestamps(
    duration: float,
    *,
    segments: Iterable[dict[str, Any]] | None = None,
) -> list[float]:
    """Choose deduplicated, sorted frame timestamps across the video and optional segments."""
    if not duration or duration <= 0:
        return []
    max_ts = max(0.0, duration - 0.05)

    def clamp(val: float) -> float:
        return round(max(0.0, min(max_ts, val)), 2)

    times: set[float] = set()
    for fraction in (0.0, 0.25, 0.5, 0.75):
        times.add(clamp(duration * fraction))
    times.add(clamp(max(0.0, duration - 0.45)))

    if segments:
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            start_ms = seg.get("segment_start_ms")
            end_ms = seg.get("segment_end_ms")
            if start_ms is not None:
                start_s = float(start_ms) / 1000.0
                times.add(clamp(start_s))
                if end_ms is not None and float(end_ms) > float(start_ms):
                    mid_s = (float(start_ms) + float(end_ms)) / 2000.0
                    times.add(clamp(mid_s))
    return sorted(times)


def extract_frames(
    ffmpeg: str | None,
    ffprobe: str | None,
    path: Path,
    outdir: Path,
    *,
    timestamps: Iterable[float] | None = None,
    segments: Iterable[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extract representative timestamped JPEG frames from a local video."""
    video_path = Path(path)
    if not ffmpeg or not video_path.is_file():
        return []
    duration = probe_video_duration(video_path, ffmpeg=ffmpeg, ffprobe=ffprobe)
    if not duration or duration <= 0:
        return []

    max_ts = max(0.0, duration - 0.05)
    if timestamps is not None:
        chosen = sorted({round(max(0.0, min(max_ts, float(t))), 2) for t in timestamps})
    else:
        chosen = select_representative_timestamps(duration, segments=segments)
    if not chosen:
        return []

    outdir.mkdir(parents=True, exist_ok=True)
    env = sanitized_subprocess_env()
    frames: list[dict[str, Any]] = []
    for index, timestamp in enumerate(chosen):
        target = outdir / f"frame_{index:02d}_{timestamp:.2f}s.jpg"
        if not target.is_file() or target.stat().st_size == 0:
            try:
                completed = subprocess.run(
                    [
                        ffmpeg,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-ss",
                        f"{timestamp:.3f}",
                        "-i",
                        str(video_path),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale='min(640,iw)':-2",
                        "-q:v",
                        "2",
                        str(target),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            except (OSError, subprocess.TimeoutExpired):
                continue
            if completed.returncode != 0 or not target.is_file():
                continue
        if not inspect_image_file(target)["ok"]:
            continue
        frames.append(
            {
                "timestamp": _format_timestamp_sec(timestamp),
                "timestamp_sec": timestamp,
                "timestamp_hhmmss": _format_timestamp_mmss(timestamp),
                "path": str(target),
                "source_path": str(video_path),
            }
        )
    return frames


def resolve_opencode_config(model: str | None = None) -> tuple[str | None, str, str | None]:
    """Validate safe OpenCode CLI availability and return (executable, model, error_reason)."""
    resolved_model = (
        model
        or os.environ.get("CAMPAIGN_MODEL")
        or os.environ.get("OPENCODE_MULTIMODAL_MODEL")
        or os.environ.get("OPENCODE_MODEL")
        or DEFAULT_MODEL
    ).strip()
    if _is_truthy(os.environ.get("CAMPAIGN_DISABLE_OPENCODE")) or _is_truthy(os.environ.get("OPENCODE_DISABLED")):
        return None, resolved_model, "opencode invocation disabled by environment"
    if not _MODEL_RE.match(resolved_model):
        return None, resolved_model, f"invalid OpenCode model identifier: {resolved_model!r}"
    executable = os.environ.get("CAMPAIGN_OPENCODE") or shutil.which("opencode")
    if not executable:
        return None, resolved_model, "opencode executable not found"
    exe_path = Path(executable)
    if not exe_path.is_file() or not os.access(exe_path, os.X_OK):
        return None, resolved_model, "opencode executable is not runnable"
    return str(exe_path), resolved_model, None


def _parse_opencode_json_events(stdout: str) -> tuple[str, list[dict[str, Any]], list[str]]:
    import json

    texts: list[str] = []
    usage: list[dict[str, Any]] = []
    errors: list[str] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        part = event.get("part") or {}
        if event.get("type") == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif event.get("type") == "step_finish":
            tokens = part.get("tokens") or {}
            cache_tokens = tokens.get("cache") or {}
            usage.append(
                {
                    "input_tokens": int(tokens.get("input") or 0),
                    "output_tokens": int(tokens.get("output") or 0),
                    "reasoning_tokens": int(tokens.get("reasoning") or 0),
                    "cache_read_tokens": int(cache_tokens.get("read") or 0),
                    "cache_write_tokens": int(cache_tokens.get("write") or 0),
                    "cost_usd": float(part.get("cost") or 0),
                }
            )
        elif event.get("type") == "error":
            errors.append(str(part.get("error") or part.get("message") or line[:300]))
    return "\n".join(texts).strip(), usage, errors


def run_opencode_multimodal(
    prompt: str,
    files: Iterable[str | Path],
    *,
    model: str | None = None,
    timeout: int = 120,
    cache: JsonCache | None = None,
    namespace: str = "media",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Safely invoke ``opencode run`` in an isolated directory with validated image attachments."""
    validated_files: list[str] = []
    for f in files:
        check = inspect_image_file(f)
        if not check["ok"]:
            return {
                "status": "unavailable",
                "error": check["error"],
                "model": None,
                "provider": None,
                "text": "",
                "usage": [],
            }
        validated_files.append(str(Path(f).resolve()))

    if not validated_files:
        return {
            "status": "unavailable",
            "error": "no verified image files to inspect",
            "model": None,
            "provider": None,
            "text": "",
            "usage": [],
        }

    executable, resolved_model, unsafe_reason = resolve_opencode_config(model)
    provider = resolved_model.split("/", 1)[0] if "/" in resolved_model else None
    if unsafe_reason or not executable:
        return {
            "status": "unavailable",
            "error": unsafe_reason or "opencode unavailable",
            "model": resolved_model,
            "provider": provider,
            "text": "",
            "usage": [],
        }

    cache_key: str | None = None
    if cache is not None:
        digest = hashlib.sha256()
        for part in (resolved_model, PROMPT_VERSION, prompt):
            digest.update(part.encode("utf-8", "replace"))
            digest.update(b"\0")
        for fpath in validated_files:
            digest.update(hashlib.sha256(Path(fpath).read_bytes()).hexdigest().encode("ascii"))
            digest.update(b"\0")
        cache_key = digest.hexdigest()
        cached = cache.get(namespace, cache_key)
        if cached is not None:
            return {**cached, "cached": True}

    command = [executable, "run", "--format", "json", "--archived", "--model", resolved_model]
    for fpath in validated_files:
        command.extend(["--file", fpath])
    command.append(prompt)

    try:
        with tempfile.TemporaryDirectory(prefix="opencode_media_") as isolated_cwd:
            completed = subprocess.run(
                command,
                cwd=isolated_cwd,
                env=sanitized_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "status": "error",
            "error": redact_secrets(f"{type(exc).__name__}: {exc}"),
            "model": resolved_model,
            "provider": provider,
            "text": "",
            "usage": [],
        }

    text, usage, errors = _parse_opencode_json_events(completed.stdout)
    status = "ok" if completed.returncode == 0 and text else "error"
    if status != "ok" and not errors:
        stderr_tail = (completed.stderr or "").strip()[-500:]
        errors.append(stderr_tail or f"exit code {completed.returncode}")

    result = {
        "status": status,
        "error": redact_secrets("; ".join(errors)[-1000:]) if errors else None,
        "model": resolved_model,
        "provider": provider,
        "text": text,
        "usage": usage,
        "metadata": metadata or {},
    }
    if status == "ok" and cache is not None and cache_key is not None:
        cache.put(namespace, cache_key, result)
    return result


def _display_path(path: Path, dataset_root: Path | None) -> str:
    if dataset_root is not None:
        try:
            return path.resolve().relative_to(dataset_root.resolve()).as_posix()
        except ValueError:
            pass
    return str(path)


def _fallback(
    paths: list[Path],
    ad: dict[str, Any] | None,
    reason: str,
    *,
    dataset_root: Path | None = None,
    inspected: list[dict[str, Any]] | None = None,
    frames: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": redact_secrets(reason),
        "model": None,
        "provider": None,
        "summary": "Visual inspection unavailable; no claim is made about unseen media.",
        "opening": None,
        "on_screen_text": [],
        "details": [],
        "cta": (ad or {}).get("cta"),
        "recommendation": None,
        "files": [_display_path(p, dataset_root) for p in paths],
        "frames": frames or [],
        "inspected": inspected or [],
    }


def _invoke_multimodal(
    runtime: Any,
    prompt: str,
    files: list[str],
    *,
    cache: JsonCache | None,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    if runtime is not None:
        result = runtime.run(prompt, files, namespace="media", metadata=metadata)
        if isinstance(result, dict) and result.get("error"):
            result = {**result, "error": redact_secrets(str(result["error"]))}
        return result
    return run_opencode_multimodal(prompt, files, cache=cache, namespace="media", metadata=metadata)


def _build_media_prompt(source_display: str, files: list[str], timestamp_map: dict[str, str | None]) -> str:
    mapping_lines = "\n".join(
        f"- {Path(file).name}: {'image' if timestamp_map.get(Path(file).name) is None else 'frame at ' + str(timestamp_map[Path(file).name])}"
        for file in files
    )
    return (
        f"{MEDIA_PROMPT}\nMedia file: {source_display}\n"
        f"Files and source times:\n{mapping_lines}\n"
        "Return the JSON object now."
    )


def _parse_description(result: dict[str, Any], default_timestamp: str | None) -> dict[str, Any]:
    description = extract_json_object(result.get("text", ""))
    if not description:
        description = {
            "summary": str(result.get("text") or "")[:1000],
            "opening": None,
            "on_screen_text": [],
            "details": [{"timestamp": default_timestamp, "description": str(result.get("text") or "")[:500]}]
            if result.get("text")
            else [],
            "cta": None,
            "recommendation": None,
        }
    return description


def _inspect_single_media(
    path: Path,
    *,
    source_display: str,
    ffmpeg: str | None,
    ffprobe: str | None,
    frame_root: Path,
    runtime: Any,
    cache: JsonCache | None,
    ad_id: str | None,
    segments: Iterable[dict[str, Any]] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not path.is_file():
        return {
            "path": str(path),
            "source_path": source_display,
            "kind": "missing",
            "status": "missing",
            "reason": "media file not found",
        }, []

    suffix = path.suffix.lower()
    extracted_frames: list[dict[str, Any]] = []
    file_metadata: dict[str, Any] = {}

    if suffix in IMAGE_SUFFIXES:
        kind = "image"
        img_info = inspect_image_file(path)
        if not img_info["ok"]:
            return {
                "path": str(path),
                "source_path": source_display,
                "kind": kind,
                "status": "unavailable",
                "reason": img_info["error"],
            }, []
        file_metadata = {k: img_info[k] for k in ("format", "width", "height", "mode", "bytes")}
        files = [str(path)]
        timestamp_map: dict[str, str | None] = {path.name: None}
        timestamps: list[str] = []
    elif suffix in VIDEO_SUFFIXES:
        kind = "video"
        if not ffmpeg:
            return {
                "path": str(path),
                "source_path": source_display,
                "kind": kind,
                "status": "unavailable",
                "reason": "ffmpeg not available",
            }, []
        outdir = frame_root / f"{path.stem}-{_short_hash(str(path))}"
        frames = extract_frames(ffmpeg, ffprobe, path, outdir, segments=segments)
        if not frames:
            return {
                "path": str(path),
                "source_path": source_display,
                "kind": kind,
                "status": "unavailable",
                "reason": "frame extraction failed",
            }, []
        duration = probe_video_duration(path, ffmpeg=ffmpeg, ffprobe=ffprobe)
        file_metadata = {
            "duration_sec": round(duration, 3) if duration is not None else None,
            "frame_count": len(frames),
            "bytes": path.stat().st_size,
        }
        files = [f["path"] for f in frames]
        timestamp_map = {Path(f["path"]).name: f["timestamp"] for f in frames}
        timestamps = [f["timestamp"] for f in frames]
        extracted_frames = [{"source": path.name, "source_path": source_display, **f} for f in frames]
    else:
        return {
            "path": str(path),
            "source_path": source_display,
            "kind": "unknown",
            "status": "unavailable",
            "reason": f"unsupported media type: {suffix or 'none'}",
        }, []

    prompt = _build_media_prompt(source_display, files, timestamp_map)
    result = _invoke_multimodal(
        runtime,
        prompt,
        files,
        cache=cache,
        metadata={"ad_id": ad_id, "media": source_display, "kind": kind},
    )
    if result.get("status") != "ok":
        return {
            "path": str(path),
            "source_path": source_display,
            "kind": kind,
            "status": result.get("status") or "error",
            "reason": redact_secrets(result.get("error") or "multimodal inspection failed"),
            "model": result.get("model"),
            "metadata": file_metadata,
            "files": files,
            "timestamps": timestamps,
        }, extracted_frames

    description = _parse_description(result, timestamps[0] if timestamps else None)
    return {
        "path": str(path),
        "source_path": source_display,
        "kind": kind,
        "status": "inspected",
        "model": result.get("model"),
        "metadata": file_metadata,
        "files": files,
        "timestamp_map": timestamp_map,
        "timestamps": timestamps,
        "description": description,
    }, extracted_frames


def inspect_media_paths(
    paths: Iterable[str | Path],
    *,
    runtime: Any = None,
    cache: JsonCache | None = None,
    frame_root: Path | None = None,
    ad: dict[str, Any] | None = None,
    segments: Iterable[dict[str, Any]] | None = None,
    dataset_root: Path | None = None,
) -> dict[str, Any]:
    """Inspect a sequence of local image/video paths and return evidence-backed descriptions."""
    path_list = [Path(p) for p in paths]
    if not path_list:
        return _fallback([], ad, "no media path in the ad catalog", dataset_root=dataset_root)

    effective_frame_root = frame_root or (cache.root / "frames" if cache is not None else Path(tempfile.mkdtemp(prefix="campaign_frames_")))
    ffmpeg, ffprobe = find_ffmpeg()

    inspected: list[dict[str, Any]] = []
    combined_details: list[dict[str, Any]] = []
    combined_text: list[str] = []
    summaries: list[str] = []
    openings: list[str] = []
    recommendations: list[str] = []
    ctas: list[str] = []
    frames_all: list[dict[str, Any]] = []
    used_models: list[str] = []

    for path in path_list:
        source_display = _display_path(path, dataset_root)
        entry, extracted = _inspect_single_media(
            path,
            source_display=source_display,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
            frame_root=effective_frame_root,
            runtime=runtime,
            cache=cache,
            ad_id=(ad or {}).get("ad_id"),
            segments=segments,
        )
        frames_all.extend(extracted)
        inspected.append(entry)
        if entry.get("status") != "inspected":
            continue

        if entry.get("model"):
            used_models.append(str(entry["model"]))
        description = entry.get("description") or {}
        summary = str(description.get("summary") or "").strip()
        if summary:
            summaries.append(f"[{source_display}] {summary}")
        opening = description.get("opening")
        if opening:
            openings.append(str(opening))
        text = description.get("on_screen_text") or []
        if isinstance(text, list):
            combined_text.extend(str(x) for x in text if x)
        details = description.get("details") or []
        if isinstance(details, list):
            for detail in details:
                if isinstance(detail, dict):
                    merged = dict(detail)
                    merged.setdefault("source", path.name)
                    merged["source_path"] = source_display
                    if entry.get("kind") == "image":
                        merged.setdefault("timestamp", None)
                    combined_details.append(merged)
        cta = description.get("cta")
        if cta:
            ctas.append(str(cta))
        recommendation = description.get("recommendation")
        if recommendation:
            recommendations.append(str(recommendation))

    inspected_count = sum(1 for item in inspected if item.get("status") == "inspected")
    reasons = [str(item.get("reason")) for item in inspected if item.get("reason")]
    combined_reason = "; ".join(dict.fromkeys(reasons)) or None
    if inspected_count == 0:
        return _fallback(
            path_list,
            ad,
            combined_reason or "no creative could be inspected with the configured runtime",
            dataset_root=dataset_root,
            inspected=inspected,
            frames=frames_all,
        )

    active_model = used_models[0] if used_models else getattr(runtime, "model", None)
    provider = active_model.split("/", 1)[0] if active_model and "/" in active_model else None
    return {
        "status": "inspected" if inspected_count == len(inspected) else "partial",
        "reason": None if inspected_count == len(inspected) else combined_reason,
        "model": active_model,
        "provider": provider,
        "summary": " ".join(summaries)[:2400],
        "opening": openings[0] if openings else None,
        "on_screen_text": list(dict.fromkeys(combined_text))[:40],
        "details": combined_details[:64],
        "cta": ctas[0] if ctas else (ad or {}).get("cta"),
        "recommendation": recommendations[0] if recommendations else None,
        "files": [_display_path(p, dataset_root) for p in path_list],
        "frames": frames_all,
        "inspected": inspected,
    }


def inspect_ad(
    corpus: Any,
    ad: dict[str, Any],
    runtime: Any = None,
    cache: JsonCache | None = None,
    frame_root: Path | None = None,
    *,
    segments: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inspect all media entries associated with an ad catalog row."""
    dataset_root = Path(corpus.dataset).resolve() if corpus is not None and getattr(corpus, "dataset", None) else None
    raw_media = ad.get("media_path")
    if raw_media:
        paths = split_media_paths(raw_media, dataset_root=dataset_root)
        if not paths and str(raw_media).strip():
            return _fallback([], ad, "no valid in-scope media paths in the ad catalog", dataset_root=dataset_root)
    elif corpus is not None and hasattr(corpus, "media_files"):
        paths = corpus.media_files(ad.get("ad_id"))
    else:
        paths = []
    return inspect_media_paths(
        paths,
        runtime=runtime,
        cache=cache,
        frame_root=frame_root,
        ad=ad,
        segments=segments,
        dataset_root=dataset_root,
    )


def media_prompt_version() -> str:
    return PROMPT_VERSION


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
