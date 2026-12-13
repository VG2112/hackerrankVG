"""Runtime integration with the configured multimodal model.

The challenge environment provides the OpenCode CLI.  The agent shells out to
``opencode run --format json`` so the exact runtime model, token receipts and
cost fields are preserved.  When the CLI or a media decoder is unavailable the
caller receives an explicit ``unavailable`` status; it is never presented as a
visual inspection.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Iterable

DEFAULT_MODEL = "opencode/nemotron-3.5-super-vl-free"
PROMPT_VERSION = "media-v2"
MEDIA_PROMPT = """You are inspecting an advertising creative for a campaign planner.
Return ONLY a JSON object, with no markdown fences, using this shape:
{
  "summary": "one or two factual sentences",
  "opening": "what a viewer sees or hears first, or null",
  "on_screen_text": ["exact text visible, or []"],
  "details": [{"timestamp": "0.0s or null", "description": "factual visual detail"}],
  "cta": "visible call to action, or null",
  "recommendation": "one concrete edit or thing to keep, or null"
}
Use only what is visible in the supplied files. Do not invent brands, text, or
timestamps. The image filenames state their source timestamp for video frames.
"""


def _sha(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8", "replace"))
        digest.update(b"\0")
    return digest.hexdigest()


class JsonCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def get(self, namespace: str, key: str) -> dict[str, Any] | None:
        path = self.root / namespace / f"{key}.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, namespace: str, key: str, value: dict[str, Any]) -> None:
        path = self.root / namespace / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        tmp.replace(path)


class UsageLedger:
    """Append-only receipts from the same run that produced the CSV."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(self, **payload: Any) -> None:
        with self._lock:
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n")

    def summary(self) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        calls = [r for r in records if r.get("kind") == "model_call" and r.get("status") == "ok"]
        by_model: dict[str, dict[str, Any]] = {}
        for row in calls:
            model = str(row.get("model") or "unknown")
            bucket = by_model.setdefault(
                model,
                {
                    "provider": row.get("provider"),
                    "model": model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "reasoning_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "cost_usd": 0.0,
                },
            )
            bucket["calls"] += 1
            bucket["input_tokens"] += int(row.get("input_tokens") or 0)
            bucket["output_tokens"] += int(row.get("output_tokens") or 0)
            bucket["reasoning_tokens"] += int(row.get("reasoning_tokens") or 0)
            bucket["cache_read_tokens"] += int(row.get("cache_read_tokens") or 0)
            bucket["cache_write_tokens"] += int(row.get("cache_write_tokens") or 0)
            bucket["cost_usd"] = round(bucket["cost_usd"] + float(row.get("cost_usd") or 0), 8)
        totals = {
            "calls": sum(b["calls"] for b in by_model.values()),
            "input_tokens": sum(b["input_tokens"] for b in by_model.values()),
            "output_tokens": sum(b["output_tokens"] for b in by_model.values()),
            "reasoning_tokens": sum(b["reasoning_tokens"] for b in by_model.values()),
            "cache_read_tokens": sum(b["cache_read_tokens"] for b in by_model.values()),
            "cache_write_tokens": sum(b["cache_write_tokens"] for b in by_model.values()),
            "cost_usd": round(sum(b["cost_usd"] for b in by_model.values()), 8),
        }
        totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"] + totals["reasoning_tokens"]
        return {"by_model": list(by_model.values()), "totals": totals, "cache_hits": len([r for r in records if r.get("kind") == "cache_hit"])}


class ModelRuntime:
    def __init__(self, cache: JsonCache, ledger: UsageLedger, model: str | None = None, timeout: int = 240):
        self.cache = cache
        self.ledger = ledger
        self.model = model or os.environ.get("CAMPAIGN_MODEL", DEFAULT_MODEL)
        self.timeout = timeout
        self.executable = os.environ.get("CAMPAIGN_OPENCODE") or shutil.which("opencode")

    @property
    def available(self) -> bool:
        return bool(self.executable)

    def run(
        self,
        prompt: str,
        files: Iterable[str | Path] = (),
        *,
        namespace: str = "model",
        kind: str = "model_call",
        metadata: dict[str, Any] | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        file_list = [str(Path(f).resolve()) for f in files]
        key_material = [self.model, PROMPT_VERSION, prompt]
        for path in file_list:
            try:
                key_material.append(hashlib.sha256(Path(path).read_bytes()).hexdigest())
            except OSError:
                key_material.append(path)
        key = _sha(*key_material)
        if use_cache:
            cached = self.cache.get(namespace, key)
            if cached is not None:
                self.ledger.record(kind="cache_hit", namespace=namespace, key=key, model=self.model, metadata=metadata or {})
                return {**cached, "cached": True}

        if not self.available:
            result = {
                "status": "unavailable",
                "error": "opencode executable not found",
                "model": self.model,
                "provider": self.model.split("/", 1)[0],
                "text": "",
                "usage": [],
            }
            self.ledger.record(kind="model_error", namespace=namespace, model=self.model, error=result["error"], metadata=metadata or {})
            return result

        command = [str(self.executable), "run", "--format", "json", "--model", self.model]
        for path in file_list:
            command.extend(["--file", path])
        command.append(prompt)
        env = dict(os.environ)
        env.setdefault("NO_COLOR", "1")
        try:
            completed = subprocess.run(
                command,
                cwd=str(self.cache.root),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            result = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "model": self.model,
                "provider": self.model.split("/", 1)[0],
                "text": "",
                "usage": [],
            }
            self.ledger.record(kind="model_error", namespace=namespace, model=self.model, error=result["error"], metadata=metadata or {})
            return result

        texts: list[str] = []
        usage: list[dict[str, Any]] = []
        errors: list[str] = []
        for line in completed.stdout.splitlines():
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
            if event.get("type") == "step_finish":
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
            if event.get("type") == "error":
                errors.append(str(part.get("error") or part.get("message") or line[:300]))

        text = "\n".join(texts).strip()
        status = "ok" if completed.returncode == 0 and text else "error"
        if status != "ok" and not errors:
            errors.append((completed.stderr or "").strip()[-500:] or f"exit code {completed.returncode}")
        if usage:
            self.ledger.record(
                kind="model_call",
                namespace=namespace,
                model=self.model,
                provider=self.model.split("/", 1)[0],
                status=status,
                input_tokens=usage[-1]["input_tokens"],
                output_tokens=usage[-1]["output_tokens"],
                reasoning_tokens=usage[-1]["reasoning_tokens"],
                cache_read_tokens=usage[-1]["cache_read_tokens"],
                cache_write_tokens=usage[-1]["cache_write_tokens"],
                cost_usd=usage[-1]["cost_usd"],
                metadata=metadata or {},
            )
        else:
            self.ledger.record(kind="model_error", namespace=namespace, model=self.model, status=status, error="; ".join(errors)[-500:], metadata=metadata or {})
        result = {
            "status": status,
            "error": "; ".join(errors)[-1000:] if errors else None,
            "model": self.model,
            "provider": self.model.split("/", 1)[0],
            "text": text,
            "usage": usage,
        }
        if status == "ok" and use_cache:
            self.cache.put(namespace, key, result)
        return result


def extract_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.I | re.M).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(cleaned[start : end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None
