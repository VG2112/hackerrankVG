#!/usr/bin/env python3
"""Runnable API for the December 2026 campaign allocation agent.

The agent reads the supplied corpus read-only, resolves every request through
the cutoff-aware planner in :mod:`campaign_agent`, optionally inspects the
actual creative files with the configured multimodal runtime, and writes the
eight-column submission CSV.  The same run appends a token/cost ledger and a
per-case trace file so the evaluator and usage report describe the run that
produced the CSV rather than a separate demonstration.

Programmatic use::

    from main import CampaignAPI

    api = CampaignAPI()
    row = api.plan_case("case_01")
    api.generate(output_path="output.csv")

Command line::

    python3 code/main.py --output output.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from campaign_agent import media as media_module
from campaign_agent import report
from campaign_agent.corpus import Corpus
from campaign_agent.model import DEFAULT_MODEL, JsonCache, ModelRuntime, UsageLedger
from campaign_agent.models import Plan, Request
from campaign_agent.planner import best_per_scope_ad, plan_request

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "dataset"
DEFAULT_REQUESTS = DEFAULT_DATASET / "marketing_requests.csv"
DEFAULT_OUTPUT = ROOT / "output.csv"
DEFAULT_RUNTIME = ROOT / ".campaign_runtime"
DEFAULT_TRACES = ROOT / "code" / "evaluation" / "traces.jsonl"
DEFAULT_USAGE = DEFAULT_RUNTIME / "usage_summary.json"
HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_requests(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _money_text(value: Any) -> str:
    """Render a finite dollar amount without a trailing ``.0``."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite money value: {value!r}")
    if abs(number) < 0.005:
        return "0"
    text = f"{number:.2f}".rstrip("0").rstrip(".")
    return text or "0"


def validate_output_row(row: dict[str, Any]) -> dict[str, Any]:
    """Enforce the published output contract before a row is serialized."""
    missing = [column for column in HEADER if column not in row]
    if missing:
        raise ValueError(f"output row is missing columns: {missing}")
    if not isinstance(row["case_id"], str) or not row["case_id"].strip():
        raise ValueError("case_id must be a non-empty string")
    for column in JSON_COLUMNS:
        value = row[column]
        if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
            raise TypeError(f"{column} must be an array of objects")
    unallocated = float(row["unallocated_budget_usd"])
    if not math.isfinite(unallocated) or unallocated < -1e-6:
        raise ValueError(f"invalid unallocated_budget_usd: {row['unallocated_budget_usd']!r}")
    if not isinstance(row["rationale"], str) or not row["rationale"].strip():
        raise ValueError("rationale must be a non-empty string")
    return row


def serialize_output_row(row: dict[str, Any]) -> list[str]:
    """Serialize exactly the published HEADER order, with contract checks."""
    validate_output_row(row)
    cells: list[str] = []
    for column in HEADER:
        value = row[column]
        if column in JSON_COLUMNS:
            cells.append(_compact(value))
        elif column == "unallocated_budget_usd":
            cells.append(_money_text(value))
        else:
            cells.append(str(value))
    return cells


class CampaignAPI:
    """One process, one corpus, one model runtime, one append-only ledger."""

    def __init__(
        self,
        dataset: str | Path = DEFAULT_DATASET,
        *,
        runtime_dir: str | Path = DEFAULT_RUNTIME,
        cache_dir: str | Path | None = None,
        model: str | None = None,
        media_enabled: bool = True,
        timeout: int = 240,
    ) -> None:
        self.dataset = Path(dataset).resolve()
        self.runtime_dir = Path(runtime_dir).resolve()
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.corpus = Corpus(self.dataset)
        self.cache = JsonCache(Path(cache_dir).resolve() if cache_dir else self.runtime_dir / "cache")
        self.ledger = UsageLedger(self.runtime_dir / "usage.jsonl")
        self.runtime = ModelRuntime(self.cache, self.ledger, model=model, timeout=timeout)
        self.media_enabled = media_enabled
        self.model = self.runtime.model
        self._ledger_offset = self._ledger_size()
        self._started_at = _utc_now()
        self._cases = 0
        self._media_cache: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ ledger
    def _ledger_size(self) -> int:
        try:
            return self.ledger.path.stat().st_size
        except OSError:
            return 0

    def _new_ledger_records(self) -> list[dict[str, Any]]:
        path = self.ledger.path
        if not path.is_file():
            return []
        with path.open("rb") as handle:
            handle.seek(self._ledger_offset)
            chunk = handle.read()
            self._ledger_offset = handle.tell()
        records: list[dict[str, Any]] = []
        for line in chunk.decode("utf-8", "replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return records

    @staticmethod
    def _model_call(record: dict[str, Any]) -> dict[str, Any]:
        model = str(record.get("model") or "")
        provider = str(record.get("provider") or (model.split("/", 1)[0] if "/" in model else "unknown"))
        return {
            "provider": provider,
            "model": model,
            "namespace": record.get("namespace"),
            "status": record.get("status", "ok"),
            "input_tokens": int(record.get("input_tokens") or 0),
            "output_tokens": int(record.get("output_tokens") or 0),
            "reasoning_tokens": int(record.get("reasoning_tokens") or 0),
            "cache_read_tokens": int(record.get("cache_read_tokens") or 0),
            "cache_write_tokens": int(record.get("cache_write_tokens") or 0),
            "cost_usd": float(record.get("cost_usd") or 0),
            "cached": record.get("kind") == "cache_hit",
        }

    def _trace_calls(self, records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        for record in records:
            if record.get("kind") in ("model_call", "cache_hit"):
                calls.append(self._model_call(record))
        return calls

    # ------------------------------------------------------------------- media
    def _creative_ad_ids(self, plan: Plan) -> list[str]:
        ids = [allocation.ad_id for allocation in plan.allocations if allocation.ad_id]
        if not ids:
            fundable = [c for c in plan.candidates if c.fundable]
            ranked = best_per_scope_ad(fundable, plan.request.objective)
            if not ranked:
                ranked = best_per_scope_ad(plan.candidates, plan.request.objective)
            ids = [candidate.ad_id for candidate in ranked[:2]]
        # Creative recommendations use at most three funded placements; inspect
        # the same set so every visual claim has a trace.
        return list(dict.fromkeys(ids))[:3]

    def _candidate_for_ad(self, plan: Plan, ad_id: str):
        for allocation in plan.allocations:
            if allocation.ad_id == ad_id:
                return allocation.candidate
        for candidate in plan.candidates:
            if candidate.ad_id == ad_id:
                return candidate
        return None

    def inspect_case_media(self, plan: Plan) -> dict[str, dict[str, Any]]:
        if not self.media_enabled:
            return {}
        result: dict[str, dict[str, Any]] = {}
        for ad_id in self._creative_ad_ids(plan):
            cached = self._media_cache.get(ad_id)
            if cached is None:
                ad = self.corpus.ad(ad_id) or {}
                candidate = self._candidate_for_ad(plan, ad_id)
                segments = (
                    self.corpus.video_segments(candidate.delivery_id, plan.request.as_of)
                    if candidate is not None
                    else []
                )
                cached = media_module.inspect_ad(
                    self.corpus,
                    ad,
                    self.runtime,
                    self.cache,
                    self.cache.root / "frames",
                    segments=segments,
                )
                self._media_cache[ad_id] = cached
            result[ad_id] = cached
        return result

    @staticmethod
    def _media_trace(ad_id: str, info: dict[str, Any]) -> dict[str, Any]:
        files = info.get("files") or []
        frames = info.get("frames") or []
        details = info.get("details") or []
        return {
            "ad_id": ad_id,
            "status": info.get("status"),
            "model": info.get("model"),
            "provider": info.get("provider"),
            "file_count": len(files),
            "files": files[:8],
            "frame_count": len(frames),
            "frames": [
                {
                    "source": frame.get("source"),
                    "timestamp": frame.get("timestamp"),
                    "path": frame.get("path"),
                }
                for frame in frames[:12]
            ],
            "details": details[:8],
            "on_screen_text": (info.get("on_screen_text") or [])[:8],
            "summary": (info.get("summary") or "")[:600],
            "reason": info.get("reason"),
        }

    # -------------------------------------------------------------------- plan
    def plan_case(self, case_id: str | dict[str, str]) -> dict[str, Any]:
        """Return the output row, the plan, media evidence, and the run trace."""
        request_row = case_id if isinstance(case_id, dict) else None
        if request_row is None:
            if not hasattr(self, "_requests_path"):
                self._requests_path = DEFAULT_REQUESTS
            if not hasattr(self, "_request_index"):
                self._request_index = {
                    row["case_id"]: row for row in _read_requests(self._requests_path)
                }
            request_row = self._request_index.get(str(case_id))
            if request_row is None:
                raise KeyError(f"unknown case: {case_id}")
        request = Request.from_mapping(request_row)
        started = _utc_now()
        plan = plan_request(self.corpus, request)
        media_info = self.inspect_case_media(plan)
        row = report.output_row(plan, self.corpus, media_info)
        calls = self._trace_calls(self._new_ledger_records())
        trace = {
            "case_id": request.case_id,
            "campaign_id": request.campaign_id,
            "as_of": request.as_of,
            "objective": request.objective,
            "budget_usd": request.budget_usd,
            "started_at": started,
            "finished_at": _utc_now(),
            "runtime": {
                "tool": "opencode",
                "model": self.model,
                "provider": self.model.split("/", 1)[0] if "/" in self.model else None,
                "media_enabled": self.media_enabled,
            },
            "model_calls": calls,
            "media_inspections": [
                self._media_trace(ad_id, info) for ad_id, info in media_info.items()
            ],
            "plan": plan.trace,
            "allocation_summary": {
                "allocated_usd": plan.spent,
                "unallocated_usd": plan.unallocated,
                "allocations": [
                    {"ad_id": a.ad_id, "scope_id": a.scope_id, "amount_usd": a.amount}
                    for a in plan.allocations
                ],
            },
        }
        self._cases += 1
        return {"row": row, "plan": plan, "media": media_info, "trace": trace}

    # ---------------------------------------------------------------- generate
    def generate(
        self,
        *,
        requests_path: str | Path = DEFAULT_REQUESTS,
        output_path: str | Path = DEFAULT_OUTPUT,
        traces_path: str | Path = DEFAULT_TRACES,
        usage_path: str | Path = DEFAULT_USAGE,
        limit: int | None = None,
        case_ids: Iterable[str] | None = None,
        resume: bool = False,
        quiet: bool = False,
    ) -> dict[str, Any]:
        requests_path = Path(requests_path).resolve()
        self._requests_path = requests_path
        self._request_index = {row["case_id"]: row for row in _read_requests(requests_path)}
        rows = list(self._request_index.values())
        wanted = set(case_ids or [])
        if wanted:
            rows = [row for row in rows if row["case_id"] in wanted]
        if limit is not None:
            rows = rows[:limit]

        output_path = Path(output_path).resolve()
        traces_path = Path(traces_path).resolve()
        usage_path = Path(usage_path).resolve()
        traces_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        completed_rows: list[dict[str, Any]] = []
        completed_traces: list[dict[str, Any]] = []
        if resume and output_path.is_file() and traces_path.is_file():
            with output_path.open("r", encoding="utf-8", newline="") as handle:
                existing = list(csv.DictReader(handle))
            done = {row.get("case_id") for row in existing}
            wanted_ids = {row["case_id"] for row in rows}
            if done & wanted_ids:
                completed_rows = [row for row in existing if row.get("case_id") in wanted_ids]
                for line in traces_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        trace = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if trace.get("case_id") in wanted_ids:
                        completed_traces.append(trace)
                done_ids = {row["case_id"] for row in completed_rows}
                rows = [row for row in rows if row["case_id"] not in done_ids]
                if not quiet:
                    print(f"resume: keeping {len(completed_rows)} completed case(s)", file=sys.stderr)

        new_rows: list[dict[str, Any]] = []
        new_traces: list[dict[str, Any]] = []
        started = time.monotonic()
        for index, request_row in enumerate(rows, 1):
            case_id = request_row["case_id"]
            try:
                result = self.plan_case(request_row)
            except Exception as exc:  # keep the run observable and resumable
                trace = {
                    "case_id": case_id,
                    "error": f"{type(exc).__name__}: {exc}",
                    "model_calls": [],
                    "media_inspections": [],
                    "finished_at": _utc_now(),
                }
                if not quiet:
                    print(f"[{index}/{len(rows)}] {case_id} ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
                new_traces.append(trace)
                continue
            new_rows.append(result["row"])
            new_traces.append(result["trace"])
            if not quiet:
                allocated = result["plan"].spent
                print(
                    f"[{index}/{len(rows)}] {case_id} {request_row.get('objective')} "
                    f"allocated=${allocated:.2f} media={len(result['media'])}",
                    file=sys.stderr,
                )

        all_rows = completed_rows + new_rows
        all_traces = completed_traces + new_traces
        self._write_output(output_path, all_rows)
        self._write_jsonl(traces_path, all_traces)
        summary = self.write_usage_summary(usage_path, all_traces, len(all_rows))
        if not quiet:
            elapsed = time.monotonic() - started
            print(
                f"wrote {len(all_rows)} row(s) to {output_path} in {elapsed:.1f}s; "
                f"traces={traces_path}; usage={usage_path}",
                file=sys.stderr,
            )
        return {
            "rows": all_rows,
            "traces": all_traces,
            "output_path": str(output_path),
            "traces_path": str(traces_path),
            "usage_path": str(usage_path),
            "usage": summary,
        }

    @staticmethod
    def _write_output(path: Path, rows: list[dict[str, Any]]) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(HEADER)
            for row in rows:
                writer.writerow(serialize_output_row(row))
        tmp.replace(path)

    @staticmethod
    def _write_jsonl(path: Path, traces: list[dict[str, Any]]) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            for trace in traces:
                handle.write(json.dumps(trace, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")
        tmp.replace(path)

    def write_usage_summary(
        self,
        path: Path,
        traces: list[dict[str, Any]],
        request_count: int,
    ) -> dict[str, Any]:
        models: dict[str, dict[str, Any]] = {}
        cache_hits = 0
        for trace in traces:
            for call in trace.get("model_calls") or []:
                key = str(call.get("model") or "unknown")
                bucket = models.setdefault(
                    key,
                    {
                        "provider": call.get("provider"),
                        "model": key,
                        "calls": 0,
                        "cached_calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "reasoning_tokens": 0,
                        "cache_read_tokens": 0,
                        "cache_write_tokens": 0,
                        "cost_usd": 0.0,
                    },
                )
                bucket["calls"] += 1
                if call.get("cached"):
                    bucket["cached_calls"] += 1
                    cache_hits += 1
                    continue
                bucket["input_tokens"] += int(call.get("input_tokens") or 0)
                bucket["output_tokens"] += int(call.get("output_tokens") or 0)
                bucket["reasoning_tokens"] += int(call.get("reasoning_tokens") or 0)
                bucket["cache_read_tokens"] += int(call.get("cache_read_tokens") or 0)
                bucket["cache_write_tokens"] += int(call.get("cache_write_tokens") or 0)
                bucket["cost_usd"] = round(bucket["cost_usd"] + float(call.get("cost_usd") or 0), 8)
        totals = {
            "calls": sum(b["calls"] for b in models.values()),
            "cached_calls": cache_hits,
            "input_tokens": sum(b["input_tokens"] for b in models.values()),
            "output_tokens": sum(b["output_tokens"] for b in models.values()),
            "reasoning_tokens": sum(b["reasoning_tokens"] for b in models.values()),
            "cache_read_tokens": sum(b["cache_read_tokens"] for b in models.values()),
            "cache_write_tokens": sum(b["cache_write_tokens"] for b in models.values()),
            "cost_usd": round(sum(b["cost_usd"] for b in models.values()), 8),
        }
        totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"] + totals["reasoning_tokens"]
        payload = {
            "run_started_at": self._started_at,
            "run_finished_at": _utc_now(),
            "requests_path": str(getattr(self, "_requests_path", DEFAULT_REQUESTS)),
            "request_count": request_count,
            "model": self.model,
            "models": list(models.values()),
            "totals": totals,
            "avg_tokens_per_request": round(totals["total_tokens"] / request_count, 2) if request_count else 0.0,
            "avg_cost_per_request_usd": round(totals["cost_usd"] / request_count, 8) if request_count else 0.0,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        tmp.replace(path)
        return payload

    def close(self) -> None:
        self.corpus.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the December 2026 campaign allocation CSV.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="dataset directory (read-only)")
    parser.add_argument("--requests", default=str(DEFAULT_REQUESTS), help="request CSV")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="submission CSV path")
    parser.add_argument("--traces", default=str(DEFAULT_TRACES), help="per-case JSONL trace path")
    parser.add_argument("--usage", default=str(DEFAULT_USAGE), help="run usage summary JSON path")
    parser.add_argument("--runtime-dir", default=str(DEFAULT_RUNTIME), help="cache and ledger directory")
    parser.add_argument("--model", default=os.environ.get("CAMPAIGN_MODEL", DEFAULT_MODEL), help="OpenCode multimodal model")
    parser.add_argument("--timeout", type=int, default=240, help="per media model call timeout in seconds")
    parser.add_argument("--limit", type=int, default=None, help="only the first N requests (development)")
    parser.add_argument("--case", action="append", default=None, help="only the named case (repeatable)")
    parser.add_argument("--resume", action="store_true", help="keep completed rows and continue")
    parser.add_argument("--no-media", action="store_true", help="skip creative inspection (tests only; not submission-ready)")
    parser.add_argument("--quiet", action="store_true", help="suppress progress output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    api = CampaignAPI(
        dataset=args.dataset,
        runtime_dir=args.runtime_dir,
        model=args.model,
        media_enabled=not args.no_media,
        timeout=args.timeout,
    )
    try:
        result = api.generate(
            requests_path=args.requests,
            output_path=args.output,
            traces_path=args.traces,
            usage_path=args.usage,
            limit=args.limit,
            case_ids=args.case,
            resume=args.resume,
            quiet=args.quiet,
        )
    finally:
        api.close()
    totals = result["usage"]["totals"]
    print(
        json.dumps(
            {
                "rows": len(result["rows"]),
                "output": result["output_path"],
                "traces": result["traces_path"],
                "usage": result["usage_path"],
                "model_calls": totals["calls"],
                "cached_calls": totals["cached_calls"],
                "total_tokens": totals["total_tokens"],
                "cost_usd": totals["cost_usd"],
            },
            separators=(",", ":"),
        ),
        file=sys.stdout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
