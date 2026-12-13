"""Generate contract CSV rows and optional decision-trace JSONL."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

from creative_evidence import CreativeInspector, PROMPT_VERSION, VisionProvider, resolve_ffmpeg, sha256_file
from evidence import DEFAULT_DATASET
from planner import plan_campaign


JSON_FIELDS = {
    "allocations_json": "allocations", "decision_metrics_json": "decision_metrics",
    "creative_recommendations_json": "creative_recommendations", "comparisons_json": "comparisons",
    "evidence_refs_json": "evidence_refs",
}
FIELDS = ("case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale")


class CaseRunError(RuntimeError):
    def __init__(self, case_id, cause):
        super().__init__(f"Planning failed for {case_id}: {type(cause).__name__}")
        self.failure = {"case_id": case_id, "error_type": type(cause).__name__}


def output_row(plan):
    row = {k: plan[k] for k in ("case_id", "unallocated_budget_usd", "rationale")}
    row.update({column: json.dumps(plan[field], separators=(",", ":"), ensure_ascii=False, allow_nan=False)
                for column, field in JSON_FIELDS.items()})
    return row


def write_plans(request_file, output_file, *, dataset_dir=DEFAULT_DATASET, trace_file=None, inspector=None):
    dataset = Path(dataset_dir).resolve()
    request_path = Path(request_file).resolve()
    destinations = [Path(path).resolve() for path in (output_file, trace_file) if path is not None]
    if (len(set(destinations)) != len(destinations)
            or any(path.is_relative_to(dataset) or path == request_path for path in destinations)):
        raise ValueError("CSV and trace need distinct paths outside the supplied dataset and request file.")
    if inspector is None:
        inspector = CreativeInspector(dataset)
    plans = []
    with request_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                plans.append(plan_campaign(row, dataset_dir=dataset, creative_inspector=inspector))
            except Exception as error:
                raise CaseRunError(row["case_id"], error) from error
    with Path(output_file).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_row(plan) for plan in plans)
    if trace_file:
        with Path(trace_file).open("w", encoding="utf-8", newline="\n") as stream:
            for plan in plans:
                stream.write(json.dumps(plan, ensure_ascii=False, allow_nan=False) + "\n")
    return plans


def _git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _usage(plans):
    observations = Counter()
    providers = {}
    for plan in plans:
        trace = plan["trace"]
        observations.update(o.get("origin", "unclassified") for o in trace["creative_observations"])
        observations["catalog_record"] += sum(
            r.get("observation", {}).get("origin") == "catalog_record" for r in plan["evidence_refs"]
        )
        for event in trace["model_usage"]:
            group = providers.setdefault(event.get("model") or event["requested_model"],
                                         {"calls": 0, "input_tokens": 0, "output_tokens": 0, "failures": 0})
            group["calls"] += event["calls"]
            group["failures"] += event["status"] == "failed"
            for field in ("input_tokens", "output_tokens"):
                group[field] = (group[field] + event[field] if group[field] is not None
                                and event[field] is not None else None)
    fields = ("input_tokens", "output_tokens")
    total = {field: None if any(g[field] is None for g in providers.values())
             else sum(g[field] for g in providers.values()) for field in fields}
    calls = sum(g["calls"] for g in providers.values())
    return {"calls": calls, **total, "estimated_cost_usd": None if calls else 0,
            "by_model": providers, "observations": dict(observations)}


def _metadata(args, inspector, plans, elapsed):
    root = Path(__file__).resolve().parents[1]
    code = root / "code"
    dataset = Path(args.dataset).resolve()
    files = [*code.rglob("*.py"), *code.glob("*.json"), code / "requirements.txt"]
    inputs = [Path(args.requests).resolve(), *dataset.glob("*.sqlite"), *dataset.glob("campaign_briefs/*.md")]
    executable = resolve_ffmpeg(inspector.ffmpeg)
    version = None
    binary_hash = None
    if executable:
        process = subprocess.run([executable, "-version"], text=True, capture_output=True, timeout=20)
        if process.returncode == 0:
            version = process.stdout.splitlines()[0]
            if Path(executable).is_file():
                binary_hash = sha256_file(Path(executable))
    return {
        "command_argv": [Path(sys.executable).name, "-B", *sys.argv],
        "checkout_revision": _git(root, "rev-parse", "HEAD"),
        "code_status": (_git(root, "status", "--short", "--untracked-files=all", "--", "code") or "").splitlines(),
        "code_sha256": {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(files)},
        "input_sha256": {str(p): sha256_file(p) for p in sorted(inputs)},
        "configuration": {
            "python": platform.python_version(), "ffmpeg": version, "ffmpeg_sha256": binary_hash,
            "offline": args.offline,
            "vision_model": inspector.provider.model if inspector.provider else None,
            "prompt_version": PROMPT_VERSION, "persistent_cache": bool(inspector.cache_dir),
        },
        "duration_seconds": round(elapsed, 3), "rows": len(plans),
        "output": {"path": str(args.output.resolve()), "sha256": sha256_file(args.output)},
        "trace": {"path": str(args.trace.resolve()), "sha256": sha256_file(args.trace)} if args.trace else None,
        "usage": _usage(plans), "errors": [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--observation-cache", type=Path)
    parser.add_argument("--run-metadata", type=Path)
    parser.add_argument("--offline", action="store_true", help="Disable external providers for this run.")
    args = parser.parse_args()
    if args.observation_cache and args.observation_cache.resolve().is_relative_to(args.dataset.resolve()):
        parser.error("The observation cache must be outside the supplied dataset.")
    if args.run_metadata:
        run_path = args.run_metadata.resolve()
        if (run_path.is_relative_to(args.dataset.resolve())
                or run_path in {p.resolve() for p in (args.output, args.trace, args.requests) if p}):
            parser.error("Run metadata needs its own path outside the supplied inputs.")
    inspector = CreativeInspector(args.dataset, provider=None if args.offline else VisionProvider.from_env(),
                                  cache_dir=args.observation_cache)
    started = perf_counter()
    try:
        plans = write_plans(args.requests, args.output, dataset_dir=args.dataset, trace_file=args.trace,
                            inspector=inspector)
    except CaseRunError as error:
        if args.run_metadata:
            args.run_metadata.write_text(json.dumps({"errors": [error.failure]}, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
        raise
    elapsed = perf_counter() - started
    if args.run_metadata:
        args.run_metadata.write_text(json.dumps(_metadata(args, inspector, plans, elapsed), indent=2) + "\n",
                                     encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
