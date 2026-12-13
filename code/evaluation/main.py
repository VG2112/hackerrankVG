"""Run deterministic output-contract, evidence, and allocation checks."""

import csv
import importlib.util
import json
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"
OUTPUT = ROOT / "output.csv"
REPORT = Path(__file__).resolve().parent / "evaluation.md"
USAGE = Path(__file__).resolve().parent / "usage_report.md"
TRACE = Path(__file__).resolve().parent / "scored-agent-traces.jsonl"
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


def load_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_array(value):
    try:
        result = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return None
    return result if isinstance(result, list) else None


def normalized_allocations(value):
    allocations = parse_array(value)
    if allocations is None:
        return None
    try:
        return sorted(
            (
                item["ad_variant_id"],
                item["scope"]["scope_id"],
                round(float(item["allocation_usd"]), 2),
            )
            for item in allocations
        )
    except (KeyError, TypeError, ValueError):
        return None


def table_ids(database, table, column):
    connection = sqlite3.connect(DATA / database)
    try:
        return {
            row[0]
            for row in connection.execute(f'SELECT "{column}" FROM "{table}"')
        }
    finally:
        connection.close()


def main():
    requests = {row["case_id"]: row for row in load_csv(DATA / "marketing_requests.csv")}
    rows = load_csv(OUTPUT)
    spec = importlib.util.spec_from_file_location(
        "campaign_agent", ROOT / "code" / "main.py"
    )
    agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent)
    worked = {
        row["case_id"]: row
        for row in load_csv(DATA / "sample_output.csv")
    }
    sample_mismatches = []
    for sample_request in load_csv(DATA / "sample_marketing_requests.csv"):
        for field in (
            "budget_usd",
            "outcome_value_usd",
            "incentive_cost_usd",
            "secondary_limit_pct",
        ):
            if sample_request[field] == "":
                sample_request[field] = None
        generated = agent.generate_case(sample_request)
        expected = worked.get(sample_request["case_id"])
        if (
            expected is None
            or normalized_allocations(generated["allocations_json"])
            != normalized_allocations(expected["allocations_json"])
        ):
            sample_mismatches.append(sample_request["case_id"])
    scope_db = sqlite3.connect(DATA / "case_scopes.sqlite")
    scope_db.row_factory = sqlite3.Row
    scopes_by_case = {}
    scopes_by_id = {}
    for row in scope_db.execute("SELECT * FROM case_scopes"):
        scope = dict(row)
        scopes_by_id[scope["scope_id"]] = scope
        if scope["case_id"]:
            scopes_by_case.setdefault(scope["case_id"], {})[scope["scope_id"]] = scope
    scope_db.close()

    ads_db = sqlite3.connect(DATA / "ads.sqlite")
    ads = {
        row[0]: (row[1], row[2])
        for row in ads_db.execute("SELECT ad_id, campaign_id, ad_source FROM ads")
    }
    ads_db.close()

    known_ids = {
        "case_id": set(requests),
        "scope_id": table_ids("case_scopes.sqlite", "case_scopes", "scope_id"),
        "ad_id": table_ids("ads.sqlite", "ads", "ad_id"),
        "delivery_id": table_ids("delivery_report.sqlite", "delivery_report", "delivery_id"),
        "outcome_report_id": table_ids("outcome_reports.sqlite", "outcome_reports", "report_id"),
        "secondary_report_id": table_ids("secondary_reports.sqlite", "secondary_reports", "report_id"),
        "limit_id": table_ids("ad_limits.sqlite", "ad_limits", "limit_id"),
        "comparison_id": table_ids("ab_tests.sqlite", "ab_tests", "comparison_id"),
        "segment_report_id": table_ids("video_segment_metrics.sqlite", "video_segment_metrics", "segment_report_id"),
    }
    source_ids = set().union(*known_ids.values())

    results = []
    trace = []
    for row in rows:
        case_id = row.get("case_id", "")
        request = requests.get(case_id)
        issues = []
        parsed = {}
        if not request:
            issues.append("case ID is not in the scored request file")
        for field in HEADER[1:]:
            if field.endswith("_json"):
                parsed[field] = parse_array(row.get(field))
                if parsed[field] is None:
                    issues.append(f"{field} must be a JSON array")

        if request and all(parsed.get(field) is not None for field in HEADER if field.endswith("_json")):
            budget = float(request["budget_usd"])
            allocations = parsed["allocations_json"]
            metrics = parsed["decision_metrics_json"]
            refs = parsed["evidence_refs_json"]
            total = sum(float(item.get("allocation_usd", 0)) for item in allocations)
            if total > budget + 0.01:
                issues.append(f"rollout spend ${total:.2f} exceeds budget ${budget:.2f}")
            try:
                leftover = float(row["unallocated_budget_usd"])
                if abs(budget - total - leftover) > 0.02:
                    issues.append("unallocated budget does not reconcile to budget minus allocations")
            except (TypeError, ValueError):
                issues.append("unallocated budget is not numeric")

            expected_metrics = {
                (item.get("ad_variant_id"), item.get("scope", {}).get("scope_id")): item
                for item in metrics
            }
            scope_totals = {}
            ad_totals = {}
            for allocation in allocations:
                ad_id = allocation.get("ad_variant_id")
                scope_id = allocation.get("scope", {}).get("scope_id")
                amount = float(allocation.get("allocation_usd", 0))
                scope = scopes_by_case.get(case_id, {}).get(scope_id)
                if scope is None or scope["eligible"] != 1:
                    issues.append(f"{scope_id} is not an eligible scope for this case")
                if ad_id not in ads or ads[ad_id][0] != request["campaign_id"] or ads[ad_id][1] != "campaign":
                    issues.append(f"{ad_id} is not a client ad for {request['campaign_id']}")
                metric = expected_metrics.get((ad_id, scope_id))
                if metric is None:
                    issues.append(f"no decision metrics accompany {ad_id} in {scope_id}")
                elif (
                    metric.get("primary", {}).get("status") not in ("confirmed", "projected")
                    or metric.get("secondary", {}).get("status") != "confirmed"
                    or metric.get("secondary", {}).get("meets_limit") is not True
                ):
                    issues.append(f"{ad_id} in {scope_id} lacks confirmed primary and secondary evidence")
                scope_totals[scope_id] = scope_totals.get(scope_id, 0) + amount
                ad_totals[(scope_id, ad_id)] = ad_totals.get((scope_id, ad_id), 0) + amount

            for scope_id, spent in scope_totals.items():
                maximum = scopes_by_id[scope_id]["max_spend_usd"]
                if maximum is not None and spent > float(maximum) + 0.01:
                    issues.append(f"{scope_id} allocation exceeds scope cap")
            for (scope_id, ad_id), spent in ad_totals.items():
                connection = sqlite3.connect(DATA / "ad_limits.sqlite")
                limit = connection.execute(
                    """SELECT max_spend_usd FROM ad_limits
                       WHERE scope_id=? AND ad_id=? AND effective_on<=? AND reported_on<=?
                       AND max_spend_usd IS NOT NULL
                       ORDER BY effective_on DESC, reported_on DESC LIMIT 1""",
                    (scope_id, ad_id, request["as_of"], request["as_of"]),
                ).fetchone()
                connection.close()
                if limit and spent > float(limit[0]) + 0.01:
                    issues.append(f"{ad_id} in {scope_id} exceeds its ad-specific spend cap")

            for ref in refs:
                source_id = ref.get("source_id")
                if source_id not in source_ids:
                    issues.append(f"evidence source {source_id} was not found in supplied records")
            if not row.get("rationale", "").strip():
                issues.append("rationale is empty")

        verdict = "PASS" if not issues else "FAIL"
        results.append((case_id, verdict, issues))
        trace.append(json.dumps({
            "case_id": case_id,
            "request": request,
            "verdict": verdict,
            "issues": issues,
            "plan": {
                field: parsed.get(field)
                for field in (
                    "allocations_json",
                    "decision_metrics_json",
                    "creative_recommendations_json",
                    "comparisons_json",
                    "evidence_refs_json",
                )
            },
            "unallocated_budget_usd": row.get("unallocated_budget_usd"),
            "rationale": row.get("rationale"),
        }, ensure_ascii=False, separators=(",", ":")))

    output_ids = [row.get("case_id") for row in rows]
    missing = sorted(set(requests) - set(output_ids))
    duplicate = sorted({case_id for case_id in output_ids if output_ids.count(case_id) > 1})
    coverage_issues = []
    if rows and list(rows[0].keys()) != HEADER:
        coverage_issues.append("CSV header does not match the required output contract")
    if len(rows) != len(requests):
        coverage_issues.append(f"expected {len(requests)} rows; found {len(rows)}")
    if missing:
        coverage_issues.append(f"missing case IDs: {', '.join(missing)}")
    if duplicate:
        coverage_issues.append(f"duplicate case IDs: {', '.join(duplicate)}")

    passed = sum(verdict == "PASS" for _, verdict, _ in results)
    lines = [
        "# Evaluation Report",
        "",
        "Automated checks cover output shape, case coverage, budget arithmetic, eligible scopes, "
        "client campaign ads, accompanying confirmed decision metrics, available evidence IDs, "
        "and scope/ad spend caps. These checks do not replace human review of claim accuracy, "
        "comparability, creative interpretation, or special-case business rules.",
        "",
        f"- Requests: {len(requests)}",
        f"- Output rows: {len(rows)}",
        f"- Per-case checks passed: {passed}",
        f"- Per-case checks failed: {len(results) - passed}",
        f"- Worked-sample allocation matches: {len(worked) - len(sample_mismatches)}/{len(worked)}",
        "",
        "## Per-case verdicts",
        "",
    ]
    for case_id, verdict, issues in results:
        detail = "; ".join(issues) if issues else "Contract and deterministic allocation checks passed."
        lines.append(f"- **{case_id}: {verdict}** — {detail}")
    if coverage_issues:
        lines.extend(["", "## File-level issues", ""])
        lines.extend(f"- {issue}" for issue in coverage_issues)
    if sample_mismatches:
        lines.extend(["", "## Worked-sample mismatches", ""])
        lines.extend(f"- {case_id}: generated allocations differ from the published worked example." for case_id in sample_mismatches)

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    TRACE.write_text("\n".join(trace) + "\n", encoding="utf-8")
    USAGE.write_text(
        "# Usage Report\n\n"
        "The solution uses deterministic Python rules and makes no hosted model calls.\n\n"
        f"- Requests in final run: {len(requests)}\n"
        "- Model providers / names: none\n"
        "- Model calls: 0\n"
        "- Input tokens: 0\n"
        "- Output tokens: 0\n"
        "- Total tokens: 0\n"
        "- Average tokens per request: 0\n"
        "- Estimated total model cost: $0.00\n"
        "- Estimated model cost per request: $0.00\n",
        encoding="utf-8",
    )
    print(
        f"Evaluated {len(rows)} output rows: {passed} passed, "
        f"{len(results) - passed} failed."
    )
    if coverage_issues:
        raise SystemExit("; ".join(coverage_issues))
    if (
        len(results) != len(requests)
        or passed != len(requests)
        or sample_mismatches
    ):
        raise SystemExit("Full-dataset evaluation did not pass.")


if __name__ == "__main__":
    main()
