"""Run the planner on the sample requests and audit it with independent SQL."""

from collections import Counter, defaultdict
from contextlib import closing
import csv
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import sqlite3

from creative_eval import assess_proposal, assess_recommendation
from planner import plan_campaign


DATASET = Path(__file__).resolve().parents[1] / "dataset"
AUDIT_TABLES = ("ads", "case_scopes", "delivery_report", "outcome_reports",
                "secondary_reports", "ad_limits", "ab_tests", "video_segment_metrics")


def _rows(dataset, name):
    with (dataset / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _key(item):
    return item["scope"]["scope_id"], item["ad_variant_id"]


def _money(value):
    return Decimal(str(value))


def _close_to_reference(actual, expected):
    if isinstance(expected, bool) or expected is None:
        return actual is expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return actual == expected or round(actual, 2) == expected
    return actual == expected


def _source_metrics(db, request, delivery):
    day = request["as_of"]
    outcome = db.execute("""
        SELECT * FROM outcome_reports
        WHERE delivery_id = ? AND event = ? AND stage = 'outcome' AND reported_on <= ?
        ORDER BY reported_on DESC LIMIT 1
    """, (delivery["delivery_id"], request["success_event"], day)).fetchone()
    guardrail = db.execute("""
        SELECT * FROM secondary_reports
        WHERE delivery_id = ? AND metric = ? AND reported_on <= ?
        ORDER BY reported_on DESC LIMIT 1
    """, (delivery["delivery_id"], request["secondary_metric"], day)).fetchone()
    spend = _money(delivery["spend_usd"])
    count = outcome["count"] if outcome else None
    pending = outcome and outcome["settles_on"]
    value = None
    if count is not None:
        if request["objective"] == "max_confirmed_outcomes":
            value = Fraction(count)
        elif request["objective"] == "net_value" and request["outcome_value_usd"]:
            unit = _money(request["outcome_value_usd"])
            incentive = _money(request["incentive_cost_usd"] or 0)
            value = Fraction(count * (unit - incentive) - spend)
        elif request["objective"] == "cost_per_outcome" and count:
            value = Fraction(spend) / count
    primary_status = "confirmed" if value is not None else "pending" if pending else "unavailable"
    numerator = guardrail["numerator"] if guardrail else None
    denominator = guardrail["denominator"] if guardrail else None
    rate = Fraction(100 * numerator, denominator) if numerator is not None and denominator else None
    secondary_status = ("confirmed" if rate is not None else
                        "pending" if guardrail and guardrail["settles_on"] else "unavailable")
    limit = Fraction(request["secondary_limit_pct"])
    check = None if rate is None else (
        rate <= limit if request["secondary_operator"] == "<=" else rate >= limit
    )
    return spend, count, value, primary_status, outcome, guardrail, rate, secondary_status, check


def _audit_metrics(request, db, metric, deliveries):
    """Return independent operand errors, or None for a multi-delivery option."""
    if len(deliveries) != 1:
        return None
    delivery, = deliveries
    spend, count, value, p_status, outcome, report, rate, s_status, check = _source_metrics(
        db, request, delivery
    )
    primary, secondary = metric["primary"], metric["secondary"]
    errors = []
    if (primary["operands"]["spend_usd"] is None
            or _money(primary["operands"]["spend_usd"]) != spend
            or primary["operands"]["qualifying_count"] != count
            or primary["status"] != p_status
            or primary["value"] != (float(value) if value is not None else None)
            or delivery["delivery_id"] not in primary["source_ids"]
            or (outcome and outcome["report_id"] not in primary["source_ids"])):
        errors.append({"field": "primary", "delivery": dict(delivery),
                       "outcome": dict(outcome) if outcome else None, "actual": primary})
    if (secondary["value"] != (float(rate) if rate is not None else None)
            or secondary["status"] != s_status or secondary["meets_limit"] is not check
            or (report and (report["report_id"] not in secondary["source_ids"]
                            or any(report[key] != secondary["operands"][key]
                                   for key in ("numerator", "denominator", "window_days"))))):
        errors.append({"field": "secondary", "report": dict(report) if report else None,
                       "actual": secondary})
    return errors


def _deliveries(db, request, key):
    return db.execute("""
        SELECT * FROM delivery_report WHERE scope_id = ? AND ad_id = ? AND delivery_date <= ?
    """, (*key, request["as_of"])).fetchall()


def _audit_rollout(db, request, planned):
    checks = {"budget": [], "scope_caps": [], "ad_caps": [], "eligibility": [], "funded_guardrails": []}
    budget = _money(request["budget_usd"])
    remaining = _money(planned["unallocated_budget_usd"])
    total = remaining
    sum_by_scope = defaultdict(Decimal)
    seen = set()
    for allocation in planned["allocations"]:
        scope_id, ad_id = key = _key(allocation)
        dollars = _money(allocation["allocation_usd"])
        total += dollars
        sum_by_scope[scope_id] += dollars
        if key in seen or dollars <= 0 or dollars != dollars.quantize(Decimal(".01")):
            checks["budget"].append((key, str(dollars)))
        seen.add(key)
        scope = db.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (scope_id,)).fetchone()
        ad = db.execute("SELECT * FROM ads WHERE ad_id = ?", (ad_id,)).fetchone()
        if (not scope or scope["case_id"] != request["case_id"] or scope["eligible"] != 1
                or not ad or ad["campaign_id"] != request["campaign_id"] or ad["ad_source"] != "campaign"):
            checks["eligibility"].append(key)
        limits = db.execute("""
            SELECT * FROM ad_limits WHERE scope_id = ? AND ad_id = ?
              AND reported_on <= ? AND effective_on <= ?
        """, (*key, request["as_of"], request["as_of"])).fetchall()
        if limits:
            cap = max(limits, key=lambda x: (x["effective_on"], x["reported_on"]))
            if cap["max_spend_usd"] is not None and dollars > _money(cap["max_spend_usd"]):
                checks["ad_caps"].append((key, dict(cap), str(dollars)))
            if cap["remaining_capacity"] == 0:
                checks["ad_caps"].append((key, "No remaining fulfillment capacity.", cap["limit_id"]))
        deliveries = _deliveries(db, request, key)
        if len(deliveries) != 1:
            checks["funded_guardrails"].append((key, "No independent single-delivery verification."))
        elif _source_metrics(db, request, deliveries[0])[-1] is not True:
            checks["funded_guardrails"].append(key)
    for scope_id, dollars in sum_by_scope.items():
        scope = db.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (scope_id,)).fetchone()
        if scope and scope["max_spend_usd"] is not None and dollars > _money(scope["max_spend_usd"]):
            checks["scope_caps"].append((scope_id, scope["max_spend_usd"], str(dollars)))
    if remaining < 0 or total != budget:
        checks["budget"].append((str(total), str(budget)))
    return checks


def evaluate(dataset=DATASET):
    dataset = Path(dataset)
    requests = _rows(dataset, "sample_marketing_requests.csv")
    # Run the real planner before loading the reference file.
    plans = {r["case_id"]: plan_campaign(r, dataset_dir=dataset) for r in requests}
    reference = {r["case_id"]: r for r in _rows(dataset, "sample_output.csv")}
    if plans.keys() != reference.keys():
        raise ValueError("Sample requests and worked answers have different case IDs.")
    passed, assessed, unassessed = Counter(), Counter(), Counter()
    differences = []
    withheld = []
    unresolved = set()

    def verdict(category, case, errors):
        assessed[category] += 1
        passed[category] += not errors
        if errors:
            differences.append({"case_id": case, "category": category, "differences": errors})
            unresolved.add(case)

    with closing(sqlite3.connect(":memory:", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for name in AUDIT_TABLES:
            uri = (dataset / f"{name}.sqlite").resolve().as_uri() + "?mode=ro"
            db.execute(f"ATTACH DATABASE ? AS source_{name}", (uri,))
        for request in requests:
            case = request["case_id"]
            plan, worked = plans[case], reference[case]
            cross_scope = plan["trace"]["cross_scope_summary"]
            if cross_scope and "secondary_reason" in cross_scope:
                unassessed["cross-scope secondary rate without non-overlap evidence (cases)"] += 1
                withheld.append({"case_id": case, **cross_scope})
            actual = {_key(a): a["allocation_usd"] for a in plan["allocations"]}
            expected = {_key(a): a["allocation_usd"] for a in json.loads(worked["allocations_json"])}
            errors = [(key, expected.get(key), actual.get(key))
                      for key in sorted(actual.keys() | expected.keys())
                      if actual.get(key) != expected.get(key)]
            verdict("worked allocations (cases)", case, errors)
            remaining = _money(plan["unallocated_budget_usd"])
            balance = _money(worked["unallocated_budget_usd"])
            verdict("worked balance (cases)", case,
                    [] if remaining == balance else [(str(balance), str(remaining))])
            for name, errors in _audit_rollout(db, request, plan).items():
                verdict(f"independent {name} (cases)", case, errors)

            metrics = {_key(item): item for item in plan["decision_metrics"]}
            case_metrics_ok = True
            covered = set()
            for expected_metric in json.loads(worked["decision_metrics_json"]):
                key = _key(expected_metric)
                covered.add(key)
                actual_metric = metrics.get(key)
                mismatches = []
                if actual_metric is None:
                    mismatches.append((key, "missing", expected_metric))
                else:
                    for field in ("primary", "secondary"):
                        metric = actual_metric[field]
                        for name, value in expected_metric[field].items():
                            computed = metric.get(name, metric["operands"].get(name))
                            if not _close_to_reference(computed, value):
                                mismatches.append((key, field, name, value, computed, metric["source_ids"]))
                    for field, operand in (("spend_usd", "spend_usd"),
                                           ("qualifying_outcomes", "qualifying_count")):
                        if field in expected_metric:
                            value = actual_metric["primary"]["operands"][operand]
                            if value != expected_metric[field]:
                                mismatches.append((key, field, expected_metric[field], value))
                verdict("worked metric pairs (ad/scopes)", case, mismatches)
                case_metrics_ok &= not mismatches
            verdict("worked metric pairs (cases)", case, [] if case_metrics_ok else ["See ad/scope differences."])
            for key in sorted(covered | actual.keys()):
                if key not in metrics:
                    continue
                errors = _audit_metrics(request, db, metrics[key], _deliveries(db, request, key))
                if errors is None:
                    unassessed["independent operands without one delivery (ad/scopes)"] += 1
                else:
                    verdict("independent operands and source IDs (ad/scopes)", case, errors)

            comparisons = {c["comparison_id"]: c for c in plan["comparisons"]}
            for comparison in json.loads(worked["comparisons_json"]):
                if comparison["status"] == "analyzed":
                    comparison_id = comparison["comparison_id"]
                    membership = defaultdict(set)
                    for arm in db.execute("SELECT * FROM ab_tests WHERE comparison_id = ? AND reported_on <= ?",
                                          (comparison_id, request["as_of"])):
                        membership[arm["arm_id"]].add(arm["delivery_id"])
                    analyzed = comparisons.get(comparison_id, {})
                    inferred = {r["arm_id"]: set(r["delivery_ids"]) for r in analyzed.get("arm_results", [])}
                    errors = [] if (inferred == membership and set(inferred) == set(comparison["arms"])
                                    and analyzed["status"] == "analyzed") else [comparison_id]
                    for arm in analyzed.get("arm_results", []):
                        if len(arm["delivery_ids"]) != 1:
                            unassessed["independent multi-delivery arm operands (arms)"] += 1
                            continue
                        deliveries = db.execute("SELECT * FROM delivery_report WHERE delivery_id = ?",
                                                (arm["delivery_ids"][0],)).fetchall()
                        verdict("independent completed arm operands (arms)", case,
                                _audit_metrics(request, db, arm, deliveries))
                    verdict("completed comparison membership (comparisons)", case, errors)
                else:
                    design = assess_proposal(request, plan, comparison)
                    if design is None:
                        unassessed["proposed creative/test design (proposals)"] += 1
                    else:
                        verdict("proposed creative/test design (proposals)", case, design)
                    fields = ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline")
                    expected_test = {k: comparison[k] for k in fields if k in comparison}
                    if expected_test:
                        actual_test = plan["test_feasibility"] or {}
                        errors = [(k, v, actual_test.get(k)) for k, v in expected_test.items()
                                  if not _close_to_reference(actual_test.get(k), v)]
                        verdict("worked priced-test feasibility (proposals)", case, errors)
            for recommendation in json.loads(worked["creative_recommendations_json"]):
                creative = assess_recommendation(dataset, db, request, plan, recommendation)
                if creative is None:
                    unassessed["creative recommendations (reference recommendations)"] += 1
                else:
                    verdict("creative recommendations (reference recommendations)", case, creative)
            unassessed["rationale / narrative claims (cases)"] += 1
    return {
        "cases": len(requests), "unresolved_core_cases": sorted(unresolved),
        "scorecard": {k: {"passed": passed[k], "assessed": n} for k, n in assessed.items()},
        "unassessed": dict(unassessed), "withheld_diagnostics": withheld, "differences": differences,
    }


if __name__ == "__main__":
    report = evaluate()
    print(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False))
    raise SystemExit(bool(report["unresolved_core_cases"]))
