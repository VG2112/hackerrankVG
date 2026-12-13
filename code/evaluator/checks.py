"""Evaluation checks for the marketing agent."""
import json
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

from data.loader import (
    get_scopes_for_case,
    get_deliveries_for_scopes,
    get_outcome_reports_for_deliveries,
    get_secondary_reports_for_deliveries,
    get_ab_tests_for_deliveries,
    get_campaign_brief,
    get_ad_by_id,
    get_ad_limits_for_scope,
    get_video_segments_for_deliveries,
)
from agent.models import AgentOutput, Allocation, DecisionMetric, MetricStatus, Operator


@dataclass
class CheckResult:
    check_name: str
    passed: bool
    message: str
    details: Optional[Dict] = None


def load_sample_output() -> Dict[str, AgentOutput]:
    """Load sample output for comparison."""
    sample_path = Path(__file__).parent.parent.parent / "dataset" / "sample_output.csv"
    results = {}
    import csv
    with open(sample_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            case_id = row["case_id"]
            # Parse JSON fields
            output = AgentOutput(
                allocations=[Allocation(**a) for a in json.loads(row["allocations_json"])],
                unallocated_budget_usd=float(row["unallocated_budget_usd"]),
                decision_metrics=[DecisionMetric(**dm) for dm in json.loads(row["decision_metrics_json"])],
                creative_recommendations=[],  # Skip for now
                comparisons=[],  # Skip for now
                evidence_refs=[],  # Skip for now
                rationale=row["rationale"],
            )
            results[case_id] = output
    return results


def check_budget_reconciliation(output: AgentOutput, budget: float) -> CheckResult:
    """Check that allocations + unallocated = budget."""
    total_allocated = sum(a.allocation_usd for a in output.allocations)
    total = total_allocated + output.unallocated_budget_usd
    passed = abs(total - budget) < 0.01
    return CheckResult(
        check_name="budget_reconciliation",
        passed=passed,
        message=f"Budget reconciles: allocated={total_allocated:.2f}, unallocated={output.unallocated_budget_usd:.2f}, budget={budget:.2f}" if passed
        else f"Budget mismatch: allocated={total_allocated:.2f}, unallocated={output.unallocated_budget_usd:.2f}, sum={total:.2f}, budget={budget:.2f}",
        details={"allocated": total_allocated, "unallocated": output.unallocated_budget_usd, "budget": budget, "sum": total}
    )


def check_scope_eligibility(output: AgentOutput, case_id: str) -> CheckResult:
    """Check that all allocations are to eligible scopes with capacity."""
    scopes = get_scopes_for_case(case_id)
    scope_dict = {s.scope_id: s for s in scopes}

    issues = []
    for alloc in output.allocations:
        scope_id = alloc.scope.scope_id
        if scope_id not in scope_dict:
            issues.append(f"Scope {scope_id} not found for case {case_id}")
            continue
        scope = scope_dict[scope_id]
        if scope.eligible != 1:
            issues.append(f"Scope {scope_id} is not eligible (eligible={scope.eligible})")
        if scope.max_spend_usd <= 0:
            issues.append(f"Scope {scope_id} has no spend capacity (max_spend={scope.max_spend_usd})")
        if alloc.allocation_usd > scope.max_spend_usd + 0.01:
            issues.append(f"Allocation ${alloc.allocation_usd:.2f} exceeds scope cap ${scope.max_spend_usd:.2f} for {scope_id}")

    passed = len(issues) == 0
    return CheckResult(
        check_name="scope_eligibility",
        passed=passed,
        message="All allocations to eligible scopes with capacity" if passed else "; ".join(issues),
        details={"issues": issues}
    )


def check_secondary_metric_limits(output: AgentOutput, case_id: str, secondary_metric: str, secondary_operator: str, secondary_limit: float, as_of: str) -> CheckResult:
    """Check that funded ad-scope combinations meet secondary metric limits."""
    # Get performance data to verify
    from agent.tools import query_performance
    from data.loader import get_case_request

    request_data = get_case_request(case_id)
    if not request_data:
        return CheckResult("secondary_metric_limits", False, "Could not load request data")

    perf_data = query_performance(
        case_id=case_id,
        as_of=as_of,
        objective=request_data["objective"],
        success_event=request_data["success_event"],
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit
    )

    # Build lookup
    perf_lookup = {(p["ad_variant_id"], p["scope_id"]): p for p in perf_data}

    issues = []
    op_map = {"<=": Operator.le, ">=": Operator.ge, "<": Operator.lt, ">": Operator.gt, "==": Operator.eq}
    sec_op = op_map.get(secondary_operator, Operator.le)

    for alloc in output.allocations:
        key = (alloc.ad_variant_id, alloc.scope.scope_id)
        if key not in perf_lookup:
            issues.append(f"No performance data for {alloc.ad_variant_id} in {alloc.scope.scope_id}")
            continue

        p = perf_lookup[key]
        meets = p.get("secondary_meets_limit")
        status = p.get("secondary_metric_status")

        if status == "confirmed" and meets is False:
            issues.append(f"{alloc.ad_variant_id}/{alloc.scope.scope_id}: secondary metric {p['secondary_metric_value']:.2f}% fails limit {secondary_operator} {secondary_limit}%")
        elif status == "pending":
            # Pending is acceptable but flagged
            pass

    passed = len(issues) == 0
    return CheckResult(
        check_name="secondary_metric_limits",
        passed=passed,
        message="All funded options meet secondary limits" if passed else "; ".join(issues),
        details={"issues": issues}
    )


def check_primary_metric_optimization(output: AgentOutput, case_id: str, objective: str, as_of: str) -> CheckResult:
    """Check that allocations follow primary metric optimization per scope."""
    from agent.tools import query_performance
    from data.loader import get_case_request

    request_data = get_case_request(case_id)
    if not request_data:
        return CheckResult("primary_metric_optimization", False, "Could not load request data")

    perf_data = query_performance(
        case_id=case_id,
        as_of=as_of,
        objective=objective,
        success_event=request_data["success_event"],
        secondary_metric=request_data["secondary_metric"],
        secondary_operator=request_data["secondary_operator"],
        secondary_limit_pct=float(request_data["secondary_limit_pct"])
    )

    # Filter to eligible options (meets secondary limit confirmed only, matching engine logic)
    eligible = []
    for p in perf_data:
        if p["secondary_meets_limit"] is True:
            eligible.append(p)

    if not eligible:
        return CheckResult("primary_metric_optimization", True, "No eligible options")

    # Group by scope and find best per scope (matching engine logic)
    from collections import defaultdict
    by_scope = defaultdict(list)
    for p in eligible:
        by_scope[p["scope_id"]].append(p)

    # For each scope, find the best ad that has effective capacity
    best_per_scope = {}
    for scope_id, perfs in by_scope.items():
        # Only consider ads with effective_max_spend > 0 (matching engine)
        # effective_max_spend = min(scope_max_spend, ad_limit_max_spend)
        available = []
        for p in perfs:
            effective_max = p["scope_max_spend"]
            if p["ad_limit_max_spend"] is not None:
                effective_max = min(effective_max, p["ad_limit_max_spend"])
            if effective_max > 0:
                available.append(p)
        if not available:
            # No ads with capacity in this scope - this is valid (e.g., dealer has no appointments)
            continue
        reverse = objective in ("max_confirmed_outcomes", "net_value")
        available.sort(key=lambda x: x["primary_metric_value"] if x["primary_metric_value"] is not None else (float('inf') if not reverse else -float('inf')), reverse=reverse)
        best_per_scope[scope_id] = available[0]

    if not best_per_scope:
        return CheckResult("primary_metric_optimization", True, "No eligible options with capacity (all ads have $0 remaining capacity)")

    # Check allocations
    issues = []
    allocated_pairs = {(a.ad_variant_id, a.scope.scope_id) for a in output.allocations}

    for scope_id, best in best_per_scope.items():
        best_key = (best["ad_variant_id"], best["scope_id"])
        if best_key in allocated_pairs:
            # Good - the best ad for this scope was allocated
            pass
        else:
            # Check if some other ad was allocated for this scope
            allocated_for_scope = [a for a in output.allocations if a.scope.scope_id == scope_id]
            if allocated_for_scope:
                for alloc in allocated_for_scope:
                    if (alloc.ad_variant_id, alloc.scope.scope_id) != best_key:
                        if best["primary_metric_value"] is not None:
                            issues.append(f"Scope {scope_id}: allocated {alloc.ad_variant_id} but better option {best['ad_variant_id']} (primary={best['primary_metric_value']:.2f}) was available")
                        else:
                            issues.append(f"Scope {scope_id}: allocated {alloc.ad_variant_id} but better option {best['ad_variant_id']} was available")

    passed = len(issues) == 0
    return CheckResult(
        check_name="primary_metric_optimization",
        passed=passed,
        message="Allocations follow primary metric ranking per scope" if passed else "; ".join(issues),
        details={"issues": issues}
    )


def check_evidence_retrieval(output: AgentOutput, case_id: str, as_of: str) -> CheckResult:
    """Check that evidence refs cite valid sources available by as_of."""
    # This is a basic check - verify source IDs exist in the data
    issues = []

    # Collect all valid source IDs from databases
    scopes = get_scopes_for_case(case_id)
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_for_scopes(scope_ids)
    delivery_ids = [d.delivery_id for d in deliveries]

    outcome_reports = get_outcome_reports_for_deliveries(delivery_ids, as_of)
    outcome_ids = {r.report_id for r in outcome_reports}

    secondary_reports = get_secondary_reports_for_deliveries(delivery_ids, as_of)
    secondary_ids = {r.report_id for r in secondary_reports}

    ab_tests = get_ab_tests_for_deliveries(delivery_ids, as_of)
    ab_ids = {t.comparison_id for t in ab_tests}

    # Get ad limits for all scopes
    ad_limit_ids = set()
    for scope_id in scope_ids:
        ad_limits = get_ad_limits_for_scope(scope_id, as_of)
        for al in ad_limits:
            ad_limit_ids.add(al.limit_id)

    # Get video segments
    video_segments = get_video_segments_for_deliveries(delivery_ids)
    video_segment_ids = {seg.segment_report_id for seg in video_segments}

    valid_sources = set(scope_ids) | set(delivery_ids) | outcome_ids | secondary_ids | ab_ids | ad_limit_ids | video_segment_ids
    valid_sources.add(case_id)

    for ref in output.evidence_refs:
        if ref.source_id not in valid_sources:
            issues.append(f"Evidence ref {ref.source_id} not found in available data")

    passed = len(issues) == 0
    return CheckResult(
        check_name="evidence_retrieval",
        passed=passed,
        message="All evidence refs valid" if passed else "; ".join(issues),
        details={"issues": issues, "valid_sources_count": len(valid_sources)}
    )


def run_all_checks(output: AgentOutput, case_id: str, request_data: Dict) -> List[CheckResult]:
    """Run all evaluation checks for a case."""
    checks = []

    # Budget reconciliation
    checks.append(check_budget_reconciliation(output, float(request_data["budget_usd"])))

    # Scope eligibility
    checks.append(check_scope_eligibility(output, case_id))

    # Secondary metric limits
    checks.append(check_secondary_metric_limits(
        output, case_id,
        request_data["secondary_metric"],
        request_data["secondary_operator"],
        float(request_data["secondary_limit_pct"]),
        request_data["as_of"]
    ))

    # Primary metric optimization
    checks.append(check_primary_metric_optimization(
        output, case_id,
        request_data["objective"],
        request_data["as_of"]
    ))

    # Evidence retrieval
    checks.append(check_evidence_retrieval(output, case_id, request_data["as_of"]))

    return checks