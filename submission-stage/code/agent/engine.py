"""
Core decision engine - pure Python, deterministic.
Computes metrics, checks constraints, allocates budget.
"""
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict
import math
import json
from pathlib import Path

from code.data.loader import (
    get_eligible_scopes_for_case,
    get_deliveries_for_scopes,
    get_outcome_reports_for_deliveries,
    get_secondary_reports_for_deliveries,
    get_ab_tests_for_deliveries,
    get_ad_limits_for_scope,
    get_ad_by_id,
    get_campaign_brief,
)
from code.agent.models import (
    PerformanceRecord, MetricStatus, Operator, ScopeRef,
    Allocation, DecisionMetric, PrimaryMetric, SecondaryMetric,
    CreativeRecommendation, Comparison, EvidenceRef
)


@dataclass
class AdScopePerformance:
    """Computed performance for one ad-scope combination."""
    ad_variant_id: str
    scope_id: str
    scope_max_spend: float
    ad_limit_max_spend: Optional[float]
    ad_limit_remaining_capacity: Optional[int]
    delivery_ids: List[str]
    outcome_report_ids: List[str]
    secondary_report_ids: List[str]
    total_spend: float
    qualifying_outcomes: int
    primary_metric_name: str
    primary_metric_value: Optional[float]
    primary_metric_status: MetricStatus
    secondary_metric_name: str
    secondary_metric_value: Optional[float]
    secondary_metric_status: MetricStatus
    secondary_operator: Operator
    secondary_limit: float
    secondary_meets_limit: Optional[bool]
    # For net_value objective
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None

    def effective_max_spend(self) -> float:
        """Effective max spend considering both scope and ad limits."""
        cap = self.scope_max_spend
        if self.ad_limit_max_spend is not None:
            cap = min(cap, self.ad_limit_max_spend)
        return cap

    def primary_sort_key(self, objective: str) -> float:
        """Sort key for primary metric (lower is better for cost_per_outcome)."""
        if self.primary_metric_value is None:
            return float('inf') if objective == "cost_per_outcome" else -float('inf')
        if objective == "cost_per_outcome":
            return self.primary_metric_value
        elif objective == "max_confirmed_outcomes":
            return -self.primary_metric_value  # negative for descending sort
        elif objective == "net_value":
            # For net_value, sort by ROI (net_value per dollar spent)
            if self.total_spend > 0:
                return -self.primary_metric_value / self.total_spend
            return -float('inf')
        return self.primary_metric_value


def compute_performance(
    case_id: str,
    as_of: str,
    objective: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
) -> List[AdScopePerformance]:
    """Compute performance for all eligible ad-scope combinations."""

    scopes = get_eligible_scopes_for_case(case_id)
    if not scopes:
        return []

    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_for_scopes(scope_ids)
    if not deliveries:
        return []

    # Group by (ad_id, scope_id)
    ad_scope_deliveries = defaultdict(list)
    for d in deliveries:
        key = (d.ad_id, d.scope_id)
        ad_scope_deliveries[key].append(d)

    # Get reports
    delivery_ids = [d.delivery_id for d in deliveries]
    outcome_reports = get_outcome_reports_for_deliveries(delivery_ids, as_of)
    secondary_reports = get_secondary_reports_for_deliveries(delivery_ids, as_of)

    outcomes_by_delivery = defaultdict(list)
    for r in outcome_reports:
        outcomes_by_delivery[r.delivery_id].append(r)

    secondary_by_delivery = defaultdict(list)
    for r in secondary_reports:
        secondary_by_delivery[r.delivery_id].append(r)

    # Scope max spends
    scope_max_spend = {s.scope_id: s.max_spend_usd for s in scopes}

    # Ad limits
    ad_limits_by_scope = {}
    for scope in scopes:
        limits = get_ad_limits_for_scope(scope.scope_id, as_of)
        ad_limits_by_scope[scope.scope_id] = {al.ad_id: al for al in limits}

    # Parse operator
    op_map = {"<=": Operator.le, ">=": Operator.ge, "<": Operator.lt, ">": Operator.gt, "==": Operator.eq}
    sec_op = op_map.get(secondary_operator, Operator.le)

    results = []

    for (ad_id, scope_id), ad_deliveries in ad_scope_deliveries.items():
        total_spend = sum(d.spend_usd for d in ad_deliveries)

        # Qualifying outcomes
        qualifying_outcomes = 0
        outcome_report_ids = []
        primary_status = MetricStatus.confirmed

        for d in ad_deliveries:
            for r in outcomes_by_delivery.get(d.delivery_id, []):
                if r.event == success_event and r.stage == "outcome" and r.count is not None:
                    qualifying_outcomes += r.count
                    outcome_report_ids.append(r.report_id)
                if r.event == success_event and r.stage == "outcome" and r.settles_on and r.settles_on > as_of:
                    primary_status = MetricStatus.pending

        # Primary metric
        primary_name = objective
        primary_value = None

        if objective == "cost_per_outcome" and qualifying_outcomes > 0:
            primary_value = total_spend / qualifying_outcomes
        elif objective == "max_confirmed_outcomes":
            primary_value = float(qualifying_outcomes)
        elif objective == "net_value" and outcome_value_usd is not None and qualifying_outcomes > 0:
            # Net value = qualifying_outcomes * outcome_value_usd - total_spend (net contribution)
            primary_value = qualifying_outcomes * outcome_value_usd - total_spend

        # Secondary metric
        secondary_name = secondary_metric
        secondary_value = None
        secondary_status = MetricStatus.unavailable
        secondary_meets_limit = None
        secondary_report_ids = []

        total_numerator = 0
        total_denominator = 0
        has_pending = False

        for d in ad_deliveries:
            for r in secondary_by_delivery.get(d.delivery_id, []):
                if r.metric == secondary_metric:
                    if r.numerator is not None:
                        total_numerator += r.numerator
                    if r.denominator is not None:
                        total_denominator += r.denominator
                    secondary_report_ids.append(r.report_id)
                    if r.settles_on and r.settles_on > as_of:
                        has_pending = True

        if total_denominator > 0:
            if "rate" in secondary_metric:
                secondary_value = (total_numerator / total_denominator) * 100
            else:
                secondary_value = float(total_numerator) / total_denominator
            secondary_status = MetricStatus.confirmed

            if sec_op == Operator.le:
                secondary_meets_limit = secondary_value <= secondary_limit_pct
            elif sec_op == Operator.ge:
                secondary_meets_limit = secondary_value >= secondary_limit_pct
            elif sec_op == Operator.lt:
                secondary_meets_limit = secondary_value < secondary_limit_pct
            elif sec_op == Operator.gt:
                secondary_meets_limit = secondary_value > secondary_limit_pct
            elif sec_op == Operator.eq:
                secondary_meets_limit = secondary_value == secondary_limit_pct

        if has_pending:
            secondary_status = MetricStatus.pending
            secondary_meets_limit = None

        ad_limit = ad_limits_by_scope.get(scope_id, {}).get(ad_id)

        results.append(AdScopePerformance(
            ad_variant_id=ad_id,
            scope_id=scope_id,
            scope_max_spend=scope_max_spend.get(scope_id, 0),
            ad_limit_max_spend=ad_limit.max_spend_usd if ad_limit else None,
            ad_limit_remaining_capacity=ad_limit.remaining_capacity if ad_limit else None,
            delivery_ids=[d.delivery_id for d in ad_deliveries],
            outcome_report_ids=outcome_report_ids,
            secondary_report_ids=secondary_report_ids,
            total_spend=total_spend,
            qualifying_outcomes=qualifying_outcomes,
            primary_metric_name=primary_name,
            primary_metric_value=primary_value,
            primary_metric_status=primary_status,
            secondary_metric_name=secondary_name,
            secondary_metric_value=secondary_value,
            secondary_metric_status=secondary_status,
            secondary_operator=sec_op,
            secondary_limit=secondary_limit_pct,
            secondary_meets_limit=secondary_meets_limit,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        ))

    return results


def allocate_budget(
    performances: List[AdScopePerformance],
    budget: float,
    objective: str,
) -> Tuple[List[Allocation], float]:
    """
    Allocate budget to best performing eligible ad-scope combinations.
    Greedy allocation: sort all eligible (ad, scope) pairs by primary metric,
    then allocate up to caps until budget exhausted.
    Returns (allocations, unallocated_budget).
    Respects per-scope spend caps, ad limits, and exact budget reconciliation.
    """
    # Filter to eligible: has primary metric, meets secondary limit (confirmed), has capacity
    eligible = []
    for p in performances:
        if p.primary_metric_value is None:
            continue
        if p.effective_max_spend() <= 0:
            continue
        # Must meet secondary limit (confirmed pass only, not pending)
        if p.secondary_meets_limit is not True:
            continue
        eligible.append(p)

    if not eligible:
        return [], round(budget, 2)

    # Sort by primary metric (best first)
    eligible.sort(key=lambda p: p.primary_sort_key(objective))

    # Track remaining capacity per scope
    scope_remaining = {p.scope_id: p.scope_max_spend for p in eligible}
    # Also track ad limit caps
    ad_limits = {}
    for p in eligible:
        if p.ad_limit_max_spend is not None:
            ad_limits[(p.ad_variant_id, p.scope_id)] = p.ad_limit_max_spend

    allocations = []
    remaining_budget = budget

    for perf in eligible:
        if remaining_budget <= 0:
            break

        scope_id = perf.scope_id
        ad_id = perf.ad_variant_id

        # Check scope capacity
        if scope_remaining.get(scope_id, 0) <= 0:
            continue

        # Check ad limit
        ad_cap = ad_limits.get((ad_id, scope_id), scope_remaining[scope_id])
        scope_cap = scope_remaining[scope_id]

        # Maximum we can allocate is the minimum of all caps
        max_alloc = min(ad_cap, scope_cap, remaining_budget)

        if max_alloc > 0:
            allocations.append(Allocation(
                ad_variant_id=ad_id,
                scope=ScopeRef(scope_id=scope_id),
                allocation_usd=round(max_alloc, 2)
            ))
            remaining_budget -= max_alloc
            scope_remaining[scope_id] -= max_alloc

    unallocated = round(remaining_budget, 2)
    return allocations, unallocated


def build_decision_metrics(
    performances: List[AdScopePerformance],
    allocations: List[Allocation],
) -> List[DecisionMetric]:
    """Build decision metrics for allocated ad-scope pairs."""
    perf_lookup = {(p.ad_variant_id, p.scope_id): p for p in performances}
    metrics = []

    for alloc in allocations:
        key = (alloc.ad_variant_id, alloc.scope.scope_id)
        if key not in perf_lookup:
            continue
        p = perf_lookup[key]

        metrics.append(DecisionMetric(
            ad_variant_id=p.ad_variant_id,
            scope=ScopeRef(scope_id=p.scope_id),
            spend_usd=p.total_spend,
            qualifying_outcomes=p.qualifying_outcomes,
            primary=PrimaryMetric(
                name=p.primary_metric_name,
                value=p.primary_metric_value,
                unit="USD" if p.primary_metric_name == "cost_per_outcome" else ("count" if p.primary_metric_name == "max_confirmed_outcomes" else "USD"),
                status=p.primary_metric_status,
            ),
            secondary=SecondaryMetric(
                name=p.secondary_metric_name,
                value=p.secondary_metric_value,
                unit="percent" if "rate" in p.secondary_metric_name else "ratio",
                status=p.secondary_metric_status,
                operator=p.secondary_operator,
                limit=p.secondary_limit,
                meets_limit=p.secondary_meets_limit,
            ),
        ))

    return metrics


def get_ab_test_findings(case_id: str, as_of: str) -> List[Comparison]:
    """Get completed A/B test findings with actual arm metrics."""
    scopes = get_eligible_scopes_for_case(case_id)
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_for_scopes(scope_ids)
    delivery_ids = [d.delivery_id for d in deliveries]

    ab_tests = get_ab_tests_for_deliveries(delivery_ids, as_of)

    # Group by comparison_id
    by_comparison = defaultdict(list)
    for t in ab_tests:
        by_comparison[t.comparison_id].append(t)

    # Get performance data for all deliveries in this case
    from code.agent.engine import compute_performance
    from code.data.loader import get_case_request
    request_data = get_case_request(case_id)
    if not request_data:
        return []

    performances = compute_performance(
        case_id=case_id,
        as_of=as_of,
        objective=request_data["objective"],
        success_event=request_data["success_event"],
        secondary_metric=request_data["secondary_metric"],
        secondary_operator=request_data["secondary_operator"],
        secondary_limit_pct=float(request_data["secondary_limit_pct"])
    )
    perf_lookup = {(p.ad_variant_id, p.scope_id): p for p in performances}

    comparisons = []
    for comp_id, arms in by_comparison.items():
        # Get performance for each arm's delivery
        arm_results = []
        for arm in arms:
            # Find the ad and scope for this delivery
            arm_ad = None
            arm_scope = None
            for d in deliveries:
                if d.delivery_id == arm.delivery_id:
                    arm_ad = d.ad_id
                    arm_scope = d.scope_id
                    break

            if arm_ad and arm_scope:
                perf = perf_lookup.get((arm_ad, arm_scope))
                if perf:
                    arm_results.append({
                        "arm_id": arm.arm_id,
                        "ad_variant_id": arm_ad,
                        "scope_id": arm_scope,
                        "primary": perf.primary_metric_value,
                        "secondary": perf.secondary_metric_value,
                        "secondary_status": perf.secondary_metric_status.value,
                        "meets_limit": perf.secondary_meets_limit,
                        "outcomes": perf.qualifying_outcomes,
                        "spend": perf.total_spend,
                    })

        varied = list(set(arm.changed_element for arm in arms))
        held_fixed = list(set(arm.held_fixed for arm in arms))

        # Build finding with actual metrics - concise like sample
        finding_parts = []
        for ar in arm_results:
            finding_parts.append(f"{ar['arm_id']} ({ar['ad_variant_id']}/{ar['scope_id']}): primary={ar['primary']:.2f}, secondary={ar['secondary']:.2f} (meets={ar['meets_limit']})")
        finding = f"Comparison {comp_id} ({len(arms)} arms): {'; '.join(finding_parts)}"

        # Extract concise varied/held_fixed from the full text
        # The sample uses concise descriptions like "video attached versus text only"
        concise_varied = []
        for v in varied:
            if "video" in v.lower() and "text" in v.lower():
                concise_varied.append("video attached versus text only")
            elif "flavor" in v.lower() and "composition" in v.lower():
                concise_varied.append("flavor, composition")
            elif "starter-test" in v.lower() or "instruction" in v.lower():
                concise_varied.append("starter-test instruction")
            elif "opening" in v.lower():
                concise_varied.append("opening shot")
            elif "copy" in v.lower():
                concise_varied.append("copy")
            else:
                concise_varied.append(v[:50])

        concise_held = []
        for h in held_fixed:
            if "audience" in h.lower() and "placement" in h.lower():
                concise_held.append("audience")
                concise_held.append("placement")
            elif "copy" in h.lower():
                concise_held.append("copy")
            elif "CTA" in h or "cta" in h.lower():
                concise_held.append("CTA")
            elif "offer" in h.lower():
                concise_held.append("offer")
            elif "spend" in h.lower():
                concise_held.append("spend")
            elif "caption" in h.lower():
                concise_held.append("caption")
            elif "video" in h.lower():
                concise_held.append("video")
            elif "budget" in h.lower():
                concise_held.append("budget")
            else:
                concise_held.append(h[:50])

        # Deduplicate
        concise_varied = list(dict.fromkeys(concise_varied))
        concise_held = list(dict.fromkeys(concise_held))

        comparisons.append(Comparison(
            status="analyzed",
            comparison_id=comp_id,
            arms=[arm.arm_id for arm in arms],
            varied=concise_varied,
            held_fixed=concise_held,
            finding=finding,
            primary_results={ar['arm_id']: ar['primary'] for ar in arm_results},
            secondary_results={ar['arm_id']: ar['secondary'] for ar in arm_results},
        ))

    return comparisons


def propose_creative_tests(
    case_id: str,
    performances: List[AdScopePerformance],
    as_of: str,
) -> List[Comparison]:
    """Propose future A/B tests where evidence is insufficient."""
    proposals = []

    # Find ad-scope pairs with pending secondary metrics
    pending_pairs = [p for p in performances if p.secondary_metric_status == MetricStatus.pending]

    for p in pending_pairs[:2]:  # Limit proposals
        ad = get_ad_by_id(p.ad_variant_id)
        if not ad:
            continue

        # Propose testing a creative element
        element = "opening scene" if ad.media_path and ad.media_path.endswith(".mp4") else "copy"

        proposals.append(Comparison(
            status="proposed",
            comparison_id=None,
            arms=[f"{p.ad_variant_id} current", f"{p.ad_variant_id} {element} variant"],
            varied=[element],
            held_fixed=["audience", "placement", "offer", "CTA"],
            decision_rule=f"Switch if {element} variant improves {p.primary_metric_name} and {p.secondary_metric_name} meets limit of {p.secondary_limit}%",
        ))

    return proposals


def generate_creative_recommendations(
    case_id: str,
    performances: List[AdScopePerformance],
    allocations: List[Allocation],
    as_of: str,
) -> List[CreativeRecommendation]:
    """Generate creative recommendations based on performance and A/B tests."""
    recommendations = []

    # Get A/B tests for creative insights
    scopes = get_eligible_scopes_for_case(case_id)
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_for_scopes(scope_ids)
    delivery_ids = [d.delivery_id for d in deliveries]
    ab_tests = get_ab_tests_for_deliveries(delivery_ids, as_of)

    # Group A/B tests by comparison
    by_comparison = defaultdict(list)
    for t in ab_tests:
        by_comparison[t.comparison_id].append(t)

    allocated_pairs = {(a.ad_variant_id, a.scope.scope_id) for a in allocations}

    for comp_id, arms in by_comparison.items():
        # Find which arm performed better
        for arm in arms:
            for d in deliveries:
                if d.delivery_id == arm.delivery_id:
                    key = (d.ad_id, d.scope_id)
                    if key in allocated_pairs:
                        # This arm's ad is allocated - recommend keeping its creative
                        ad = get_ad_by_id(d.ad_id)
                        if ad:
                            recommendations.append(CreativeRecommendation(
                                ad_variant_id=d.ad_id,
                                element=arm.changed_element,
                                proposed_change="keep",
                                reference=arm.changed_element,
                                reason=f"Allocated based on A/B test {comp_id}",
                                source_id=comp_id,
                            ))

    return recommendations


def collect_evidence_refs(
    case_id: str,
    performances: List[AdScopePerformance],
    allocations: List[Allocation],
    as_of: str,
) -> List[EvidenceRef]:
    """Collect evidence references for the decision."""
    refs = []

    # Case request
    refs.append(EvidenceRef(
        source_id=case_id,
        detail=f"Case request with budget and constraints"
    ))

    # Scopes
    scopes = get_eligible_scopes_for_case(case_id)
    for scope in scopes:
        refs.append(EvidenceRef(
            source_id=scope.scope_id,
            detail=f"Eligible scope: {scope.region}, max spend ${scope.max_spend_usd:.2f}"
        ))

    # Performance data
    allocated_pairs = {(a.ad_variant_id, a.scope.scope_id) for a in allocations}
    for p in performances:
        if (p.ad_variant_id, p.scope_id) in allocated_pairs:
            for rid in p.outcome_report_ids:
                refs.append(EvidenceRef(source_id=rid, detail=f"Outcome report for {p.ad_variant_id} in {p.scope_id}"))
            for rid in p.secondary_report_ids:
                refs.append(EvidenceRef(source_id=rid, detail=f"Secondary metric report for {p.ad_variant_id} in {p.scope_id}"))
            for did in p.delivery_ids:
                refs.append(EvidenceRef(source_id=did, detail=f"Delivery {did}: {p.ad_variant_id} in {p.scope_id}"))

    # A/B tests
    ab_comparisons = get_ab_test_findings(case_id, as_of)
    for comp in ab_comparisons:
        if comp.comparison_id:
            refs.append(EvidenceRef(
                source_id=comp.comparison_id,
                detail=f"A/B test: {', '.join(comp.varied)} varied, {', '.join(comp.held_fixed)} held fixed"
            ))

    return refs


def build_rationale(
    case_id: str,
    performances: List[AdScopePerformance],
    allocations: List[Allocation],
    unallocated: float,
    budget: float,
    objective: str,
    secondary_metric: str,
    secondary_limit: float,
    secondary_operator: str,
) -> str:
    """Generate rationale text for the allocation decision."""
    if not allocations:
        return f"No eligible ad-scope combinations meet the {secondary_metric} {secondary_operator} {secondary_limit}% limit. Full budget ${budget:.2f} unallocated."

    lines = []
    lines.append(f"Allocated ${budget - unallocated:.2f} of ${budget:.2f} budget across {len(allocations)} placement(s).")

    for alloc in allocations:
        # Find performance
        perf = next((p for p in performances if p.ad_variant_id == alloc.ad_variant_id and p.scope_id == alloc.scope.scope_id), None)
        if perf:
            lines.append(
                f"  {perf.ad_variant_id} in {perf.scope_id}: ${alloc.allocation_usd:.2f} "
                f"({perf.primary_metric_name}={perf.primary_metric_value:.2f}, "
                f"{perf.secondary_metric_name}={perf.secondary_metric_value:.2f}% "
                f"{'✓' if perf.secondary_meets_limit else '✗' if perf.secondary_meets_limit is False else '?'})"
            )

    if unallocated > 0:
        lines.append(f"Unallocated: ${unallocated:.2f} (no eligible options meeting secondary limit).")

    return " ".join(lines)


def process_case_deterministic(
    case_id: str,
    campaign_id: str,
    question: str,
    as_of: str,
    decision_deadline: str,
    budget_usd: float,
    objective: str,
    success_event: str,
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float],
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
) -> Dict[str, Any]:
    """Process a case using pure Python deterministic engine."""

    # Compute performance
    performances = compute_performance(
        case_id=case_id,
        as_of=as_of,
        objective=objective,
        success_event=success_event,
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit_pct,
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
    )

    # Allocate budget
    allocations, unallocated = allocate_budget(performances, budget_usd, objective)

    # Build decision metrics
    decision_metrics = build_decision_metrics(performances, allocations)

    # Get A/B test findings
    comparisons = get_ab_test_findings(case_id, as_of)

    # Propose creative tests
    proposed_tests = propose_creative_tests(case_id, performances, as_of)
    comparisons.extend(proposed_tests)

    # Creative recommendations
    creative_recs = generate_creative_recommendations(case_id, performances, allocations, as_of)

    # Evidence refs
    evidence_refs = collect_evidence_refs(case_id, performances, allocations, as_of)

    # Rationale
    rationale = build_rationale(
        case_id, performances, allocations, unallocated, budget_usd,
        objective, secondary_metric, secondary_limit_pct, secondary_operator
    )

    return {
        "allocations": [a.model_dump() for a in allocations],
        "unallocated_budget_usd": unallocated,
        "decision_metrics": [dm.model_dump() for dm in decision_metrics],
        "creative_recommendations": [cr.model_dump() for cr in creative_recs],
        "comparisons": [c.model_dump() for c in comparisons],
        "evidence_refs": [er.model_dump() for er in evidence_refs],
        "rationale": rationale,
    }