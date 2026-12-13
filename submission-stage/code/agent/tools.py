"""Tool implementations for the marketing agent."""
import json
from typing import List, Dict, Any, Optional
from datetime import datetime

from code.data.loader import (
    get_campaign_brief,
    get_eligible_scopes_for_case,
    get_scopes_for_case,
    get_deliveries_for_scopes,
    get_outcome_reports_for_deliveries,
    get_secondary_reports_for_deliveries,
    get_ab_tests_for_deliveries,
    get_ab_tests_for_case,
    get_video_segments_for_deliveries,
    get_ad_limits_for_scope,
    get_ad_by_id,
    get_ads_for_campaign,
)
from code.agent.models import (
    PerformanceRecord, MetricStatus, Operator, ScopeRef
)


def get_brief(campaign_id: str) -> str:
    """Get the campaign brief for a campaign ID."""
    return get_campaign_brief(campaign_id)


def get_scopes_and_limits(case_id: str, as_of: str) -> List[Dict[str, Any]]:
    """Get eligible scopes and their spend limits for a case."""
    scopes = get_eligible_scopes_for_case(case_id)
    result = []
    for scope in scopes:
        ad_limits = get_ad_limits_for_scope(scope.scope_id, as_of)
        result.append({
            "scope_id": scope.scope_id,
            "country": scope.country,
            "region": scope.region,
            "audience": scope.audience,
            "platform": scope.platform,
            "channel": scope.channel,
            "device": scope.device,
            "os": scope.os,
            "language": scope.language,
            "age_band": scope.age_band,
            "max_spend_usd": scope.max_spend_usd,
            "ad_limits": [
                {
                    "ad_id": al.ad_id,
                    "max_spend_usd": al.max_spend_usd,
                    "remaining_capacity": al.remaining_capacity,
                    "effective_on": al.effective_on,
                    "reason": al.reason,
                }
                for al in ad_limits
            ]
        })
    return result


def query_performance(
    case_id: str,
    as_of: str,
    objective: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float
) -> List[Dict[str, Any]]:
    """
    Query performance data for all eligible (ad, scope) combinations in a case.
    Returns computed metrics per ad-scope pair.
    """
    # Get eligible scopes
    scopes = get_eligible_scopes_for_case(case_id)
    if not scopes:
        return []

    scope_ids = [s.scope_id for s in scopes]

    # Get all deliveries for these scopes
    deliveries = get_deliveries_for_scopes(scope_ids)
    if not deliveries:
        return []

    # Group deliveries by (ad_id, scope_id)
    from collections import defaultdict
    ad_scope_deliveries = defaultdict(list)
    for d in deliveries:
        key = (d.ad_id, d.scope_id)
        ad_scope_deliveries[key].append(d)

    # Get all outcome and secondary reports for these deliveries
    delivery_ids = [d.delivery_id for d in deliveries]
    outcome_reports = get_outcome_reports_for_deliveries(delivery_ids, as_of)
    secondary_reports = get_secondary_reports_for_deliveries(delivery_ids, as_of)

    # Index reports by delivery_id
    outcomes_by_delivery = defaultdict(list)
    for r in outcome_reports:
        outcomes_by_delivery[r.delivery_id].append(r)

    secondary_by_delivery = defaultdict(list)
    for r in secondary_reports:
        secondary_by_delivery[r.delivery_id].append(r)

    # Get scope max spends
    scope_max_spend = {s.scope_id: s.max_spend_usd for s in scopes}

    # Get ad limits
    ad_limits_by_scope = {}
    for scope in scopes:
        limits = get_ad_limits_for_scope(scope.scope_id, as_of)
        ad_limits_by_scope[scope.scope_id] = {al.ad_id: al for al in limits}

    # Parse operator
    op_map = {"<=": Operator.le, ">=": Operator.ge, "<": Operator.lt, ">": Operator.gt, "==": Operator.eq}
    sec_op = op_map.get(secondary_operator, Operator.le)

    results = []

    for (ad_id, scope_id), ad_deliveries in ad_scope_deliveries.items():
        # Sum spend and qualifying outcomes across deliveries for this ad-scope
        total_spend = sum(d.spend_usd for d in ad_deliveries)

        # Get qualifying outcomes (success_event at 'outcome' stage)
        qualifying_outcomes = 0
        outcome_report_ids = []
        for d in ad_deliveries:
            for r in outcomes_by_delivery.get(d.delivery_id, []):
                if r.event == success_event and r.stage == "outcome" and r.count is not None:
                    qualifying_outcomes += r.count
                    outcome_report_ids.append(r.report_id)

        # Compute primary metric
        primary_name = objective
        primary_value = None
        primary_status = MetricStatus.unavailable

        if objective == "cost_per_outcome" and qualifying_outcomes > 0:
            primary_value = total_spend / qualifying_outcomes
            primary_status = MetricStatus.confirmed
        elif objective == "max_confirmed_outcomes":
            primary_value = float(qualifying_outcomes)
            primary_status = MetricStatus.confirmed
        elif objective == "net_value":
            # Need outcome_value_usd from request - will be passed separately
            primary_value = float(qualifying_outcomes)  # placeholder
            primary_status = MetricStatus.confirmed

        # Compute secondary metric
        secondary_name = secondary_metric
        secondary_value = None
        secondary_status = MetricStatus.unavailable
        secondary_meets_limit = None

        # Sum numerator and denominator across deliveries
        total_numerator = 0
        total_denominator = 0
        secondary_report_ids = []

        for d in ad_deliveries:
            for r in secondary_by_delivery.get(d.delivery_id, []):
                if r.metric == secondary_metric:
                    if r.numerator is not None:
                        total_numerator += r.numerator
                    if r.denominator is not None:
                        total_denominator += r.denominator
                    secondary_report_ids.append(r.report_id)

        if total_denominator > 0:
            if secondary_metric.endswith("_rate") or secondary_metric.endswith("_rate_pct"):
                secondary_value = (total_numerator / total_denominator) * 100
            else:
                secondary_value = float(total_numerator) / total_denominator
            secondary_status = MetricStatus.confirmed

            # Check limit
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

        # Check if any secondary reports are pending
        has_pending = False
        for d in ad_deliveries:
            for r in secondary_by_delivery.get(d.delivery_id, []):
                if r.metric == secondary_metric and r.settles_on and r.settles_on > as_of:
                    has_pending = True
                    secondary_status = MetricStatus.pending
                    secondary_meets_limit = None

        # Also check outcome reports for pending
        for d in ad_deliveries:
            for r in outcomes_by_delivery.get(d.delivery_id, []):
                if r.event == success_event and r.stage == "outcome" and r.settles_on and r.settles_on > as_of:
                    primary_status = MetricStatus.pending

        # Get ad limit for this ad-scope
        ad_limit = ad_limits_by_scope.get(scope_id, {}).get(ad_id)

        results.append({
            "ad_variant_id": ad_id,
            "scope_id": scope_id,
            "spend_usd": total_spend,
            "qualifying_outcomes": qualifying_outcomes,
            "primary_metric_name": primary_name,
            "primary_metric_value": primary_value,
            "primary_metric_status": primary_status.value,
            "secondary_metric_name": secondary_name,
            "secondary_metric_value": secondary_value,
            "secondary_metric_status": secondary_status.value,
            "secondary_operator": secondary_operator,
            "secondary_limit": secondary_limit_pct,
            "secondary_meets_limit": secondary_meets_limit,
            "scope_max_spend": scope_max_spend.get(scope_id, 0),
            "ad_limit_max_spend": ad_limit.max_spend_usd if ad_limit else None,
            "ad_limit_remaining_capacity": ad_limit.remaining_capacity if ad_limit else None,
            "delivery_ids": [d.delivery_id for d in ad_deliveries],
            "outcome_report_ids": outcome_report_ids,
            "secondary_report_ids": secondary_report_ids,
        })

    return results


def get_ab_tests(case_id: str, as_of: str) -> List[Dict[str, Any]]:
    """Get completed A/B tests for a case."""
    tests = get_ab_tests_for_case(case_id, as_of)

    # Group by comparison_id
    from collections import defaultdict
    by_comparison = defaultdict(list)
    for t in tests:
        by_comparison[t.comparison_id].append(t)

    result = []
    for comp_id, arms in by_comparison.items():
        result.append({
            "comparison_id": comp_id,
            "arms": [
                {
                    "arm_id": arm.arm_id,
                    "delivery_id": arm.delivery_id,
                    "assignment_method": arm.assignment_method,
                    "changed_element": arm.changed_element,
                    "held_fixed": arm.held_fixed,
                }
                for arm in arms
            ],
            "reported_on": arms[0].reported_on,
        })
    return result


def inspect_creative(ad_variant_id: str, element: Optional[str] = None) -> Dict[str, Any]:
    """Inspect creative details for an ad variant."""
    ad = get_ad_by_id(ad_variant_id)
    if not ad:
        return {"error": f"Ad {ad_variant_id} not found"}

    result = {
        "ad_variant_id": ad.ad_id,
        "campaign_id": ad.campaign_id,
        "ad_source": ad.ad_source,
        "brand": ad.brand,
        "ad_copy": ad.ad_copy,
        "cta": ad.cta,
        "media_path": ad.media_path,
    }

    # If video, get segment metrics
    if ad.media_path and (ad.media_path.endswith(".mp4") or ad.media_path.endswith(".mov")):
        # Find deliveries for this ad
        conn = sqlite3.connect("dataset/delivery_report.sqlite")
        cursor = conn.cursor()
        cursor.execute("SELECT delivery_id FROM delivery_report WHERE ad_id = ?", (ad_variant_id,))
        delivery_ids = [row[0] for row in cursor.fetchall()]
        conn.close()

        if delivery_ids:
            segments = get_video_segments_for_deliveries(delivery_ids)
            result["video_segments"] = [
                {
                    "segment_report_id": s.segment_report_id,
                    "delivery_id": s.delivery_id,
                    "start_ms": s.segment_start_ms,
                    "end_ms": s.segment_end_ms,
                    "start_sec": round(s.segment_start_ms / 1000, 1),
                    "end_sec": round(s.segment_end_ms / 1000, 1),
                    "playbacks_at_start": s.playbacks_at_start,
                    "playbacks_at_end": s.playbacks_at_end,
                    "cta_clicks": s.cta_clicks,
                    "reported_on": s.reported_on,
                }
                for s in segments
            ]

    return result


import sqlite3