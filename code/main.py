"""Generate deterministic, evidence-linked plans for the Orchestrate challenge."""

import csv
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
OUTPUT = ROOT / "output.csv"
OUTPUT_FIELDS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
DATABASES = {
    name: sqlite3.connect(DATA / filename)
    for name, filename in {
        "scopes": "case_scopes.sqlite",
        "ads": "ads.sqlite",
        "deliveries": "delivery_report.sqlite",
        "outcomes": "outcome_reports.sqlite",
        "secondary": "secondary_reports.sqlite",
        "limits": "ad_limits.sqlite",
        "tests": "ab_tests.sqlite",
        "video": "video_segment_metrics.sqlite",
    }.items()
}


def fetch(database, query, parameters=()):
    connection = DATABASES[database]
    connection.row_factory = sqlite3.Row
    return [dict(row) for row in connection.execute(query, parameters)]


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def money(value):
    return round(float(value) + 1e-9, 2)


def latest_by_report(rows, cutoff):
    """Keep the latest published row per delivery, only using evidence published by cutoff."""
    latest = {}
    for row in rows:
        if row["reported_on"] <= cutoff:
            key = row["delivery_id"]
            if key not in latest or row["reported_on"] > latest[key]["reported_on"]:
                latest[key] = row
    return latest


def compare(value, operator, limit):
    if value is None or limit is None:
        return None
    return {
        "<=": value <= limit,
        "<": value < limit,
        ">=": value >= limit,
        ">": value > limit,
    }.get(operator)


def contribution_per_outcome(request, ad_id, scope_id=None):
    fixed_value = request.get("outcome_value_usd")
    if fixed_value not in (None, ""):
        return float(fixed_value)
    if scope_id:
        limits = fetch(
            "limits",
            """SELECT reason FROM ad_limits
               WHERE scope_id=? AND ad_id=? AND effective_on<=? AND reported_on<=?
               ORDER BY effective_on DESC, reported_on DESC""",
            (scope_id, ad_id, request["as_of"], request["as_of"]),
        )
        for limit in limits:
            match = re.search(
                r"contribution\s+is\s+\$(\d+(?:\.\d+)?)\s+per qualifying",
                limit["reason"],
                flags=re.IGNORECASE,
            )
            if match:
                return float(match.group(1))
    text = request["question"]
    patterns = (
        rf"\$(\d+(?:\.\d+)?)\s*(?:per [\w -]+?\s*)?(?:for\s*)?{re.escape(ad_id)}\b",
        rf"\b{re.escape(ad_id)}\b[^$]{{0,100}}\$(\d+(?:\.\d+)?)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))
    return 0.0


def metric_evidence(request, scope, ad_id):
    """Aggregate same-ad/same-scope reports without mixing peers or future evidence."""
    cutoff = request["as_of"]
    deliveries = fetch(
        "deliveries",
        """SELECT * FROM delivery_report
           WHERE scope_id=? AND ad_id=? AND delivery_date<=?
           ORDER BY delivery_date, delivery_id""",
        (scope["scope_id"], ad_id, cutoff),
    )
    by_id = {delivery["delivery_id"]: delivery for delivery in deliveries}

    delivery_ids = list(by_id)
    if delivery_ids:
        placeholders = ",".join("?" for _ in delivery_ids)
        outcome_rows = fetch(
            "outcomes",
            f"""SELECT * FROM outcome_reports
                WHERE event=? AND delivery_id IN ({placeholders})
                ORDER BY reported_on""",
            (request["success_event"], *delivery_ids),
        )
    else:
        outcome_rows = []
    latest_outcomes = {}
    for report in outcome_rows:
        if report["reported_on"] <= cutoff and report["delivery_id"] in by_id:
            latest_outcomes[report["delivery_id"]] = report

    outcome_count = 0
    has_confirmed = False
    has_pending = False
    outcome_refs = []
    for delivery_id, report in latest_outcomes.items():
        if report["count"] is None:
            if report["settles_on"] and report["settles_on"] > cutoff:
                has_pending = True
            continue
        if report["settles_on"] and report["settles_on"] > cutoff:
            has_pending = True
            continue
        outcome_count += int(report["count"])
        has_confirmed = True
        outcome_refs.append(report)

    if has_pending and has_confirmed:
        primary_status = "partial_window"
    elif has_pending:
        primary_status = "pending"
    elif has_confirmed:
        primary_status = "confirmed"
    else:
        primary_status = "unavailable"

    spend = sum(float(delivery["spend_usd"]) for delivery in deliveries)
    objective = request["objective"]
    primary_value = None
    if primary_status in ("confirmed", "partial_window"):
        if objective == "cost_per_outcome" and outcome_count:
            primary_value = money(spend / outcome_count)
        elif objective == "max_confirmed_outcomes":
            primary_value = outcome_count
        elif objective == "net_value":
            unit_value = contribution_per_outcome(request, ad_id, scope["scope_id"])
            if unit_value is None:
                primary_value = None
                primary_status = "unavailable"
            else:
                incentive = float(request.get("incentive_cost_usd") or 0)
                primary_value = money(outcome_count * (unit_value - incentive) - spend)
        else:
            primary_value = outcome_count
    net_value_per_dollar = (
        round(primary_value / spend, 4)
        if objective == "net_value" and primary_value is not None and spend > 0
        else None
    )

    if delivery_ids:
        placeholders = ",".join("?" for _ in delivery_ids)
        secondary_rows = fetch(
            "secondary",
            f"""SELECT * FROM secondary_reports
                WHERE metric=? AND delivery_id IN ({placeholders})
                ORDER BY reported_on""",
            (request["secondary_metric"], *delivery_ids),
        )
    else:
        secondary_rows = []
    latest_secondary = {}
    for report in secondary_rows:
        if report["reported_on"] <= cutoff and report["delivery_id"] in by_id:
            latest_secondary[report["delivery_id"]] = report

    numerator = denominator = 0
    secondary_pending = False
    secondary_report_refs = []
    for report in latest_secondary.values():
        if report["numerator"] is None:
            if report["settles_on"] and report["settles_on"] > cutoff:
                secondary_pending = True
            continue
        if report["settles_on"] and report["settles_on"] > cutoff:
            secondary_pending = True
            continue
        numerator += int(report["numerator"])
        denominator += int(report["denominator"] or 0)
        secondary_report_refs.append(report)
    secondary_value = (
        round(100.0 * numerator / denominator, 2) if denominator else None
    )
    if secondary_pending and denominator:
        secondary_status = "partial_window"
    elif secondary_pending:
        secondary_status = "pending"
    elif denominator:
        secondary_status = "confirmed"
    else:
        secondary_status = "unavailable"
    secondary_limit = (
        float(request["secondary_limit_pct"])
        if request.get("secondary_limit_pct") not in (None, "")
        else None
    )
    meets_limit = compare(
        secondary_value, request["secondary_operator"], secondary_limit
    )

    return {
        "ad_variant_id": ad_id,
        "scope": {"scope_id": scope["scope_id"]},
        "spend_usd": money(spend),
        "qualifying_outcomes": outcome_count if has_confirmed else None,
        "primary": {
            "name": objective,
            "value": primary_value,
            "unit": "USD" if objective in ("cost_per_outcome", "net_value") else "count",
            "status": primary_status,
        },
        "net_value_per_dollar": net_value_per_dollar,
        "secondary": {
            "name": request["secondary_metric"],
            "value": secondary_value,
            "unit": "percent",
            "status": secondary_status,
            "operator": request["secondary_operator"],
            "limit": secondary_limit,
            "meets_limit": meets_limit,
        },
        "_deliveries": deliveries,
        "_outcomes": outcome_refs,
        "_secondary": secondary_report_refs,
        "_limit": latest_limit(request, scope["scope_id"], ad_id),
    }


def latest_limit(request, scope_id, ad_id):
    limits = fetch(
        "limits",
        """SELECT * FROM ad_limits
           WHERE scope_id=? AND ad_id=? AND effective_on<=? AND reported_on<=?
           ORDER BY effective_on DESC, reported_on DESC LIMIT 1""",
        (scope_id, ad_id, request["as_of"], request["as_of"]),
    )
    return limits[0] if limits else None


def candidate_rank(candidate, objective):
    primary = candidate["primary"]
    secondary = candidate["secondary"]
    if (
        primary["status"] not in ("confirmed", "projected")
        or primary["value"] is None
        or secondary["status"] != "confirmed"
        or secondary["meets_limit"] is not True
    ):
        return None
    if objective == "cost_per_outcome":
        if candidate["qualifying_outcomes"] == 0:
            return None
        return (float(primary["value"]),)
    if objective == "net_value":
        if float(primary["value"]) <= 0:
            return None
        value_per_dollar = candidate.get("net_value_per_dollar")
        if value_per_dollar is None:
            return None
        return (-float(value_per_dollar),)
    return (-float(primary["value"]),)


def spend_cap(request, scope, ad_id, historical_spend, outcomes):
    cutoff = request["as_of"]
    scope_cap = scope["max_spend_usd"]
    cap = float(scope_cap) if scope_cap is not None else float(request["budget_usd"])
    limits = fetch(
        "limits",
        """SELECT * FROM ad_limits
           WHERE scope_id=? AND ad_id=? AND effective_on<=? AND reported_on<=?
           ORDER BY effective_on DESC, reported_on DESC""",
        (scope["scope_id"], ad_id, cutoff, cutoff),
    )
    if limits:
        latest = limits[0]
        if latest["max_spend_usd"] is not None:
            cap = min(cap, float(latest["max_spend_usd"]))
        elif latest["remaining_capacity"] is not None:
            # Capacity is an outcome count; convert it conservatively using observed CPA.
            if outcomes and historical_spend:
                cap = min(
                    cap,
                    float(latest["remaining_capacity"]) * historical_spend / outcomes,
                )
            elif int(latest["remaining_capacity"]) == 0:
                cap = 0.0
    return max(0.0, cap)


def completed_comparisons(request, scopes, campaign_ads):
    """Summarize only completed tests whose delivery arms belong to this case's scope."""
    relevant_scope_ids = {scope["scope_id"] for scope in scopes}
    if not relevant_scope_ids:
        return []
    assignments = fetch(
        "tests",
        "SELECT * FROM ab_tests WHERE reported_on<=? ORDER BY comparison_id, arm_id",
        (request["as_of"],),
    )
    grouped = defaultdict(list)
    for assignment in assignments:
        delivery = fetch(
            "deliveries",
            "SELECT ad_id, scope_id FROM delivery_report WHERE delivery_id=?",
            (assignment["delivery_id"],),
        )
        if delivery and delivery[0]["scope_id"] in relevant_scope_ids:
            if delivery[0]["ad_id"] in campaign_ads:
                grouped[assignment["comparison_id"]].append(
                    (assignment, delivery[0])
                )

    comparisons = []
    for comparison_id, arm_rows in grouped.items():
        changed = sorted({row[0]["changed_element"] for row in arm_rows})
        held_fixed = sorted({
            item.strip()
            for row, _ in arm_rows
            for item in re.split(r"[,;|]", row["held_fixed"])
            if item.strip()
        })
        arms = sorted({row[0]["arm_id"] for row in arm_rows})
        arm_details = defaultdict(list)
        for assignment, delivery in arm_rows:
            arm_details[assignment["arm_id"]].append(
                (assignment["delivery_id"], delivery["scope_id"], delivery["ad_id"])
            )
        findings = []
        for arm_id in arms:
            spend = 0.0
            outcomes = 0
            secondary_num = 0
            secondary_den = 0
            outcome_pending = False
            secondary_pending = False
            delivery_ids = []
            for delivery_id, scope_id, ad_id in arm_details[arm_id]:
                delivery_ids.append(delivery_id)
                delivery = fetch(
                    "deliveries",
                    "SELECT spend_usd FROM delivery_report WHERE delivery_id=?",
                    (delivery_id,),
                )
                if delivery:
                    spend += float(delivery[0]["spend_usd"])
                outcome = fetch(
                    "outcomes",
                    """SELECT * FROM outcome_reports WHERE delivery_id=? AND event=?
                       AND reported_on<=? ORDER BY reported_on DESC LIMIT 1""",
                    (delivery_id, request["success_event"], request["as_of"]),
                )
                if outcome:
                    report = outcome[0]
                    if report["count"] is None or (
                        report["settles_on"] and report["settles_on"] > request["as_of"]
                    ):
                        outcome_pending = True
                    else:
                        outcomes += int(report["count"])
                else:
                    outcome_pending = True
                secondary = fetch(
                    "secondary",
                    """SELECT * FROM secondary_reports WHERE delivery_id=? AND metric=?
                       AND reported_on<=? ORDER BY reported_on DESC LIMIT 1""",
                    (delivery_id, request["secondary_metric"], request["as_of"]),
                )
                if secondary:
                    report = secondary[0]
                    if report["numerator"] is None or (
                        report["settles_on"] and report["settles_on"] > request["as_of"]
                    ):
                        secondary_pending = True
                    else:
                        secondary_num += int(report["numerator"])
                        secondary_den += int(report["denominator"] or 0)
                else:
                    secondary_pending = True

            primary_value = None
            if not outcome_pending or outcomes:
                if request["objective"] == "cost_per_outcome":
                    primary_value = money(spend / outcomes) if outcomes else None
                elif request["objective"] == "net_value":
                    contribution = contribution_per_outcome(
                        request,
                        arm_details[arm_id][0][2],
                        arm_details[arm_id][0][1],
                    )
                    incentive = float(request.get("incentive_cost_usd") or 0)
                    primary_value = (
                        money(outcomes * (contribution - incentive) - spend)
                        if contribution is not None
                        else None
                    )
                else:
                    primary_value = outcomes
            secondary_value = (
                round(secondary_num * 100.0 / secondary_den, 2)
                if secondary_den
                else None
            )
            status_note = "pending" if outcome_pending else "settled"
            secondary_note = "pending" if secondary_pending else "settled"
            secondary_pass = compare(
                secondary_value,
                request["secondary_operator"],
                float(request["secondary_limit_pct"])
                if request.get("secondary_limit_pct") else None,
            )
            result_text = (
                f"{arm_id} ({', '.join(delivery_ids)}): spend ${money(spend)}, "
                f"{outcomes} qualifying outcomes ({status_note}), "
                f"{request['objective']}={primary_value}; "
                f"{request['secondary_metric']}={secondary_value}% "
                f"from {secondary_num}/{secondary_den} ({secondary_note}, "
                f"meets limit={secondary_pass})."
            )
            findings.append(result_text)
        comparisons.append({
            "status": "analyzed",
            "comparison_id": comparison_id,
            "arms": arms,
            "varied": changed,
            "held_fixed": held_fixed,
            "finding": " ".join(findings),
        })
    return comparisons


def creative_notes(request, candidates):
    question = request["question"].lower()
    asks_creative = any(
        term in question
        for term in ("creative", "edit", "opening", "copy", "message", "test", "cta", "headline")
    )
    if not asks_creative:
        return []
    notes = []
    for candidate in candidates:
        ads = fetch("ads", "SELECT * FROM ads WHERE ad_id=?", (candidate["ad_variant_id"],))
        if not ads:
            continue
        ad = ads[0]
        if ad["ad_source"] != "campaign":
            continue
        video_segments = []
        if ad["media_path"].lower().endswith(".mp4"):
            for delivery in candidate["_deliveries"]:
                video_segments.extend(fetch(
                    "video",
                    """SELECT * FROM video_segment_metrics
                       WHERE delivery_id=? AND reported_on<=?
                       ORDER BY cta_clicks DESC, segment_start_ms""",
                    (delivery["delivery_id"], request["as_of"]),
                ))
        if video_segments:
            segment = video_segments[0]
            start = segment["segment_start_ms"]
            end = segment["segment_end_ms"]
            reference = (
                f"{start // 60000:02d}:{(start // 1000) % 60:02d}"
                f"-{end // 60000:02d}:{(end // 1000) % 60:02d}"
            )
            notes.append({
                "ad_variant_id": ad["ad_id"],
                "element": "video opening",
                "reference": reference,
                "proposed_change": "Test moving this observed segment into the opening; hold audience, offer, CTA, placement, and spend fixed.",
                "reason": "The segment report shows engagement, while rollout funding remains conditional on qualifying outcomes and the secondary limit.",
                "source_id": segment["segment_report_id"],
            })
        elif ad["ad_copy"] or ad["cta"]:
            notes.append({
                "ad_variant_id": ad["ad_id"],
                "element": "copy and CTA",
                "reference": " ".join(part for part in (ad["ad_copy"], ad["cta"]) if part),
                "proposed_change": "Keep the approved copy and CTA for this rollout. If testing, change only one message element and hold audience, offer, placement, and spend fixed.",
                "reason": "The current ad record grounds the creative; performance claims should be based on the qualifying outcome and secondary reports.",
                "source_id": ad["ad_id"],
            })
        if len(notes) >= 2:
            break
    return notes


def source_refs(request, scopes, candidates, comparisons, creative):
    refs = [{
        "source_id": request["case_id"],
        "detail": (
            f"Request budget ${money(request['budget_usd'])}; cutoff {request['as_of']}; "
            f"optimize {request['objective']} and protect {request['secondary_metric']} "
            f"{request['secondary_operator']} {request['secondary_limit_pct']}%."
        ),
    }]
    for scope in scopes:
        refs.append({
            "source_id": scope["scope_id"],
            "detail": (
                f"{scope['region'] or scope['country']} / {scope['audience']} / "
                f"{scope['platform']} / {scope['channel']}; "
                f"eligibility={scope['eligible']}, spend cap={scope['max_spend_usd']}."
            ),
        })
    for candidate in candidates:
        for report in candidate["_outcomes"]:
            refs.append({
                "source_id": report["report_id"],
                "detail": (
                    f"{candidate['ad_variant_id']} outcome {report['count']} "
                    f"for {candidate['scope']['scope_id']}."
                ),
            })
        for report in candidate["_secondary"]:
            refs.append({
                "source_id": report["report_id"],
                "detail": (
                    f"{candidate['ad_variant_id']} secondary count "
                    f"{report['numerator']}/{report['denominator']} "
                    f"for {candidate['scope']['scope_id']}."
                ),
            })
        for delivery in candidate["_deliveries"]:
            refs.append({
                "source_id": delivery["delivery_id"],
                "detail": (
                    f"{delivery['ad_id']} delivery in {candidate['scope']['scope_id']} "
                    f"on {delivery['delivery_date']}; spend ${money(delivery['spend_usd'])}."
                ),
            })
        if candidate["_limit"]:
            refs.append({
                "source_id": candidate["_limit"]["limit_id"],
                "detail": (
                    f"Applicable ad limit for {candidate['ad_variant_id']} in "
                    f"{candidate['scope']['scope_id']}: {candidate['_limit']['reason']}"
                ),
            })
    for comparison in comparisons:
        refs.append({
            "source_id": comparison["comparison_id"],
            "detail": "Completed comparison assignment and held-fixed design available by cutoff.",
        })
    for note in creative:
        refs.append({
            "source_id": note["source_id"],
            "detail": f"Creative reference for {note['ad_variant_id']}: {note['reference']}.",
        })
    result = []
    seen = set()
    for item in refs:
        key = (item["source_id"], item["detail"])
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def generate_case(request):
    scopes = fetch(
        "scopes",
        "SELECT * FROM case_scopes WHERE case_id=? ORDER BY scope_id",
        (request["case_id"],),
    )
    campaign_ads = fetch(
        "ads",
        "SELECT ad_id FROM ads WHERE campaign_id=? AND ad_source='campaign' ORDER BY ad_id",
        (request["campaign_id"],),
    )
    ad_ids = {row["ad_id"] for row in campaign_ads}

    candidates = []
    for scope in scopes:
        if scope["eligible"] != 1:
            continue
        for ad_id in sorted(ad_ids):
            candidate = metric_evidence(request, scope, ad_id)
            if candidate["_deliveries"]:
                candidates.append(candidate)

    candidates.sort(key=lambda item: (item["scope"]["scope_id"], item["ad_variant_id"]))
    question = request["question"].lower()
    indivisible_booking = (
        "at most one complete block" in question and "no partial blocks" in question
    )
    full_budget_alternatives = "full-budget alternatives" in question
    single_booking = indivisible_booking or full_budget_alternatives
    ranked = []
    for candidate in candidates:
        scope = next(s for s in scopes if s["scope_id"] == candidate["scope"]["scope_id"])
        cap = spend_cap(
            request,
            scope,
            candidate["ad_variant_id"],
            candidate["spend_usd"],
            candidate["qualifying_outcomes"] or 0,
        )
        if single_booking:
            historical_outcomes = candidate["qualifying_outcomes"]
            if (
                candidate["primary"]["status"] != "confirmed"
                or historical_outcomes is None
                or candidate["spend_usd"] <= 0
                or candidate["secondary"]["status"] != "confirmed"
                or candidate["secondary"]["meets_limit"] is not True
                or cap <= 0
                or cap > float(request["budget_usd"])
            ):
                continue
            projected_outcomes = int(
                cap * historical_outcomes / candidate["spend_usd"]
            )
            candidate["projected_outcomes"] = projected_outcomes
            candidate["reservation_usd"] = money(cap)
            if indivisible_booking:
                candidate["primary"] = {
                    "name": request["objective"],
                    "value": projected_outcomes,
                    "unit": "count",
                    "status": "projected",
                }
            else:
                contribution = contribution_per_outcome(
                    request,
                    candidate["ad_variant_id"],
                    candidate["scope"]["scope_id"],
                )
                if contribution is None:
                    candidate["primary"] = {
                        "name": request["objective"],
                        "value": None,
                        "unit": "USD",
                        "status": "unavailable",
                    }
                    continue
                incentive = float(request.get("incentive_cost_usd") or 0)
                projected_net = money(
                    projected_outcomes * (contribution - incentive) - cap
                )
                candidate["primary"] = {
                    "name": request["objective"],
                    "value": projected_net,
                    "unit": "USD",
                    "status": "projected",
                }
                candidate["net_value_per_dollar"] = round(
                    projected_net / cap, 4
                )
                if projected_net <= 0:
                    continue
            candidate["_projected_booking"] = True
        rank = candidate_rank(candidate, request["objective"])
        if rank is not None:
            if cap > 0:
                ranked.append((rank, candidate, scope, cap))
    ranked.sort(key=lambda item: (item[0], item[1]["scope"]["scope_id"], item[1]["ad_variant_id"]))

    budget = float(request["budget_usd"])
    remaining = budget
    allocations = []
    selected = []
    scope_remaining = {
        scope["scope_id"]: (
            float(scope["max_spend_usd"])
            if scope["max_spend_usd"] is not None
            else budget
        )
        for scope in scopes
    }
    for _, candidate, _, cap in ranked:
        if remaining <= 0:
            break
        scope_id = candidate["scope"]["scope_id"]
        amount = money(min(remaining, cap, scope_remaining[scope_id]))
        if single_booking:
            if amount < cap:
                continue
            amount = money(cap)
        if amount <= 0:
            continue
        allocations.append({
            "ad_variant_id": candidate["ad_variant_id"],
            "scope": candidate["scope"],
            "allocation_usd": amount,
        })
        remaining = money(remaining - amount)
        scope_remaining[scope_id] = money(scope_remaining[scope_id] - amount)
        selected.append(candidate)
        if single_booking:
            break

    decision_metrics = []
    for candidate in candidates:
        decision_metrics.append({
            key: candidate[key]
            for key in (
                "ad_variant_id",
                "scope",
                "spend_usd",
                "qualifying_outcomes",
                "primary",
                "secondary",
                "net_value_per_dollar",
            )
        })
        if candidate.get("_projected_booking"):
            decision_metrics[-1]["projected_outcomes"] = candidate["projected_outcomes"]
            decision_metrics[-1]["reservation_usd"] = candidate["reservation_usd"]

    comparisons = completed_comparisons(request, scopes, ad_ids)
    creative = creative_notes(request, selected)
    refs = source_refs(request, scopes, candidates, comparisons, creative)
    if allocations:
        selected_desc = ", ".join(
            f"{item['ad_variant_id']} in {item['scope']['scope_id']}"
            for item in allocations
        )
        net_value_note = ""
        if request["objective"] == "net_value" and selected:
            rate = selected[0].get("net_value_per_dollar")
            if rate is not None:
                net_value_note = (
                    f" Net-value placements are prioritized by contribution per observed "
                    f"ad dollar; the lead candidate returned ${rate:.2f} per $1."
                )
        rationale = (
            f"Fund {selected_desc} using settled, eligible delivery evidence available by "
            f"{request['as_of']}. Each selected placement passed the requested "
            f"{request['secondary_metric']} {request['secondary_operator']} "
            f"{request['secondary_limit_pct']}% check; allocations total "
            f"${money(budget - remaining)} and ${money(remaining)} remains unallocated."
            f"{net_value_note}"
        )
    elif request["objective"] == "net_value" and candidates and all(
        candidate["primary"]["value"] is None for candidate in candidates
    ):
        rationale = (
            "Leave the budget unallocated because the available records do not establish "
            "signed contribution per qualifying outcome; a positive net-value booking cannot "
            f"be supported by {request['as_of']}."
        )
    else:
        rationale = (
            f"No eligible candidate had both confirmed primary evidence and a confirmed pass "
            f"of the {request['secondary_metric']} limit by {request['as_of']}; "
            f"leave the ${money(budget)} budget unallocated pending settled evidence."
        )

    return {
        "case_id": request["case_id"],
        "allocations_json": compact(allocations),
        "unallocated_budget_usd": money(remaining),
        "decision_metrics_json": compact(decision_metrics),
        "creative_recommendations_json": compact(creative),
        "comparisons_json": compact(comparisons),
        "evidence_refs_json": compact(refs),
        "rationale": rationale,
    }


def main():
    with (DATA / "marketing_requests.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        requests = list(csv.DictReader(handle))
    for request in requests:
        for field in ("budget_usd", "outcome_value_usd", "incentive_cost_usd", "secondary_limit_pct"):
            if request[field] == "":
                request[field] = None
    results = [generate_case(request) for request in requests]
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {len(results)} plans to {OUTPUT}")


if __name__ == "__main__":
    main()
