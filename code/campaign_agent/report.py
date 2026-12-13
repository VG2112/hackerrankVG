"""Turn a ``Plan`` into the eight-cell output contract.

Everything here is derived from the same cutoff-aware candidates used for the
allocation.  Metrics keep confirmed, pending, unavailable and projected states
distinct; creative claims either cite an inspected file or say inspection was
unavailable.
"""
from __future__ import annotations

import re
from typing import Any

from . import interpret
from .models import Allocation, Candidate, Plan
from .planner import best_per_scope_ad, rank_key


def money(value: float | None) -> float | None:
    return None if value is None else round(float(value), 2)


def _objective_label(objective: str) -> str:
    return {
        "cost_per_outcome": "lower cost per qualifying outcome",
        "max_confirmed_outcomes": "more confirmed qualifying outcomes",
        "net_value": "higher positive net contribution",
    }.get(objective, objective.replace("_", " "))


def _ts(milliseconds: int | None) -> str:
    if milliseconds is None:
        return "00:00"
    seconds = milliseconds / 1000.0
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    return f"{minutes:02d}:{remainder:05.2f}".replace(".", "–", 0)


def _timestamp(ms: int | None) -> str:
    if ms is None:
        return "00:00"
    total = ms / 1000.0
    return f"{int(total // 60):02d}:{int(total % 60):02d}"


def _secondary_status(candidate: Candidate) -> str:
    if candidate.bound:
        return "pending"
    return candidate.secondary_status


def _report_status(candidate: Candidate) -> str:
    if candidate.projected_count is not None:
        return "projected"
    return candidate.primary_status


def metric_objects(plan: Plan, corpus) -> list[dict[str, Any]]:
    request = plan.request
    chosen_by_key = {(a.scope_id, a.ad_id): a for a in plan.allocations}
    # Projected block alternatives are reported in the rationale and trace.
    # They are not treated as realised delivery metrics because the historical
    # delivery's spend/count pair would no longer match the projected value.
    candidates = [
        candidate
        for candidate in best_per_scope_ad(plan.candidates, request.objective)
        if candidate.projected_count is None
    ]
    candidates.sort(key=lambda c: (0 if c.key() in chosen_by_key else 1, rank_key(request.objective, c)))

    metrics: list[dict[str, Any]] = []
    for candidate in candidates[:20]:
        primary_value: float | None
        count = candidate.count
        if request.objective == "cost_per_outcome":
            primary_value = candidate.cpo
            unit = "USD"
        elif request.objective == "max_confirmed_outcomes":
            primary_value = count
            unit = "count"
        elif request.objective == "net_value":
            primary_value = candidate.net
            unit = "USD"
        else:
            primary_value = candidate.cpo
            unit = "USD"
        secondary: dict[str, Any] = {
            "name": request.secondary_metric,
            "value": round(candidate.secondary_value, 2) if candidate.secondary_value is not None else None,
            "unit": "percent",
            "status": _secondary_status(candidate),
            "operator": request.secondary_operator,
            "limit": request.secondary_limit_pct,
            "meets_limit": candidate.meets_secondary,
        }
        if candidate.secondary:
            secondary["numerator"] = candidate.secondary.get("numerator")
            secondary["denominator"] = candidate.secondary.get("denominator")
            secondary["window_days"] = candidate.secondary.get("window_days")
        if candidate.bound:
            secondary["best_case_pct"] = candidate.bound.get("best_case_pct")
            secondary["worst_case_pct"] = candidate.bound.get("worst_case_pct")
            secondary["tolerated_additional_misroutes"] = candidate.bound.get("tolerated_additional_misroutes")
            secondary["unresolved"] = candidate.bound.get("unresolved")
            secondary["bound_basis"] = "explicit fixed-denominator worst case; observed report remains pending"
        result = {
            "ad_variant_id": candidate.ad_id,
            "scope": {"scope_id": candidate.scope_id},
            "spend_usd": money(candidate.block_price if candidate.projected_count is not None else candidate.spend),
            "qualifying_outcomes": count,
            "primary": {
                "name": request.objective,
                "value": money(primary_value) if primary_value is not None else None,
                "unit": unit,
                "status": _report_status(candidate),
            },
            "secondary": secondary,
        }
        if candidate.projected_count is not None:
            result["projection_basis"] = "whole outcomes projected from the block price and historical delivery"
        if candidate.reason and not candidate.fundable and candidate.key() not in chosen_by_key:
            result["assessment"] = candidate.reason
        metrics.append(result)
    return metrics


def _best_segment(corpus, candidate: Candidate, cutoff: str) -> dict[str, Any] | None:
    segments = corpus.video_segments(candidate.delivery_id, cutoff)
    if not segments:
        return None
    def score(segment: dict[str, Any]):
        starts = segment.get("playbacks_at_start") or 0
        clicks = segment.get("cta_clicks")
        rate = (clicks / starts) if starts and clicks is not None else -1
        return (rate, clicks or 0)
    return max(segments, key=score)


def _creative_reference(media: dict[str, Any] | None, segment: dict[str, Any] | None) -> str:
    parts: list[str] = []
    if segment:
        parts.append(f"{_timestamp(segment.get('segment_start_ms'))}–{_timestamp(segment.get('segment_end_ms'))}")
    if media and media.get("status") in ("inspected", "partial"):
        details = media.get("details") or []
        for detail in details:
            description = str(detail.get("description") or "").strip()
            timestamp = detail.get("timestamp")
            if description:
                parts.append(f"{timestamp}: {description}" if timestamp else description)
                break
        if len(parts) == 0 or (len(parts) == 1 and not details):
            if media.get("opening"):
                parts.append(str(media["opening"]))
            elif media.get("summary"):
                parts.append(str(media["summary"])[:280])
    return " | ".join(parts)[:500]


def creative_objects(plan: Plan, corpus, media_info: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    request = plan.request
    selected: list[tuple[str, Candidate | None, Allocation | None]] = []
    for allocation in plan.allocations[:3]:
        selected.append((allocation.ad_id, allocation.candidate, allocation))
    if not selected:
        top = best_per_scope_ad([c for c in plan.candidates if c.fundable], request.objective)
        for candidate in top[:2]:
            selected.append((candidate.ad_id, candidate, None))
    if not selected:
        # Still give the client a keep/test direction based on the strongest
        # available evidence, without claiming it was fundable.
        top = best_per_scope_ad(plan.candidates, request.objective)
        for candidate in top[:1]:
            selected.append((candidate.ad_id, candidate, None))

    creatives: list[dict[str, Any]] = []
    for ad_id, candidate, allocation in selected:
        ad = corpus.ad(ad_id) or {}
        media = media_info.get(ad_id)
        segment = _best_segment(corpus, candidate, request.as_of) if candidate else None
        copy = str(ad.get("ad_copy") or "").strip()
        cta = str(ad.get("cta") or "").strip()
        element = "video opening" if (media or {}).get("frames") else ("image crop" if media and media.get("status") in ("inspected", "partial") else "copy and CTA")
        reference_parts = []
        if media and media.get("status") in ("inspected", "partial"):
            ref = _creative_reference(media, segment)
            if ref:
                reference_parts.append(ref)
        if copy:
            reference_parts.append(f'copy: "{copy[:220]}"')
        if cta:
            reference_parts.append(f'CTA: "{cta[:80]}"')
        reference = " | ".join(reference_parts)[:700]
        proposed_change = None
        reason = None
        if media and media.get("status") in ("inspected", "partial"):
            proposed_change = media.get("recommendation")
            if segment and (media.get("frames") or (media.get("files") and any(str(f).lower().endswith((".mp4", ".mov")) for f in media.get("files", [])))):
                start = _timestamp(segment.get("segment_start_ms"))
                end = _timestamp(segment.get("segment_end_ms"))
                detail = (media.get("details") or [{}])[0].get("description") if media.get("details") else None
                proposed_change = (
                    f"Keep the funded creative and test moving the {start}–{end} segment"
                    + (f" ({detail[:160]})" if detail else "")
                    + " to the opening while holding audience, offer, copy, CTA, placement, and spend fixed."
                )
            if not proposed_change:
                proposed_change = "Keep the inspected creative's clear product detail and test one isolated opening or crop change."
            reason = (
                f"The funded placement is supported by {candidate.primary_status if candidate else 'the available'} "
                f"{request.success_event} evidence"
                + (f" at ${candidate.cpo:.2f} per outcome" if candidate and candidate.cpo is not None else "")
                + (f"; secondary {request.secondary_metric} is {candidate.secondary_value:.2f}% against the {request.secondary_limit_pct}% limit" if candidate and candidate.secondary_value is not None else "")
                + "."
            )
        else:
            proposed_change = (
                f"Keep the approved copy and CTA"
                + (f' ("{copy[:160]}")' if copy else "")
                + "; test one isolated opening or image-crop change next. Visual inspection was unavailable, so no unseen detail is claimed."
            )
            reason = "No inspected visual evidence was available; the recommendation is limited to the catalog copy and the measured delivery."
        source_id = (segment or {}).get("segment_report_id") or ad_id
        creative = {
            "ad_variant_id": ad_id,
            "element": element,
            "reference": reference or None,
            "proposed_change": proposed_change,
            "reason": reason,
            "source_id": source_id,
        }
        if media:
            creative["media_status"] = media.get("status")
        if allocation:
            creative["funded_allocation_usd"] = allocation.amount
        creatives.append(creative)

    if interpret.needs_new_creative(request.question):
        base = creatives[0] if creatives else None
        creatives.append(
            {
                "ad_variant_id": None,
                "element": "new image or video brief",
                "reference": (base or {}).get("reference"),
                "proposed_change": (
                    "Show the product and the concrete customer action in the first frame; add a short headline naming the offer "
                    "and a CTA that states the next step. Keep the campaign's approved audience and measurement definition."
                ),
                "reason": "The request asks for a new creative; this brief carries over the clearest inspected product detail and the measured qualifying action.",
                "source_id": (base or {}).get("source_id"),
            }
        )
    return creatives


def _split_fixed(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    text = str(value or "")
    if ";" in text:
        return [x.strip() for x in text.split(";") if x.strip()]
    if "," in text:
        return [x.strip() for x in text.split(",") if x.strip()]
    return [text.strip()] if text.strip() else []


def _arm_result(corpus, request, deliveries: list[dict[str, Any]]) -> dict[str, Any]:
    spend = 0.0
    outcomes = 0
    numerator = 0
    denominator = 0
    pending = False
    report_ids: list[str] = []
    for delivery in deliveries:
        spend += float(delivery.get("spend_usd") or 0)
        outcome = corpus.outcome(delivery["delivery_id"], request.success_event, request.as_of)
        secondary = corpus.secondary(delivery["delivery_id"], request.secondary_metric, request.as_of)
        if outcome:
            report_ids.append(outcome["report_id"])
            if outcome.get("count") is None:
                pending = True
            else:
                outcomes += int(outcome["count"])
        if secondary:
            report_ids.append(secondary["report_id"])
            if secondary.get("numerator") is None or secondary.get("denominator") is None:
                pending = True
            else:
                numerator += int(secondary["numerator"])
                denominator += int(secondary["denominator"])
    cpo = spend / outcomes if outcomes else None
    rate = interpret.ratio_pct(numerator, denominator)
    return {
        "spend_usd": money(spend),
        "qualifying_outcomes": None if pending and outcomes == 0 else outcomes,
        "cost_per_outcome": money(cpo),
        "secondary_value_pct": round(rate, 2) if rate is not None else None,
        "secondary_numerator": numerator if denominator else None,
        "secondary_denominator": denominator if denominator else None,
        "meets_secondary": interpret.meets(rate, request.secondary_operator, request.secondary_limit_pct),
        "pending": pending,
        "report_ids": sorted(set(report_ids)),
        "delivery_ids": [d["delivery_id"] for d in deliveries],
    }


def comparison_objects(plan: Plan, corpus, media_info: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    request = plan.request
    scope_ids = [s["scope_id"] for s in corpus.case_scopes(request.case_id)]
    groups = corpus.comparisons(scope_ids, request.as_of)
    comparisons: list[dict[str, Any]] = []
    analyzed_ids: set[str] = set()
    for comparison_id, rows in sorted(groups.items()):
        arms: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            arms.setdefault(row["arm_id"], []).append(row["delivery"])
        if len(arms) < 2:
            continue
        arm_ids = sorted(arms)
        results = {arm: _arm_result(corpus, request, arms[arm]) for arm in arm_ids}
        varied = _split_fixed(rows[0].get("changed_element"))
        held = _split_fixed(rows[0].get("held_fixed"))
        pieces = []
        for arm in arm_ids:
            result = results[arm]
            pieces.append(
                f"{arm}: {result['qualifying_outcomes']} outcomes at "
                f"{'$' + format(result['cost_per_outcome'], '.2f') if result['cost_per_outcome'] is not None else 'unavailable cost'}, "
                f"secondary {result['secondary_value_pct'] if result['secondary_value_pct'] is not None else 'pending'}% "
                f"({'passes' if result['meets_secondary'] is True else 'fails' if result['meets_secondary'] is False else 'cannot confirm'} the {request.secondary_limit_pct}% limit)"
            )
        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": comparison_id,
                "arms": arm_ids,
                "varied": varied,
                "held_fixed": held,
                "finding": "; ".join(pieces) + ".",
                "arm_results": results,
            }
        )
        analyzed_ids.add(comparison_id)

    should_propose = interpret.needs_test(request.question) or (not comparisons and "?" in request.question and re.search(r"\b(test|comparison|a/b|experiment)\b", request.question, re.I))
    if should_propose:
        creatives = creative_objects(plan, corpus, media_info)
        edit = creatives[0] if creatives else {}
        varied = [str(edit.get("element") or "one isolated creative element")]
        arms = ["current creative", f'{varied[0]} change']
        held = ["audience", "offer", "copy", "CTA", "placement", "measurement window", "spend per arm"]
        decision = (
            f"Switch only if the edit improves {_objective_label(request.objective)} and "
            f"{request.secondary_metric} remains {request.secondary_operator} {request.secondary_limit_pct}% after both arms settle."
        )
        proposed: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": arms,
            "varied": varied,
            "held_fixed": held,
            "decision_rule": decision,
        }
        costs = interpret.test_cost(request.question)
        if costs:
            available = max(plan.unallocated, 0.0)
            proposed["estimated_cost_usd"] = costs["estimated_cost_usd"]
            proposed["available_for_test_usd"] = money(available)
            proposed["fits_budget"] = available + 1e-9 >= costs["estimated_cost_usd"]
            proposed["per_arm_usd"] = costs["per_arm_usd"]
            if costs.get("fee_usd"):
                proposed["one_time_fee_usd"] = costs["fee_usd"]
            if costs.get("deadline_text") or re.search(r"\b(readout|deadline)\b", request.question, re.I):
                days = interpret.days_between(request.as_of, request.decision_deadline)
                required = 14
                proposed["fits_deadline"] = days is not None and days >= required
                proposed["days_available"] = days
                proposed["days_required_for_delivery_and_reporting"] = required
        comparisons.append(proposed)
    return comparisons


def evidence_objects(plan: Plan, corpus, media_info: dict[str, dict[str, Any]], comparisons: list[dict[str, Any]]) -> list[dict[str, Any]]:
    request = plan.request
    refs: list[dict[str, Any]] = []

    def add(source_id: str | None, detail: str) -> None:
        if not source_id or not detail:
            return
        item = {"source_id": str(source_id), "detail": str(detail)[:500]}
        if item not in refs:
            refs.append(item)

    add(
        request.case_id,
        f"{_objective_label(request.objective)}; budget ${money(request.budget_usd):.2f}; evidence cutoff {request.as_of}.",
    )
    brief = plan.brief
    add(f"brief:{request.campaign_id}", f"Campaign brief for {brief.get('brand')}" + (f" at {brief.get('path')}" if brief.get("path") else " was unavailable") + ".")

    scopes = {s["scope_id"]: s for s in corpus.case_scopes(request.case_id)}
    for scope_id, scope in scopes.items():
        status = "eligible" if int(scope.get("eligible") or 0) == 1 else "ineligible"
        cap = "uncapped by scope" if scope.get("max_spend_usd") is None else f"spend cap ${money(scope['max_spend_usd']):.2f}"
        add(scope_id, f"{status} placement in {scope.get('region') or scope.get('country')}; {cap}.")

    included = best_per_scope_ad(plan.candidates, request.objective)[:12]
    allocated_keys = {(allocation.scope_id, allocation.ad_id) for allocation in plan.allocations}
    included_keys = {candidate.key() for candidate in included}
    for allocation in plan.allocations:
        if allocation.candidate is not None and allocation.candidate.key() not in included_keys:
            included.append(allocation.candidate)
            included_keys.add(allocation.candidate.key())
    if plan.allocations:
        keys = {a.key for a in plan.allocations if hasattr(a, "key")}
    else:
        keys = set()
    for candidate in included:
        if candidate.outcome:
            add(candidate.outcome.get("report_id"), f"{candidate.ad_id} in {candidate.scope_id} reported {candidate.count} {request.success_event} by the cutoff.")
        if candidate.secondary:
            numerator = candidate.secondary.get("numerator")
            denominator = candidate.secondary.get("denominator")
            state = "pending" if numerator is None else f"{numerator} of {denominator}"
            add(candidate.secondary.get("report_id"), f"{request.secondary_metric} for {candidate.ad_id} in {candidate.scope_id}: {state}.")
        add(candidate.delivery_id, f"Delivery of {candidate.ad_id} in {candidate.scope_id}; historical spend ${money(candidate.spend):.2f}.")
        if candidate.ad_limit:
            add(candidate.ad_limit.get("limit_id"), f"Limit for {candidate.ad_id} in {candidate.scope_id}: ${money(candidate.ad_limit.get('max_spend_usd'))} additional spend"
                + (f", {candidate.ad_limit.get('remaining_capacity')} capacity" if candidate.ad_limit.get("remaining_capacity") is not None else "")
                + f"; effective {candidate.ad_limit.get('effective_on')}.")
        add(candidate.ad_id, f"Creative catalog entry for {candidate.ad_id}" + (f" with media {candidate.ad.get('media_path')}" if candidate.ad.get("media_path") else " with no media path") + ".")

    for allocation in plan.allocations:
        candidate = allocation.candidate
        if candidate:
            segment = _best_segment(corpus, candidate, request.as_of)
            if segment:
                add(segment.get("segment_report_id"), f"Video segment {_timestamp(segment.get('segment_start_ms'))}–{_timestamp(segment.get('segment_end_ms'))}: {segment.get('cta_clicks')} CTA clicks from {segment.get('playbacks_at_start')} playbacks at start.")
    for ad_id, media in media_info.items():
        if media.get("status") in ("inspected", "partial"):
            add(ad_id, f"Inspected {len(media.get('files') or [])} media file(s); {media.get('summary', '')[:240]}")
        elif media.get("status") == "unavailable":
            add(ad_id, f"Visual inspection unavailable: {media.get('reason')}")
    for comparison in comparisons:
        if comparison.get("comparison_id"):
            add(comparison["comparison_id"], f"Completed comparison {'/'.join(comparison.get('arms', []))}: {comparison.get('finding', '')[:260]}")
    return refs[:60]


def rationale(plan: Plan, corpus, comparisons: list[dict[str, Any]]) -> str:
    request = plan.request
    allocations = plan.allocations
    spent = plan.spent
    unallocated = plan.unallocated
    if allocations:
        parts = [
            f"Fund {len(allocations)} placement(s) from evidence published by {request.as_of}: "
            + ", ".join(f"{a.ad_id} in {a.scope_id} for ${a.amount:.2f}" for a in allocations)
            + "."
        ]
        if plan.special.get("mode") == "block":
            chosen = plan.special.get("chosen") or {}
            parts.append(
                f"The request buys one complete block, so the plan takes the best qualifying block"
                + (f" ({chosen.get('ad_id')} at ${chosen.get('price_usd'):.2f}, projected {chosen.get('projected_count')} outcomes)" if chosen else "")
                + " rather than a partial placement."
            )
        elif plan.special.get("mode") == "fixed_options":
            chosen = plan.special.get("chosen") or {}
            if chosen:
                parts.append(
                    f"The fixed menu selection is {', '.join(chosen.get('options', []))}: {chosen.get('projected_orders')} projected outcomes for ${chosen.get('spend_usd'):.2f} at {chosen.get('secondary_rate_pct')}% combined secondary."
                )
        if plan.special.get("bound"):
            bound = plan.special["bound"]
            parts.append(
                f"The pending audit is handled as an explicit worst-case bound: {bound.get('known_misroutes')} known plus {bound.get('unresolved')} unresolved in a fixed {bound.get('denominator')} cohort gives a {bound.get('worst_case_pct')}% worst case ({bound.get('best_case_pct')}% best case); it "
                + ("passes" if bound.get("meets_limit") else "fails")
                + f" the {request.secondary_limit_pct}% ceiling. The observed report remains pending."
            )
        selected = [a.candidate for a in allocations if a.candidate]
        if selected:
            pass_count = sum(1 for c in selected if c.meets_secondary is True)
            parts.append(
                f"Every funded candidate has confirmed qualifying outcomes and an unrounded secondary check; {pass_count} of {len(selected)} pass the {request.secondary_operator} {request.secondary_limit_pct}% limit."
            )
        if unallocated > 0:
            parts.append(
                f"${unallocated:.2f} remains unallocated because budget, scope caps, ad limits, or unsupported evidence bound the rollout."
            )
        else:
            parts.append("The full budget is committed within the applicable caps.")
    else:
        blockers = []
        for candidate in plan.candidates:
            if candidate.reason and candidate.reason not in blockers:
                blockers.append(candidate.reason)
        if plan.special.get("mode") == "fixed_options":
            blockers.append("no fixed menu combination fits the budget, caps, and combined secondary ceiling")
        if plan.special.get("mode") == "block":
            blockers.append("no complete block has settled evidence that fits the budget, caps, and secondary ceiling")
        parts = [f"No spend is supported by the evidence available on {request.as_of}."]
        if blockers:
            parts.append("Blocking conditions: " + "; ".join(blockers[:4]) + ".")
        parts.append(f"The full ${unallocated:.2f} remains unallocated rather than funding pending or non-compliant evidence.")
    if comparisons:
        analyzed = [c for c in comparisons if c.get("status") == "analyzed"]
        if analyzed:
            parts.append("A completed comparison was reviewed arm by arm; the finding and pending states are in comparisons_json.")
        if any(c.get("status") == "proposed" for c in comparisons):
            parts.append("The proposed follow-up keeps the audience, offer, placement, and spend per arm fixed and states the switch rule.")
    return " ".join(parts)[:1400]


def output_row(plan: Plan, corpus, media_info: dict[str, dict[str, Any]]) -> dict[str, Any]:
    comparisons = comparison_objects(plan, corpus, media_info)
    metrics = metric_objects(plan, corpus)
    creatives = creative_objects(plan, corpus, media_info)
    evidence = evidence_objects(plan, corpus, media_info, comparisons)
    allocations = [
        {"ad_variant_id": a.ad_id, "scope": {"scope_id": a.scope_id}, "allocation_usd": money(a.amount)}
        for a in plan.allocations
    ]
    return {
        "case_id": plan.request.case_id,
        "allocations_json": allocations,
        "unallocated_budget_usd": money(plan.unallocated),
        "decision_metrics_json": metrics,
        "creative_recommendations_json": creatives,
        "comparisons_json": comparisons,
        "evidence_refs_json": evidence,
        "rationale": rationale(plan, corpus, comparisons),
    }
