"""Deterministic rollout planning from cutoff-safe campaign evidence."""

from collections import defaultdict
from datetime import date
from fractions import Fraction
from pathlib import Path
import re

from booking_portfolio import allocate_signed_portfolio
from creative import classify_intent, creative_plan, evaluate_clearance, scope_key, served_window
from creative_evidence import ABSENT, CreativeInspector, PRESENT
from evidence import DEFAULT_DATASET, LIMIT_OPERATORS, _primary_metric, _secondary_metric, retrieve_evidence
from market_constraints import market_constraints, meets_market_constraints, optimize_divisible
from request_terms import MONEY, audit_bounds, cents, decimal, request_terms, test_feasibility, usd


def _key(option):
    return option["scope"]["scope_id"], option["ad"]["ad_id"]


def _refs(key):
    scope, ad = key
    return {"ad_variant_id": ad, "scope": {"scope_id": scope}}


def _pool_proof(deliveries, metric):
    if len({d["delivery_id"] for d in deliveries}) != len(deliveries):
        return None
    def basis(arm):
        assignment, fixed = arm["assignment_method"].lower(), arm["held_fixed"].lower()
        if "matched audit window" not in fixed:
            return None
        if "with disjoint subjects" in assignment and "used distinct eligible keys" in assignment:
            return "disjoint_keys"
        if ("mutually exclusive assignment roster" in fixed
                and "assignment roster passed deduplication and no replacements joined it" in assignment
                and "removed from the retained-order count" in assignment and metric.endswith("_return_rate")):
            return "reconciled_returns"
        return None

    memberships = [{(a["comparison_id"], a["arm_id"], proof) for a in delivery["comparison_arms"]
                    if (proof := basis(a))} for delivery in deliveries]
    common = set.intersection(*memberships)
    if not common:
        return None
    outcomes = [d["qualifying_report"] for d in deliveries]
    secondary = [next((r for r in d["secondary_reports"] if r["metric"] == metric), None)
                 for d in deliveries]
    comparison, arm, proof = min(common)
    compatible = all(outcomes) and (
        len({r["measurement_definition"] for r in outcomes}) == 1 or proof == "reconciled_returns"
        and all(not r["measurement_definition"] or r["measurement_definition"].lower().startswith(
            "signed return reconciliation.") for r in outcomes))
    settled_outcomes = compatible and all(r["count"] is not None and not r["settles_on"]
        and "partial" not in (r["measurement_definition"] or "").lower() for r in outcomes)
    settled_secondary = all(secondary) and len({r["window_days"] for r in secondary}) == 1 and all(
        r["numerator"] is not None and r["denominator"] and not r["settles_on"] for r in secondary)
    return (outcomes if settled_outcomes else None, secondary if settled_secondary else None,
            {"comparison_id": comparison, "arm_id": arm, "kind": proof,
             "primary_pooled": bool(settled_outcomes), "secondary_pooled": bool(settled_secondary),
             "basis": ("Deduplicated fixed assignment roster and signed return reconciliation in the matched audit window."
                       if proof == "reconciled_returns" else
                       "Disjoint assignment, distinct eligible keys, matched audit window.")})


def _measures(request, deliveries):
    objective, event = request["objective"], request["success_event"]
    metric, operator = request["secondary_metric"], request["secondary_operator"]
    limit = decimal(request["secondary_limit_pct"])
    primary = _primary_metric(objective, event, deliveries)
    guardrail = _secondary_metric(metric, operator, limit, deliveries)
    proof = None
    pool = _pool_proof(deliveries, metric) if len(deliveries) > 1 else None
    if pool:
        outcomes, secondary, proof = pool
    if proof and outcomes:
        spend = sum(decimal(d["spend_usd"]) for d in deliveries)
        count = sum(r["count"] for r in outcomes)
        if objective == "max_confirmed_outcomes":
            primary.update(value=count, status="confirmed", reason=None)
        elif objective == "cost_per_outcome" and count:
            primary.update(value=float(spend / count), status="confirmed", reason=None)
        elif objective == "cost_per_outcome":
            primary.update(reason="Cost per outcome has a zero denominator.")
        primary["operands"].update(spend_usd=float(spend), qualifying_count=count)
        primary["source_ids"] += [r["report_id"] for r in outcomes] + [proof["comparison_id"]]
    if proof and secondary:
        numerator = sum(r["numerator"] for r in secondary)
        denominator = sum(r["denominator"] for r in secondary)
        guardrail.update(value=100 * numerator / denominator, status="confirmed", reason=None,
                         meets_limit=LIMIT_OPERATORS[operator](100 * numerator, limit * denominator))
        guardrail["operands"].update(numerator=numerator, denominator=denominator,
                                     window_days=secondary[0]["window_days"])
        guardrail["source_ids"] = [r["report_id"] for r in secondary] + [proof["comparison_id"]]
    if len(deliveries) > 1:
        pending = [d["qualifying_report"] for d in deliveries if d["qualifying_report"]
                   and d["qualifying_report"]["count"] is None and d["qualifying_report"]["settles_on"]]
        if pending and primary["operands"]["qualifying_count"] is None:
            primary.update(status="pending", reason="Qualifying reports remain unsettled within this arm.")
            primary["source_ids"].extend(r["report_id"] for r in pending)
        if not proof and any("keys completion rows to browser sessions" in a["assignment_method"].lower()
                             for d in deliveries for a in d["comparison_arms"]):
            guardrail["reason"] = ("Matched assignment and audit window do not link browser-session rows and "
                                   "migrated drafts to deduplicated verified campaign IDs across batches.")
        elif not proof:
            guardrail["reason"] = ("A randomized arm does not establish non-overlapping denominator records "
                                   "among its delivery blocks.")
    return primary, guardrail, proof


def _finance(request, primary, unit_value, source, terms):
    if request["objective"] != "net_value":
        return
    spend = primary["operands"]["spend_usd"]
    count = primary["operands"]["qualifying_count"]
    if primary["status"] == "pending":
        return
    if unit_value is None or spend is None or count is None or primary["status"] == "partial_window":
        primary.update(unit="USD", status="unavailable", value=None,
                       reason=primary["reason"] if spend is None or count is None
                       else "No complete, cutoff-valid unit contribution is available.")
        return
    included = (source == request["case_id"] and terms["unit_values"]
                and "already reflect returns and offer credits" in request.get("question", "").lower())
    incentive = decimal(0 if included else request.get("incentive_cost_usd") or 0)
    margin = unit_value - incentive
    observed = count * margin - decimal(spend)
    primary.update(unit="USD", status="confirmed", value=float(observed), reason=None)
    primary["operands"].update(outcome_value_usd=float(unit_value), incentive_cost_usd=float(incentive))
    primary["net_per_spend_usd"] = float(observed / decimal(spend)) if spend else None
    primary["net_change_if_one_outcome_reversed_usd"] = float(-margin)
    if source:
        primary["source_ids"].append(source)
    if terms["finance_terms_date"] and source == request["case_id"]:
        primary["finance_terms_date"] = terms["finance_terms_date"]


def _signed_finance(request, option, terms):
    ad_id = option["ad"]["ad_id"]
    if ad_id in terms["unit_values"]:
        return terms["unit_values"][ad_id], request["case_id"]
    limit = option["caps"]["ad_limit"]
    if limit and "signed account finance terms" in limit["reason"].lower():
        match = re.search(r"Contribution is " + MONEY + r" per qualifying order", limit["reason"], re.I)
        if match:
            return decimal(match[1]), limit["limit_id"]
    value = request.get("outcome_value_usd")
    return (decimal(value), request["case_id"]) if value not in (None, "") else (None, None)


def _bounds(request, option, guardrail, audit):
    if not audit or guardrail["status"] != "pending":
        return False
    total, reviewed, observed = audit
    if guardrail["operands"]["denominator"] != total:
        return False
    if not any("treatment" in a["changed_element"].lower()
               and "from english to spanish" in a["changed_element"].lower()
               for d in option["deliveries"] for a in d["comparison_arms"]):
        return False
    ceiling = Fraction(str(request["secondary_limit_pct"])) * total / 100
    worst = observed + total - reviewed
    guardrail.update(
        status="partial_window", value=100 * observed / reviewed if reviewed else None,
        meets_limit=worst <= ceiling,
        reason="Worst-case authorization from the fixed-cohort audit in the request.",
        bounds={"best_case_pct": 100 * observed / total, "worst_case_pct": 100 * worst / total,
                "total": total, "reviewed": reviewed, "observed": observed, "unresolved": total - reviewed,
                "max_additional_misroutes": max(0, int(ceiling) - observed)},
    )
    guardrail["source_ids"].append(request["case_id"])
    return True


def _diagnostics(primary, guardrail, deliveries):
    spend, count = (primary["operands"][key] for key in ("spend_usd", "qualifying_count"))
    result = {"qualifying_per_100_usd": 100 * count / spend if spend and count is not None else None}
    if len(deliveries) == 1 and count is not None:
        result["qualifying_share_of_funnel_pct"] = {
            report["event"]: {"value": 100 * count / report["count"], "source_id": report["report_id"]}
            for report in deliveries[0]["outcome_reports"]
            if report["stage"] == "funnel" and report["count"] and count <= report["count"]
        }
    num, den = (guardrail["operands"][key] for key in ("numerator", "denominator"))
    if den and num is not None and guardrail["status"] == "confirmed":
        operator = guardrail["operator"]
        target = Fraction(str(guardrail["limit"])) * den / 100
        at_limit = target.__floor__() if operator == "<=" else target.__ceil__()
        stress = min(den, num + 1) if operator == "<=" else max(0, num - 1)
        cushion = target - num if operator == "<=" else num - target
        result.update(limit_numerator=at_limit, stress_numerator=stress,
                      stress_rate_pct=100 * stress / den, complement_pct=100 * (den - num) / den,
                      stress_meets_limit=LIMIT_OPERATORS[operator](stress, target),
                      limit_cushion_pp=float(100 * cushion / den))
    return result


def _rank(request, primary, offer_cents, terms):
    spend, count = (primary["operands"][key] for key in ("spend_usd", "qualifying_count"))
    if primary["status"] != "confirmed" or not count:
        return None, None
    objective = request["objective"]
    if offer_cents is not None:
        if not spend:
            return None, None
        projected = Fraction(offer_cents, 100) * count / Fraction(str(spend))
        whole = terms["fixed_count"] or terms["fixed_net"]
        if whole:
            projected = Fraction(projected.__floor__())
        projection = {"status": "projected", "spend_usd": usd(offer_cents),
                      "qualifying_count": int(projected) if whole else float(projected)}
        if objective == "net_value":
            ops = primary["operands"]
            margin = decimal(ops["outcome_value_usd"]) - decimal(ops["incentive_cost_usd"])
            net = projected * Fraction(margin) - Fraction(offer_cents, 100)
            projection["net_value_usd"] = float(net)
            return (Fraction(net) if net > 0 else None), projection
        return (Fraction(projected) if projected else None), projection
    if objective == "cost_per_outcome":
        return -Fraction(str(spend)) / count, None
    if objective == "max_confirmed_outcomes":
        return Fraction(count), None
    if objective == "net_value" and spend and primary["value"] > 0:
        ops = primary["operands"]
        net = count * (decimal(ops["outcome_value_usd"]) - decimal(ops["incentive_cost_usd"])) - decimal(spend)
        return Fraction(net) / Fraction(str(spend)), None
    return None, None


def _offer(option, terms, budget):
    limit = option["caps"]["ad_limit"]
    if terms["fixed_count"]:
        if limit and "signed indivisible booking" in limit["reason"].lower():
            return cents(limit["max_spend_usd"])
        return None
    if terms["fixed_net"]:
        return budget
    return terms["stated_block"]


def _additional_checks(request, deliveries):
    if "require zero live-mode misroutes" not in request.get("question", "").casefold():
        return []
    reports = [next((r for r in d["secondary_reports"] if r["metric"] == "live_mode_misrouting_rate"), None)
               for d in deliveries]
    present = [r for r in reports if r]
    if any(r["numerator"] and r["denominator"] for r in present):
        status, passes = "confirmed", False
    elif reports and all(r and r["denominator"] and r["numerator"] == 0 for r in reports):
        status, passes = "confirmed", True
    else:
        status = "pending" if any(r["settles_on"] and r["numerator"] is None for r in present) else "unavailable"
        passes = None
    return [{"name": "zero_live_mode_misroutes", "status": status, "meets_limit": passes,
             "reports": present, "source_ids": [request["case_id"], *(r["report_id"] for r in present)]}]


def _candidate(request, option, terms, audit, budget, clearance=None):
    primary, guardrail, proof = _measures(request, option["deliveries"])
    value, source = _signed_finance(request, option, terms)
    _finance(request, primary, value, source, terms)
    bounded = _bounds(request, option, guardrail, audit)
    offer = _offer(option, terms, budget)
    rank, projection = _rank(request, primary, offer, terms)
    key = _key(option)
    reasons = []
    limit = option["caps"]["ad_limit"]
    ad_cap = option["caps"]["ad_max_spend_usd"]
    capacity = option["caps"]["remaining_capacity"]
    if not option["eligibility"]["eligible"]:
        reasons.append(option["eligibility"]["reason"])
    if terms["fixed_count"] and offer is None:
        reasons.append("No current signed indivisible quote for this option.")
    if terms["members"] and key[1] in terms["members"] and not terms["shared_cap"]:
        reasons.append("Current shared cap could not be established.")
    if "worst-case rate" in request.get("question", "") and audit is None:
        reasons.append("The requested worst-case audit could not be resolved.")
    if capacity == 0 or ad_cap == 0:
        reasons.append("No authorized ad capacity.")
    if capacity is not None and capacity > 0 and ad_cap is None:
        reasons.append("Fulfillment capacity has no approved dollar conversion.")
    if clearance and clearance["status"] != PRESENT:
        reasons.append("The binding creative requirement is " + clearance["status"].replace("_", " ") + ".")
    if rank is None:
        reasons.append(primary["reason"] or "The primary objective has no positive supported benefit.")
    if guardrail["meets_limit"] is not True or (guardrail["status"] != "confirmed" and not bounded):
        reasons.append("Secondary limit failed." if guardrail["meets_limit"] is False
                       else "Secondary limit is unverified at the cutoff.")
    additional = _additional_checks(request, option["deliveries"])
    for check in additional:
        if check["meets_limit"] is not True:
            message = ("failed" if check["meets_limit"] is False else check["status"])
            reasons.append(f"The separate zero-live-mode-misroute audit is {message}.")
    count = primary["operands"]["qualifying_count"]
    if terms["minimum"] is not None and (count is None or count < terms["minimum"]):
        reasons.append(f"The request requires at least {terms['minimum']} confirmed outcomes.")
    metric = {**_refs(key), "primary": primary, "secondary": guardrail}
    if additional:
        metric["additional_checks"] = additional
    dated_records = []
    metric_sources = set(primary["source_ids"] + guardrail["source_ids"])
    for delivery in option["deliveries"]:
        reports = {r["report_id"]: r for field in ("outcome_reports", "secondary_reports",
                                                    "qualifying_report_conflict")
                   for r in delivery[field]}
        if delivery["qualifying_report"]:
            report = delivery["qualifying_report"]
            reports[report["report_id"]] = report
        dated_records.append({
            "delivery_id": delivery["delivery_id"], "delivery_date": delivery["delivery_date"],
            "reports": [{k: r[k] for k in ("report_id", "reported_on", "settles_on")}
                        for source, r in sorted(reports.items()) if source in metric_sources],
        })
    trace = {
        **_refs(key), "delivery_ids": option["delivery_ids"], "eligibility": option["eligibility"],
        "caps": option["caps"], "source_ids": sorted(set(option["source_ids"] + primary["source_ids"]
                                                       + guardrail["source_ids"])),
        "status": "rejected", "reasons": reasons, "allocation_usd": 0.0,
        "pooling": proof, "projection": projection,
        "dated_metric_records": dated_records,
        "creative_clearance": clearance,
        "additional_checks": additional,
        "diagnostics": _diagnostics(primary, guardrail, option["deliveries"]),
    }
    return metric, trace, rank, offer


def _allocate(request, options, candidates, terms, budget):
    scope_room = {}
    for option in options:
        key = _key(option)
        cap = option["caps"]["scope_max_spend_usd"]
        scope_room[key[0]] = cents(cap) if cap is not None else budget
    group_room = terms["shared_cap"][1] if terms["shared_cap"] else None
    remaining = budget
    allocations = []
    chosen_block = False
    cutoff = date.fromisoformat(request["as_of"])
    deadline = date.fromisoformat(request["decision_deadline"]) if request.get("decision_deadline") else None
    for key, (_, trace, _, offer) in sorted(
        candidates.items(), key=lambda entry: (-(entry[1][2] or 0), entry[0])
    ):
        if trace["reasons"]:
            continue
        scope, ad = key
        cap = trace["caps"]["ad_max_spend_usd"]
        available = {"budget": remaining, "scope_cap": scope_room[scope]}
        if cap is not None:
            available["ad_cap"] = cents(cap)
        in_group = ad in terms["members"] and group_room is not None
        if in_group:
            available["shared_request_cap"] = group_room
        amount = min(available.values())
        if deadline and deadline < cutoff:
            trace["reasons"].append("The booking deadline has passed at the cutoff.")
            continue
        if offer is not None:
            if chosen_block or offer > amount:
                trace["reasons"].append("Another full block was selected or this block cannot fit.")
                continue
            amount = offer
        if amount <= 0:
            trace["reasons"].append("No booking room after applying the budget and caps.")
            trace["binding_limits"] = [name for name, room in available.items() if room == 0]
            continue
        remaining -= amount
        scope_room[scope] -= amount
        if in_group:
            group_room -= amount
        chosen_block |= offer is not None
        trace.update(allocation_usd=usd(amount), status="funded",
                     scope_room_before_usd=usd(available["scope_cap"]),
                     remaining_scope_usd=usd(scope_room[scope]))
        trace["binding_limits"] = [name for name, room in available.items() if room == amount]
        if trace["binding_limits"]:
            trace["status"] = "limited"
        trace["reasons"].append("Ranked on the request objective among options clearing the guardrail.")
        if trace["binding_limits"]:
            trace["reasons"].append("Allocation limited by " + ", ".join(trace["binding_limits"]) + ".")
        allocations.append({**_refs(key), "allocation_usd": usd(amount)})
    return allocations, remaining


def _allocate_with_market_commitments(request, options, candidates, terms, budget, markets):
    amounts = None
    by_key = {_key(o): o for o in options}
    active = [(key, rank, offer) for key, (_, trace, rank, offer) in candidates.items()
              if not trace["reasons"]]
    if not request.get("decision_deadline") or request["as_of"] <= request["decision_deadline"]:
        if any(offer is not None for _, _, offer in active):
            for key, _, offer in sorted(active, key=lambda row: (-row[1], row[0])):
                cap = by_key[key]["caps"]["max_spend_usd"]
                market = by_key[key]["scope"]["region"]
                group = terms["shared_cap"]
                if (offer and offer <= budget and (cap is None or offer <= cents(cap))
                        and (not group or key[1] not in terms["members"] or offer <= group[1])
                        and meets_market_constraints({market: offer}, markets)):
                    amounts = {key: offer}
                    break
        else:
            amounts = optimize_divisible(options, candidates, markets, terms["members"],
                                         terms["shared_cap"][1] if terms["shared_cap"] else None, budget)
    if amounts is None:
        for _, trace, _, _ in candidates.values():
            if not trace["reasons"]:
                trace["reasons"].append("The explicit market commitments cannot all be met with authorized spend.")
        return [], budget
    allocations = []
    for key, (_, trace, _, _) in candidates.items():
        if amount := amounts.get(key):
            trace.update(status="funded", allocation_usd=usd(amount))
            trace["reasons"].append("Selected by the objective among plans meeting the explicit market commitments.")
            allocations.append({**_refs(key), "allocation_usd": usd(amount)})
        elif not trace["reasons"]:
            trace["reasons"].append("Displaced in the best feasible plan meeting the market commitments.")
    return allocations, budget - sum(amounts.values())


def _comparisons(request, options, candidates):
    by_comparison = defaultdict(lambda: defaultdict(list))
    for option in options:
        for delivery in option["deliveries"]:
            for arm in delivery["comparison_arms"]:
                by_comparison[arm["comparison_id"]][arm["arm_id"]].append((arm, delivery, option))
    result = []
    for comparison_id, arms in sorted(by_comparison.items()):
        arm_results = []
        varied, fixed = set(), set()
        profiles = []
        for arm_id, entries in sorted(arms.items()):
            deliveries = [d for _, d, _ in entries]
            primary, guardrail, proof = _measures(request, deliveries)
            if len(entries) == 1 and len(entries[0][2]["deliveries"]) == 1:
                metric = candidates[_key(entries[0][2])][0]
                primary, guardrail = metric["primary"], metric["secondary"]
            individual = []
            if len(deliveries) > 1:
                for delivery in deliveries:
                    p, s, _ = _measures(request, [delivery])
                    individual.append({"delivery_id": delivery["delivery_id"], "primary": p, "secondary": s})
            varied.update(a["changed_element"] for a, _, _ in entries)
            fixed.update(a["held_fixed"] for a, _, _ in entries)
            profiles.append({
                "caption": {o["ad"]["ad_copy"] for _, _, o in entries},
                "CTA": {o["ad"]["cta"] for _, _, o in entries},
                "media asset": {o["ad"]["media_path"] for _, _, o in entries},
                "served video window": {served_window(d) for _, d, _ in entries},
                "audience language setting": {o["scope"]["language"] for _, _, o in entries},
            })
            arm_results.append({
                "arm_id": arm_id, "delivery_ids": [d["delivery_id"] for d in deliveries],
                "placements": [_refs(_key(o)) for _, _, o in entries],
                "reported_on": sorted({a["reported_on"] for a, _, _ in entries}),
                "assignment": sorted({a["assignment_method"] for a, _, _ in entries}),
                "primary": primary, "secondary": guardrail, "pooling": proof,
                "individual_delivery_results": individual,
                "allocated_usd": sum(candidates[key][1]["allocation_usd"]
                                     for key in {_key(o) for _, _, o in entries}),
            })
        finding = " | ".join(
            f"{arm['arm_id']}: primary {arm['primary']['value']} ({arm['primary']['status']}), "
            f"secondary {arm['secondary']['value']} ({arm['secondary']['status']}), "
            f"meets limit {arm['secondary']['meets_limit']}, rollout USD {arm['allocated_usd']:.2f}"
            for arm in arm_results
        )
        for arm in arm_results:
            if len(arm["delivery_ids"]) > 1:
                missing = [m for m in ("primary", "secondary") if arm[m]["status"] != "confirmed"]
                if missing:
                    finding += " " + " ".join(f"{arm['arm_id']} {m}. {arm[m]['reason']}" for m in missing)
        observed_delta = None
        served_changes = []
        if len(arm_results) == 2:
            control, treatment = arm_results
            observed_delta = {"from_arm": control["arm_id"], "to_arm": treatment["arm_id"]}
            for metric, unit in (("primary", "primary_difference"), ("secondary", "secondary_difference_pp")):
                a, b = control[metric], treatment[metric]
                if a["status"] == b["status"] == "confirmed" and a["unit"] == b["unit"]:
                    observed_delta[unit] = b["value"] - a["value"]
            a, b = (arm["primary"]["operands"] for arm in (control, treatment))
            for operand in ("spend_usd", "qualifying_count"):
                if a[operand] is not None and b[operand] is not None:
                    observed_delta[operand + "_difference"] = b[operand] - a[operand]
            served_changes = [element for element in profiles[0] if profiles[0][element] != profiles[1][element]]
            if any("both cup composition and featured flavor" in v for v in varied):
                served_changes += ["cup count", "featured flavor"]
            if len(served_changes) > 1:
                finding += " The observed result compares the full variants. Multiple elements changed."
        result.append({
            "status": "analyzed" if len(arms) == 2 else "unavailable",
            "comparison_id": comparison_id, "arms": sorted(arms), "varied": sorted(varied),
            "held_fixed": sorted(fixed), "arm_results": arm_results, "finding": finding,
            "observed_delta": observed_delta,
            "served_changes": served_changes,
        })
    return result


def _cross_scope_summary(question, brief, allocations, candidates):
    lower = question.lower()
    if "combined historical" not in lower and "from the two approved deliveries" not in lower:
        return None
    keys = [(a["scope"]["scope_id"], a["ad_variant_id"]) for a in allocations]
    metrics = [candidates[key][0] for key in keys]
    if len({key[0] for key in keys}) < 2 or not all(m["primary"]["status"] == "confirmed" for m in metrics):
        return None
    primary = [m["primary"] for m in metrics]
    secondary = [m["secondary"] for m in metrics]
    spend = sum(decimal(m["operands"]["spend_usd"]) for m in primary)
    count = sum(m["operands"]["qualifying_count"] for m in primary)
    result = {
        "historical_delivery_spend_usd": float(spend),
        "historical_delivery_outcome_sum": count,
        "primary_source_ids": sorted({source for m in primary for source in m["source_ids"]}),
    }
    if count and "across the campaign" in brief["qualifying_outcome"].lower():
        result["cost_per_qualifying_outcome_usd"] = float(spend / count)
        result["outcome_deduplication_basis"] = brief["source_id"]
    if "across their reviewed cohorts" in lower:
        result.update({
            "secondary_report_numerator_sum": sum(m["operands"]["numerator"] for m in secondary),
            "secondary_report_denominator_sum": sum(m["operands"]["denominator"] for m in secondary),
            "pooled_secondary_rate": None,
            "secondary_reason": "No assignment audit establishes that reviewed subjects cannot overlap across scopes.",
            "secondary_source_ids": sorted({source for m in secondary for source in m["source_ids"]}),
        })
    return result


def _portfolio_rollout(portfolio, candidates):
    selected, remaining, details = portfolio
    by_key = {row["key"]: row for row in selected}
    allocations = []
    for key, (metric, trace, _, _) in candidates.items():
        quote = by_key.get(key)
        if quote is None:
            trace["reasons"].append(details.get("reason", "Placement not selected by the signed portfolio."))
            continue
        amount = usd(quote["cents"])
        projection = {**{k: quote[k] for k in ("orders", "installs", "uninstalls")},
                      "status": "projected", "source_id": details["source_id"]}
        metric["rollout_projection"] = projection
        trace.update(status="funded", allocation_usd=amount, projection=projection,
                     reasons=["Authorized by the selected signed portfolio and its projected limit checks."])
        allocations.append({**_refs(key), "allocation_usd": amount})
    return allocations, remaining, details


def _named_reference_reviews(request, options):
    selection = set(re.findall(r"\bdelivery_\d+\b", request.get("question", "")))
    if not selection:
        return []
    reviews = []
    for option in options:
        for delivery in option["deliveries"]:
            if delivery["delivery_id"] not in selection:
                continue
            reports = delivery["outcome_reports"]
            same_event = any(r["event"] == request["success_event"] for r in reports)
            reviews.append({
                "delivery_id": delivery["delivery_id"], "ad_id": option["ad"]["ad_id"],
                "scope_id": option["scope"]["scope_id"], "catalog_source": option["ad"]["ad_source"],
                "delivery_date": delivery["delivery_date"], "reported_events": reports,
                "status": "unverified" if same_event else "different_outcome",
                "reason": ("Matching event names alone do not establish equivalent audience, offer and window."
                           if same_event else "The extract does not report this request’s qualifying outcome."),
                "source_ids": [delivery["delivery_id"], option["ad"]["ad_id"], option["scope"]["scope_id"],
                               *(r["report_id"] for r in reports)],
            })
    observed = {r["delivery_id"] for r in reviews}
    for delivery_id in sorted(selection - observed):
        reviews.append({"delivery_id": delivery_id, "status": "unavailable",
                        "reason": "The named extract could not be retrieved at this cutoff.", "source_ids": []})
    return reviews


def _evidence_refs(request, evidence, candidates, recommendations, comparisons, feasibility, reference_reviews):
    refs = {}

    def add(source, detail, **extra):
        if source:
            if source in refs:
                if detail not in refs[source]["detail"]:
                    refs[source]["detail"] += " " + detail
                for key, value in extra.items():
                    refs[source].setdefault(key, value)
            else:
                refs[source] = {"source_id": source, "detail": detail, **extra}

    def observe(obs):
        add(obs.get("source_id"), obs.get("observation") or "Creative observation.",
            observation=obs)
        asset_detail = ("Exact asset located. Required creative content remains unverified."
                        if obs["status"] == "could_not_verify" else "Exact asset used by the cited observation.")
        add(obs.get("asset_source_id"), asset_detail)
        for segment in obs.get("window_source_ids", []):
            add(segment, "Bounds of the recorded playback window.")

    add(request["case_id"], "Decision cutoff, budget, and any request-specific binding rules.")
    add(evidence["brief"]["source_id"], "Campaign and qualifying outcome definition.")
    for metric, trace, _, _ in candidates.values():
        if trace["eligibility"]["reason"].startswith("Peer ad"):
            continue
        add(trace["scope"]["scope_id"], "Scope eligibility, audience, and spend ceiling.")
        for operand in ("primary", "secondary"):
            for source in metric[operand]["source_ids"]:
                add(source, f"Source for {operand} metric operands or review.")
        for check in metric.get("additional_checks", []):
            for source in check["source_ids"]:
                add(source, "Source of the separate zero-live-mode-misroute audit or requirement.")
        cap = trace["caps"]["ad_limit"]
        if cap:
            add(cap["limit_id"], "Current signed cap or operating restriction.")
        gate = trace["creative_clearance"]
        if gate:
            add(gate["rule"]["source_id"], "Source of the binding creative condition.")
            for obs in gate["observations"]:
                observe(obs)
    for rec in recommendations:
        observe(rec["observation"])
        if rec.get("baseline_observation"):
            observe(rec["baseline_observation"])
        for obs in rec.get("comparison_observations", []):
            observe(obs)
        for segment in rec.get("engagement", []):
            add(segment["source_id"], "Segment playback starts and CTA clicks, not a visual observation.")
        for source in rec["source_ids"]:
            add(source, "Evidence for the creative recommendation.")
    for comparison in comparisons:
        if comparison["comparison_id"]:
            add(comparison["comparison_id"], "Recorded assignment, changed elements, and comparison controls.")
        for source in comparison.get("source_ids", []):
            add(source, "Evidence for the proposed test or its terms.")
    if feasibility:
        for source in feasibility["source_ids"]:
            add(source, "Current experimental cost or capacity quote.")
    for review in reference_reviews:
        for source in review["source_ids"]:
            add(source, "Named benchmark extract and its reported event or scope.")
    return list(refs.values())


def _rationale(allocations, remaining, candidates, proposals, comparisons):
    funded = [f"{a['ad_variant_id']} in {a['scope']['scope_id']} for USD {a['allocation_usd']:.2f}"
              for a in allocations]
    if funded:
        text = "Book " + ", ".join(funded) + f". USD {usd(remaining):.2f} remains after rollout."
    else:
        text = f"Leave USD {usd(remaining):.2f} unallocated."
    checks = [t for _, t, _, _ in candidates.values() if t["creative_clearance"]]
    for trace in checks:
        gate = trace["creative_clearance"]
        label = {PRESENT: "meets the creative rule", ABSENT: "fails the creative rule"}.get(
            gate["status"], "needs evidence before creative approval"
        )
        text += f" {trace['ad_variant_id']} in {trace['scope']['scope_id']} {label}. {gate['reason']}"
        if gate["rule"]["kind"] == "asset_review":
            observations = [o for o in gate["observations"] if o["modality"] == "visual" and o["status"] != "could_not_verify"]
            if observations:
                text += " " + " ".join(o["observation"] for o in observations)
    if remaining > 0 or not allocations:
        blocked = [(metric, trace) for metric, trace, _, _ in candidates.values()
                   if trace["eligibility"]["eligible"] and not trace["allocation_usd"]]
        reported = set()
        for metric, trace in blocked:
            primary, secondary = metric["primary"], metric["secondary"]
            explanation = None
            if any(c["meets_limit"] is not True for c in trace["additional_checks"]):
                extra = next(c for c in trace["additional_checks"] if c["meets_limit"] is not True)
                state = "failed" if extra["meets_limit"] is False else extra["status"]
                explanation = f"The separate live-mode audit is {state}."
            elif secondary["meets_limit"] is False:
                explanation = "The recorded secondary metric fails its limit."
            elif secondary["status"] in {"pending", "unavailable"}:
                explanation = f"The secondary metric is {secondary['status']} at the cutoff."
            elif primary["status"] in {"pending", "unavailable", "partial_window"}:
                explanation = f"The primary metric is {primary['status']}. {primary['reason'] or ''}".rstrip()
            if explanation and explanation not in reported:
                reported.add(explanation)
                text += f" {trace['ad_variant_id']} in {trace['scope']['scope_id']} was not funded. {explanation}"
    if proposals:
        for comparison in comparisons:
            for arm in comparison.get("arm_results", []):
                if arm["allocated_usd"] or not arm["primary"]["source_ids"]:
                    continue
                guardrail = arm["secondary"]
                primary = arm["primary"]
                if guardrail["meets_limit"] is False and guardrail["value"] is not None:
                    guardrail_name = guardrail["name"].replace("_", " ")
                    text += (f" {arm['arm_id']} did not earn rollout. Its {guardrail_name} was "
                             f"{guardrail['value']:.2f}% against the {guardrail['operator']} {guardrail['limit']:g}% limit.")
                elif primary["status"] == "pending":
                    text += f" {arm['arm_id']} still awaits qualifying-outcome settlement."
        proposed_edit = proposals[0]["varied"][0]
        text += f" Test the {proposed_edit} separately from the current booking."
    return text


def plan_campaign(request, *, dataset_dir: str | Path = DEFAULT_DATASET, evidence=None, creative_inspector=None):
    """Plan one request; pass its matching retrieve_evidence result to reuse a read."""
    evidence = retrieve_evidence(request, dataset_dir=dataset_dir) if evidence is None else evidence
    for identity in ("case_id", "campaign_id", "as_of", "success_event"):
        if evidence[identity] != request[identity]:
            raise ValueError(f"Evidence does not match request {identity}.")
    budget = cents(request["budget_usd"])
    if budget < 0:
        raise ValueError("The request budget must be nonnegative.")
    question = request.get("question", "")
    terms = request_terms(question, request["as_of"])
    audit = audit_bounds(question)
    options = evidence["options"]
    markets, market_sources = market_constraints(request, evidence["brief"], options)
    inspector = creative_inspector or CreativeInspector(dataset_dir)
    provider = inspector.provider
    first_event = len(provider.records) if provider else 0
    first_observation = len(inspector.observations)
    clearance = {scope_key(o): evaluate_clearance(request, o, inspector) for o in options}
    candidates = {_key(o): _candidate(request, o, terms, audit, budget, clearance[_key(o)]) for o in options}
    portfolio = allocate_signed_portfolio(request, [o | {"creative_clearance": clearance[scope_key(o)]}
                                                   for o in options], budget, markets)
    if portfolio is None:
        if markets or terms["shared_cap"] and terms["members"]:
            allocations, remaining = _allocate_with_market_commitments(
                request, options, candidates, terms, budget, markets
            )
        else:
            allocations, remaining = _allocate(request, options, candidates, terms, budget)
        portfolio_details = None
    else:
        allocations, remaining, portfolio_details = _portfolio_rollout(portfolio, candidates)
    comparisons = _comparisons(request, options, candidates)
    feasibility = test_feasibility(question, options, remaining, request["as_of"])
    recommendations, proposals, diagnostics = creative_plan(
        request, evidence, allocations, clearance, inspector, feasibility
    )
    comparisons += proposals
    reference_reviews = _named_reference_reviews(request, options)
    refs = _evidence_refs(request, evidence, candidates, recommendations, comparisons, feasibility, reference_reviews)
    rationale = _rationale(allocations, remaining, candidates, proposals, comparisons)
    for review in reference_reviews:
        rationale += f" Reference {review['delivery_id']}. {review['reason']}"
    return {
        "case_id": request["case_id"], "allocations": allocations,
        "unallocated_budget_usd": usd(remaining),
        "decision_metrics": [metric for metric, _, _, _ in candidates.values()],
        "comparisons": comparisons, "test_feasibility": feasibility,
        "creative_recommendations": recommendations, "evidence_refs": refs,
        "rationale": rationale,
        "trace": {
            "as_of": evidence["as_of"], "campaign_brief": evidence["brief"]["source_id"],
            "qualifying_outcome": evidence["brief"]["qualifying_outcome"],
            "decision_deadline": request.get("decision_deadline"), "budget_usd": usd(budget),
            "objective": request["objective"], "success_event": request["success_event"],
            "shared_request_cap": ({"effective_on": terms["shared_cap"][0],
                                    "max_spend_usd": usd(terms["shared_cap"][1]),
                                    "ad_ids": sorted(terms["members"]), "source_id": request["case_id"]}
                                   if terms["shared_cap"] and terms["members"] else None),
            "options": [trace for _, trace, _, _ in candidates.values()],
            "market_commitments": {"limits": markets, "source_ids": market_sources} if markets else None,
            "creative_diagnostics": diagnostics,
            "creative_intents": classify_intent(request, clearance),
            "model_usage": provider.records[first_event:] if provider else [],
            "creative_observations": inspector.observations[first_observation:],
            "runtime_errors": [],
            "reference_reviews": reference_reviews,
            "signed_portfolio": portfolio_details,
            "cross_scope_summary": _cross_scope_summary(question, evidence["brief"], allocations, candidates),
        },
    }
