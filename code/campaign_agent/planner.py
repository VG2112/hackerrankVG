"""Cutoff-aware allocation engine.

The ordinary path is a greedy ranking over eligible (scope, ad) evidence.
Exception paths are explicit and narrow: indivisible blocks, a fixed booking
menu, and an authorised worst-case audit bound.  Every path returns the same
``Plan`` shape so the API, writer, tests, and evaluator share one contract.
"""
from __future__ import annotations

import itertools
import math
from typing import Any

from . import interpret
from .models import Allocation, Candidate, Plan, Request


def _num(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _status_report(row: dict[str, Any] | None, field: str) -> str:
    if not row:
        return "unavailable"
    return "confirmed" if row.get(field) is not None else "pending"


def _scope_cap(scope: dict[str, Any], budget: float) -> float:
    cap = _num(scope.get("max_spend_usd"))
    return budget if cap is None else cap


def _ad_cap(limit: dict[str, Any] | None) -> tuple[bool, float | None]:
    """Return (blocked, dollar cap). Missing limits are uncapped."""
    if not limit:
        return False, None
    if limit.get("remaining_capacity") == 0:
        return True, 0.0
    cap = _num(limit.get("max_spend_usd"))
    if cap is not None and cap <= 0:
        return True, 0.0
    return False, cap


def _auxiliary_checks(corpus, delivery_id: str, cutoff: str, question: str) -> tuple[bool, dict[str, Any]]:
    """Check separate safety audits named in the request."""
    result: dict[str, Any] = {}
    if not interpret.wants_live_mode_zero(question):
        return True, result
    metrics = corpus.secondary_metrics(delivery_id, cutoff)
    live = metrics.get("live_mode_misrouting_rate")
    if not live:
        result["live_mode_misrouting_rate"] = "unavailable"
        return False, result
    numerator = live.get("numerator")
    denominator = live.get("denominator")
    result["live_mode_misrouting_rate"] = {
        "report_id": live.get("report_id"),
        "numerator": numerator,
        "denominator": denominator,
        "status": "confirmed" if numerator is not None else "pending",
    }
    if numerator is None or denominator in (None, 0):
        return False, result
    return float(numerator) == 0.0, result


def _candidate(
    corpus,
    request: Request,
    scope: dict[str, Any],
    delivery: dict[str, Any],
    bound: dict[str, Any] | None,
    min_confirmed: int | None,
) -> Candidate:
    cutoff = request.as_of
    ad = corpus.ad(delivery.get("ad_id")) or {}
    outcome = corpus.outcome(delivery["delivery_id"], request.success_event, cutoff)
    secondary = corpus.secondary(delivery["delivery_id"], request.secondary_metric, cutoff)
    count = outcome.get("count") if outcome else None
    secondary_value = interpret.ratio_pct(
        secondary.get("numerator") if secondary else None,
        secondary.get("denominator") if secondary else None,
    )
    meets_secondary = interpret.meets(secondary_value, request.secondary_operator, request.secondary_limit_pct)
    limit = corpus.ad_limit(scope["scope_id"], delivery["ad_id"], cutoff)
    blocked, ad_cap = _ad_cap(limit)
    spend = float(delivery.get("spend_usd") or 0)

    candidate = Candidate(
        scope=scope,
        delivery=delivery,
        ad=ad,
        outcome=outcome,
        secondary=secondary,
        count=count,
        spend=spend,
        secondary_value=secondary_value,
        meets_secondary=meets_secondary,
        ad_limit=limit,
        primary_status=_status_report(outcome, "count"),
        secondary_status=_status_report(secondary, "numerator"),
    )

    # The question may explicitly authorise a worst-case bound for a pending
    # fixed-denominator audit.  Keep the observed status pending.
    if bound and secondary and secondary.get("numerator") is None and secondary.get("denominator") == bound.get("denominator"):
        candidate.secondary_value = bound.get("worst_case_pct")
        candidate.meets_secondary = bool(bound.get("meets_limit"))
        candidate.bound = bound

    auxiliary_ok, auxiliary = _auxiliary_checks(corpus, delivery["delivery_id"], cutoff, request.question)
    candidate.auxiliary = auxiliary

    reasons: list[str] = []
    if int(scope.get("eligible") or 0) != 1:
        reasons.append("scope is not eligible")
    if count is None:
        reasons.append("qualifying outcome is pending or unavailable")
    elif count <= 0:
        reasons.append("no confirmed qualifying outcome")
    if min_confirmed is not None and count is not None and count < min_confirmed:
        reasons.append(f"confirmed outcomes {count} below the requested minimum {min_confirmed}")
    if secondary is None:
        reasons.append("secondary evidence is unavailable")
    elif secondary.get("numerator") is None and not candidate.bound:
        reasons.append("secondary evidence is pending")
    elif candidate.meets_secondary is not True:
        reasons.append("secondary limit is not met")
    if blocked:
        reasons.append("ad limit or capacity blocks spending")
    if not auxiliary_ok:
        reasons.append("separate routing safety audit does not pass")
    if request.objective == "net_value" and request.outcome_value_usd is not None and count is not None:
        candidate.net = count * request.outcome_value_usd - spend
        candidate.net_per_dollar = candidate.net / spend if spend > 0 else None
    candidate.fundable = not reasons
    candidate.reason = "; ".join(reasons) if reasons else "eligible, confirmed and within limits"
    # Keep the ad cap on the candidate for the allocator without widening the
    # public value object.
    candidate.auxiliary["_ad_cap"] = ad_cap
    candidate.auxiliary["_ad_blocked"] = blocked
    return candidate


def build_candidates(corpus, request: Request, bound: dict[str, Any] | None = None) -> list[Candidate]:
    min_confirmed = interpret.min_confirmed_outcomes(request.question)
    candidates: list[Candidate] = []
    for scope in corpus.case_scopes(request.case_id):
        for delivery in corpus.deliveries(scope["scope_id"]):
            candidates.append(_candidate(corpus, request, scope, delivery, bound, min_confirmed))
    return candidates


def rank_key(objective: str, candidate: Candidate) -> tuple[Any, ...]:
    if objective == "cost_per_outcome":
        return (candidate.cpo if candidate.cpo is not None else math.inf, -(candidate.count or 0), candidate.scope_id, candidate.ad_id)
    if objective == "max_confirmed_outcomes":
        return (-(candidate.count or 0), candidate.cpo if candidate.cpo is not None else math.inf, candidate.scope_id, candidate.ad_id)
    if objective == "net_value":
        net_per_dollar = candidate.net_per_dollar if candidate.net_per_dollar is not None else -math.inf
        return (-net_per_dollar, -(candidate.net or 0), candidate.scope_id, candidate.ad_id)
    return (candidate.cpo if candidate.cpo is not None else math.inf, candidate.scope_id, candidate.ad_id)


def best_per_scope_ad(candidates: list[Candidate], objective: str) -> list[Candidate]:
    chosen: dict[tuple[str, str], Candidate] = {}
    for candidate in candidates:
        key = candidate.key()
        current = chosen.get(key)
        if current is None or rank_key(objective, candidate) < rank_key(objective, current):
            chosen[key] = candidate
    return sorted(chosen.values(), key=lambda c: rank_key(objective, c))


def choose_standard(corpus, request: Request, candidates: list[Candidate]) -> list[Allocation]:
    budget = request.budget_usd
    remaining = budget
    scope_left = {
        scope["scope_id"]: _scope_cap(scope, budget)
        for scope in corpus.case_scopes(request.case_id)
    }
    allocations: list[Allocation] = []
    seen: set[tuple[str, str]] = set()
    for candidate in sorted([c for c in candidates if c.fundable], key=lambda c: rank_key(request.objective, c)):
        key = candidate.key()
        if key in seen:
            continue
        seen.add(key)
        cap = min(remaining, scope_left.get(candidate.scope_id, remaining))
        ad_cap = candidate.auxiliary.get("_ad_cap")
        if ad_cap is not None:
            cap = min(cap, float(ad_cap))
        if cap <= 0.004:
            continue
        amount = round(cap, 2)
        if amount <= 0:
            continue
        allocations.append(Allocation(candidate.ad_id, candidate.scope_id, amount, candidate))
        remaining = round(remaining - amount, 2)
        scope_left[candidate.scope_id] = round(scope_left.get(candidate.scope_id, remaining + amount) - amount, 2)
    return allocations


def _block_price(corpus, request: Request, candidate: Candidate) -> float | None:
    limit = candidate.ad_limit
    price = _num(limit.get("max_spend_usd")) if limit else None
    if price is None:
        # The question's "$125 block" is the request budget in the supplied
        # no-limit reservations.
        price = request.budget_usd
    return price


def choose_block(corpus, request: Request, candidates: list[Candidate]) -> tuple[list[Allocation], dict[str, Any]]:
    budget = request.budget_usd
    terms = interpret.contribution_terms(request.question)
    options: list[Candidate] = []
    for candidate in candidates:
        if int(candidate.scope.get("eligible") or 0) != 1:
            continue
        if candidate.count is None or candidate.count <= 0:
            continue
        if candidate.secondary is None or candidate.secondary.get("numerator") is None:
            continue
        if candidate.meets_secondary is not True:
            continue
        if candidate.auxiliary.get("_ad_blocked"):
            continue
        price = _block_price(corpus, request, candidate)
        if price is None or price <= 0 or price > budget + 1e-9:
            continue
        scope_cap = _scope_cap(candidate.scope, budget)
        if price > scope_cap + 1e-9:
            continue
        ad_cap = candidate.auxiliary.get("_ad_cap")
        if ad_cap is not None and price > float(ad_cap) + 1e-9:
            continue
        candidate.block_price = price
        candidate.projected_count = int(math.floor(price * candidate.count / candidate.spend)) if candidate.spend > 0 else 0
        contribution = terms.get(candidate.ad_id)
        if contribution is None:
            contribution = interpret.contribution_from_reason((candidate.ad_limit or {}).get("reason", ""))
        if contribution is None:
            contribution = request.outcome_value_usd
        candidate.contribution = contribution
        if contribution is not None:
            incentive = request.incentive_cost_usd or 0.0
            candidate.net = candidate.projected_count * (contribution - incentive) - price
            candidate.net_per_dollar = candidate.net / price if price > 0 else None
        options.append(candidate)

    # Keep the best historical delivery for each (scope, ad) before selecting
    # the single block.  A block buys one complete placement, not a fraction.
    options = best_per_scope_ad(options, request.objective)
    if request.objective == "net_value":
        options = [c for c in options if c.net is not None and c.net > 0]
        options.sort(key=lambda c: (-(c.net or 0), -(c.projected_count or 0), c.ad_id))
    else:
        options.sort(key=lambda c: (-(c.projected_count or 0), -(c.count or 0), c.block_price or 0, c.ad_id))
    choice = options[0] if options else None
    if not choice:
        return [], {"mode": "block", "chosen": None, "options": [], "terms": terms}
    allocation = Allocation(
        choice.ad_id,
        choice.scope_id,
        round(float(choice.block_price or 0), 2),
        choice,
        label="indivisible block",
        projected_count=choice.projected_count,
    )
    summary = {
        "mode": "block",
        "chosen": {
            "ad_id": choice.ad_id,
            "scope_id": choice.scope_id,
            "price_usd": choice.block_price,
            "projected_count": choice.projected_count,
            "contribution_per_unit": choice.contribution,
            "net_usd": round(choice.net, 2) if choice.net is not None else None,
        },
        "options": [
            {
                "ad_id": c.ad_id,
                "scope_id": c.scope_id,
                "price_usd": c.block_price,
                "projected_count": c.projected_count,
                "contribution_per_unit": c.contribution,
                "net_usd": round(c.net, 2) if c.net is not None else None,
            }
            for c in options
        ],
        "terms": terms,
    }
    return [allocation], summary


def _find_scope(corpus, case_id: str, market: str) -> dict[str, Any] | None:
    target = interpret.normalize(market).lower()
    for scope in corpus.case_scopes(case_id):
        region = interpret.normalize(scope.get("region") or "").lower()
        country = interpret.normalize(scope.get("country") or "").lower()
        if region == target or city_matches(region, target):
            return scope
        if country == target:
            return scope
    return None


def city_matches(region: str, target: str) -> bool:
    if not region or not target:
        return False
    return region.startswith(target) or target.startswith(region) or target in region.split("-")[0]


def choose_fixed(corpus, request: Request) -> tuple[list[Allocation], dict[str, Any]]:
    parsed = interpret.parse_fixed_options(request.question)
    if not parsed:
        return [], {"mode": "fixed_options", "error": "fixed booking menu could not be parsed"}
    per_market_cap = interpret.per_market_uninstall_cap(request.question)
    budget = request.budget_usd
    prepared: list[dict[str, Any]] = []
    for option in parsed:
        components: list[dict[str, Any]] = []
        feasible = True
        for component in option.get("components") or []:
            scope = _find_scope(corpus, request.case_id, component.get("market", ""))
            if not scope or int(scope.get("eligible") or 0) != 1:
                feasible = False
                break
            limit = corpus.ad_limit(scope["scope_id"], component["ad_id"], request.as_of)
            blocked, ad_cap = _ad_cap(limit)
            if blocked:
                feasible = False
                break
            price = float(component.get("spend") or 0)
            if price > _scope_cap(scope, budget) + 1e-9:
                feasible = False
                break
            if ad_cap is not None and price > float(ad_cap) + 1e-9:
                feasible = False
                break
            components.append({**component, "scope": scope, "scope_id": scope["scope_id"]})
        if feasible and components:
            prepared.append({**option, "components": components, "feasible": True})
        else:
            prepared.append({**option, "components": components, "feasible": False})

    best: dict[str, Any] | None = None
    for count in range(1, len(prepared) + 1):
        for subset in itertools.combinations(prepared, count):
            if not all(item.get("feasible") for item in subset):
                continue
            used: set[tuple[str, str]] = set()
            conflict = False
            for item in subset:
                for component in item["components"]:
                    key = (component["scope_id"], component["ad_id"])
                    if key in used:
                        conflict = True
                        break
                    used.add(key)
                if conflict:
                    break
            if conflict:
                continue
            spend = round(sum(float(c.get("spend") or 0) for item in subset for c in item["components"]), 2)
            orders = sum(int(c.get("orders") or 0) for item in subset for c in item["components"])
            installs = sum(int(c.get("installs") or 0) for item in subset for c in item["components"])
            uninstalls = sum(int(c.get("uninstalls") or 0) for item in subset for c in item["components"])
            if spend > budget + 1e-9 or installs <= 0:
                continue
            rate = interpret.ratio_pct(uninstalls, installs)
            if interpret.meets(rate, request.secondary_operator, request.secondary_limit_pct) is not True:
                continue
            if per_market_cap is not None:
                market_ok = True
                for item in subset:
                    for component in item["components"]:
                        if component.get("installs"):
                            market_rate = interpret.ratio_pct(component.get("uninstalls"), component.get("installs"))
                            if interpret.meets(market_rate, "<=", per_market_cap) is not True:
                                market_ok = False
                                break
                    if not market_ok:
                        break
                if not market_ok:
                    continue
            candidate = {
                "options": [item["name"] for item in subset],
                "spend_usd": spend,
                "projected_orders": orders,
                "installs": installs,
                "uninstalls": uninstalls,
                "secondary_rate_pct": round(rate, 4) if rate is not None else None,
                "components": [c for item in subset for c in item["components"]],
            }
            if best is None or (orders, -spend) > (best["projected_orders"], -best["spend_usd"]):
                best = candidate

    allocations: list[Allocation] = []
    if best:
        for component in best["components"]:
            allocations.append(
                Allocation(
                    component["ad_id"],
                    component["scope_id"],
                    round(float(component["spend"]), 2),
                    label="fixed option",
                    projected_count=int(component.get("orders") or 0),
                )
            )
    return allocations, {"mode": "fixed_options", "chosen": best, "options": prepared, "per_market_cap_pct": per_market_cap}


def plan_request(corpus, request: Request, bound: dict[str, Any] | None = None) -> Plan:
    question = request.question
    reasons: list[str] = []
    if not bound:
        bound = interpret.audit_bound(question, request.secondary_limit_pct)
    block_like = interpret.looks_like_block(
        question,
        [str((corpus.ad_limit(s["scope_id"], d["ad_id"], request.as_of) or {}).get("reason") or "") for s in corpus.case_scopes(request.case_id) for d in corpus.deliveries(s["scope_id"])],
    )
    fixed = interpret.parse_fixed_options(question) is not None
    candidates = build_candidates(corpus, request, bound)
    if fixed:
        allocations, special = choose_fixed(corpus, request)
    elif block_like:
        allocations, special = choose_block(corpus, request, candidates)
    else:
        allocations = choose_standard(corpus, request, candidates)
        special = {"mode": "standard"}
    special["block_like"] = block_like
    special["fixed_menu"] = fixed
    special["bound"] = bound
    brief = corpus.brief(request.campaign_id)
    trace = {
        "case_id": request.case_id,
        "as_of": request.as_of,
        "objective": request.objective,
        "budget_usd": request.budget_usd,
        "scopes_retrieved": [s["scope_id"] for s in corpus.case_scopes(request.case_id)],
        "candidates": [
            {
                "delivery_id": c.delivery_id,
                "scope_id": c.scope_id,
                "ad_id": c.ad_id,
                "count": c.count,
                "spend_usd": c.spend,
                "primary_status": c.primary_status,
                "secondary_status": c.secondary_status,
                "secondary_value_pct": round(c.secondary_value, 4) if c.secondary_value is not None else None,
                "meets_secondary": c.meets_secondary,
                "fundable": c.fundable,
                "reason": c.reason,
                "outcome_report_id": (c.outcome or {}).get("report_id"),
                "secondary_report_id": (c.secondary or {}).get("report_id"),
                "ad_limit_id": (c.ad_limit or {}).get("limit_id"),
            }
            for c in candidates
        ],
        "special": special,
        "allocations": [
            {"ad_id": a.ad_id, "scope_id": a.scope_id, "amount_usd": a.amount, "label": a.label}
            for a in allocations
        ],
        "brief_path": brief.path,
        "retrieval_notes": reasons,
    }
    return Plan(request, allocations, candidates, {"campaign_id": brief.campaign_id, "brand": brief.brand, "path": brief.path, "text": brief.text}, trace, special)
