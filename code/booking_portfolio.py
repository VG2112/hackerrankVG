"""Allocate explicit, indivisible booking portfolios with projected guardrails."""

from collections import defaultdict
from datetime import date
from fractions import Fraction
from itertools import combinations
import re

from market_constraints import meets_market_constraints
from request_terms import MONEY, cents, usd


def _packages(question, options):
    by_region = defaultdict(list)
    for option in options:
        if option["eligibility"]["eligible"]:
            scope, ad = option["scope"], option["ad"]["ad_id"]
            by_region[scope["region"], ad].append((scope["scope_id"], ad))

    def line(region, ad, cost, orders, installs, uninstalls):
        keys = by_region[region, ad]
        if len(keys) != 1 or not 0 <= uninstalls <= installs or installs <= 0:
            raise ValueError(f"The signed quote does not identify a unique eligible {region} {ad} placement.")
        return {"key": keys[0], "cents": cents(cost), "orders": orders,
                "installs": installs, "uninstalls": uninstalls}

    standalones = re.findall(
        r"spend " + MONEY + r" on (ad_\d+) in ([\w -]+?) for (\d+) qualifying orders "
        r"from (\d+) installs with (\d+) expected uninstalls?", question, re.I
    )
    bundle = re.search(r"Two-market bundle: (.+?)\. The bundle projects (.+?)\. Buy each", question, re.I)
    if len(standalones) != 2 or not bundle or "bundle overlaps both standalone buys" not in question.lower():
        raise ValueError("Could not verify the signed package terms and overlap rule.")
    packages = {}
    for cost, ad, region, orders, installs, uninstalls in standalones:
        row = line(region, ad, cost, int(orders), int(installs), int(uninstalls))
        packages[f"{region} {ad}"] = [row]
    counts = {region: (int(installs), int(uninstalls)) for uninstalls, installs, region in
              re.findall(r"(\d+) uninstalls? from (\d+) ([\w -]+?) installs",
                         re.sub(r"\band (\d+) from\b", r"and \1 uninstall from", bundle[2]), re.I)}
    prices = re.findall(MONEY + r" on ([\w -]+?) (ad_\d+) for (\d+)", bundle[1], re.I)
    if len(prices) != 2 or set(counts) != {row[1] for row in prices}:
        raise ValueError("Projected bundle counts cannot be mapped to both quoted placements.")
    packages["Two-market bundle"] = [
        line(region, ad, cost, int(orders), *counts[region]) for cost, region, ad, orders in prices
    ]
    if {item["key"] for rows in packages.values() for item in rows} != {
        item["key"] for item in packages["Two-market bundle"]
    }:
        raise ValueError("The recorded overlap does not match the quoted placements.")
    return packages


def _totals(rows):
    return {field: sum(row[field] for row in rows) for field in ("cents", "orders", "installs", "uninstalls")}


def _evaluate(rows, options, budget, account_limit, market_limit, booking_open, commitments):
    totals = _totals(rows)
    reasons = []
    keys = [row["key"] for row in rows]
    if len(keys) != len(set(keys)):
        reasons.append("Packages overlap on a quoted placement.")
    if not booking_open:
        reasons.append("The booking deadline is past.")
    if totals["cents"] > budget:
        reasons.append("Package combination exceeds the request budget.")
    by_scope = defaultdict(list)
    market_spend = defaultdict(int)
    for row in rows:
        option = options[row["key"]]
        by_scope[row["key"][0]].append(row)
        market_spend[option["scope"]["region"]] += row["cents"]
        gate = option.get("creative_clearance")
        if gate and gate["status"] != "verified_present":
            reasons.append("A quoted placement has no verified creative clearance.")
        cap = option["caps"]["ad_max_spend_usd"]
        if cap is not None and row["cents"] > cents(cap):
            reasons.append("Quoted placement exceeds its current ad cap.")
        capacity = option["caps"]["remaining_capacity"]
        if capacity == 0 or (capacity is not None and cap is None):
            reasons.append("Quoted placement lacks approved dollar capacity.")
    for scope_rows in by_scope.values():
        cap = options[scope_rows[0]["key"]]["caps"]["scope_max_spend_usd"]
        scope_totals = _totals(scope_rows)
        if cap is not None and scope_totals["cents"] > cents(cap):
            reasons.append("Quoted placements exceed their shared scope cap.")
        if market_limit is not None and Fraction(
            100 * scope_totals["uninstalls"], scope_totals["installs"]
        ) > market_limit:
            reasons.append("A funded market exceeds its projected uninstall limit.")
    rate = Fraction(100 * totals["uninstalls"], totals["installs"])
    if rate > account_limit:
        reasons.append("Portfolio exceeds the account-wide projected uninstall limit.")
    if not meets_market_constraints(market_spend, commitments):
        reasons.append("Package combination does not meet the explicit market commitments.")
    return totals, float(rate), reasons


def allocate_signed_portfolio(request, options, budget, commitments=None):
    """Return None for ordinary requests, or a cutoff-valid portfolio decision."""
    question = request.get("question", "")
    if "fixed booking options" not in question.lower():
        return None
    if (request["objective"] != "max_confirmed_outcomes"
            or request["secondary_metric"] != "seven_day_uninstall_rate"
            or request["secondary_operator"] != "<="):
        return [], budget, {"status": "unavailable", "reason": "Unrecognized signed portfolio metric basis."}
    try:
        packages = _packages(question, options)
    except ValueError as error:
        return [], budget, {"status": "unavailable", "reason": str(error)}
    options_by_key = {(o["scope"]["scope_id"], o["ad"]["ad_id"]): o for o in options}
    limit = Fraction(str(request["secondary_limit_pct"]))
    market = re.search(r"(\d+(?:\.\d+)?)% uninstall cap in every funded market", question, re.I)
    market_limit = Fraction(market[1]) if market else None
    deadline = request.get("decision_deadline")
    booking_open = not deadline or date.fromisoformat(request["as_of"]) <= date.fromisoformat(deadline)
    results = []
    selected = []
    selected_names = ()
    best = (0, 0)
    for size in range(1, len(packages) + 1):
        for names in combinations(sorted(packages), size):
            rows = [row for name in names for row in packages[name]]
            totals, rate, reasons = _evaluate(
                rows, options_by_key, budget, limit, market_limit, booking_open, commitments or {}
            )
            rank = (totals["orders"], -totals["cents"])
            if not reasons and rank > best:
                best, selected = rank, rows
                selected_names = names
            results.append({"packages": names, "spend_usd": usd(totals["cents"]),
                            "projected_outcomes": totals["orders"], "installs": totals["installs"],
                            "uninstalls": totals["uninstalls"], "uninstall_pct": rate, "reasons": reasons})
    return selected, budget - sum(r["cents"] for r in selected), {
        "status": "projected", "source_id": request["case_id"], "alternatives": results,
        "selected_packages": selected_names,
        "account_limit_pct": float(limit),
        "per_market_limit_pct": float(market_limit) if market_limit is not None else None,
    }
