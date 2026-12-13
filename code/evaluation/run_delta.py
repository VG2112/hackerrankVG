"""Reconcile independent verdicts and allocation changes across two scored runs."""

import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _trace(run):
    with (run / "traces.jsonl").open(encoding="utf-8") as stream:
        return {row["case_id"]: row for row in map(json.loads, stream)}


def _cents(value):
    return int(Decimal(str(value)) * 100)


def _key(record):
    return record["scope"]["scope_id"], record["ad_variant_id"]


def _rollout(row):
    return {_key(a): _cents(a["allocation_usd"]) for a in row["allocations"]}


def _issue_sets(run):
    audit = _read(run / "validation.json")
    return {issue: set(data["case_ids"]) for issue, data in audit["issue_cases"].items()}


def _ordered(cases):
    return sorted(cases, key=lambda case: int(case.split("_")[-1]))


def _creative_delta(before, after):
    def gates(row):
        return {_key(o): o["creative_clearance"] for o in row["trace"]["options"] if o["creative_clearance"]}

    before_gates = gates(before)
    changes = []
    for (scope, ad), gate in gates(after).items():
        old = before_gates.get((scope, ad), {}).get("status")
        if old != gate["status"]:
            changes.append({"scope": scope, "ad": ad, "before": old, "after": gate["status"],
                            "rule": gate["rule"], "observations": gate["observations"]})
    return changes


def _funding_delta(before, after):
    archived, revised = _rollout(before), _rollout(after)
    options = {_key(o): o for o in after["trace"]["options"]}
    differences = []
    for scope, ad in sorted(archived.keys() | revised.keys()):
        key = scope, ad
        left, right = archived.get(key, 0), revised.get(key, 0)
        if left != right:
            trace = options[key]
            gate = trace["creative_clearance"]
            differences.append({"scope": scope, "ad": ad, "baseline_cents": left, "revised_cents": right,
                                "reasons": trace["reasons"], "source_ids": trace["source_ids"],
                                "governing_rule": gate["rule"] if gate else None,
                                "observations": gate["observations"] if gate else []})
    return differences


def _exposure(before, revised):
    """Budget-bounded ceiling if the disputed, financially eligible placements clear."""
    def bound(row):
        metrics = {_key(m): m for m in row["decision_metrics"]}
        scope_caps = defaultdict(int)
        budget = _cents(row["trace"]["budget_usd"])
        disputed = []
        for option in row["trace"]["options"]:
            gate = option["creative_clearance"]
            key = _key(option)
            metric = metrics[key]
            room = option["caps"]["max_spend_usd"]
            if (not gate or gate["status"] != "could_not_verify" or not option["eligibility"]["eligible"]
                    or metric["secondary"]["meets_limit"] is not True or metric["primary"]["status"] != "confirmed"
                    or metric["primary"]["name"] == "net_value" and metric["primary"]["value"] <= 0
                    or room == 0):
                continue
            caps = option["caps"]
            scope_cap = caps["scope_max_spend_usd"]
            cap = min(budget, _cents(scope_cap)) if scope_cap is not None else budget
            scope_caps[key[0]] = min(cap, scope_caps[key[0]] + (_cents(room) if room is not None else cap))
            disputed.append({"scope": key[0], "ad": key[1], "deliveries": option["delivery_ids"],
                             "cap_cents": _cents(room) if room is not None else None,
                             "rule_source": gate["rule"]["source_id"]})
        maximum = min(budget, sum(scope_caps.values()))
        return {"maximum_cents": maximum,
                "release_ceiling_cents": min(maximum, _cents(row["unallocated_budget_usd"])),
                "transfer_ceiling_cents": min(maximum, sum(_rollout(row).values())),
                "placements": disputed}

    return {"case_id": before["case_id"], "baseline": bound(before), "revised": bound(revised)}


def compare(baseline, revised):
    previous, current = _trace(baseline), _trace(revised)
    if previous.keys() != current.keys():
        raise ValueError("Run delta requires matching case IDs.")
    previous_sets, current_sets = _issue_sets(baseline), _issue_sets(revised)
    before_review = set().union(*previous_sets.values())
    after_review = set().union(*current_sets.values())
    reports, exposure = {}, []
    for case in _ordered(previous):
        before, after = previous[case], current[case]
        balance_before, balance_after = (_cents(row["unallocated_budget_usd"]) for row in (before, after))
        moves = _funding_delta(before, after)
        debits = sum(max(0, move["baseline_cents"] - move["revised_cents"]) for move in moves)
        credits = sum(max(0, move["revised_cents"] - move["baseline_cents"]) for move in moves)
        if credits - debits != balance_before - balance_after:
            raise ValueError(f"Allocation movement fails to reconcile against balance for {case}.")
        gates = _creative_delta(before, after)
        response = [field for field in ("comparisons", "creative_recommendations", "rationale",
                                        "decision_metrics", "test_feasibility") if before[field] != after[field]]
        if moves or gates or response or case in before_review | after_review:
            reports[case] = {
                "case_categories_before": sorted(k for k, cases in previous_sets.items() if case in cases),
                "case_categories_after": sorted(k for k, cases in current_sets.items() if case in cases),
                "placements": moves, "between_placements_cents": min(debits, credits),
                "from_unallocated_cents": max(0, credits - debits),
                "to_unallocated_cents": max(0, debits - credits),
                "unallocated_before_cents": balance_before, "unallocated_after_cents": balance_after,
                "creative_changes": gates, "changed_response_fields": response,
            }
        if case in previous_sets.get("creative_clearance_unverified", set()):
            exposure.append(_exposure(before, after))
    changed = {case for case, data in reports.items() if data["placements"]}
    cleared = {case for case, data in reports.items() if any(
        g["before"] == "could_not_verify" and g["after"] in {"verified_present", "verified_absent"}
        for g in data["creative_changes"])}
    analysis_only = {case for case, data in reports.items() if data["changed_response_fields"]} - cleared - changed
    return {
        "summary": {
            "cases": len(previous), "baseline_review": len(before_review), "revised_review": len(after_review),
            "changed_allocation_cases": _ordered(changed),
            "allocation_changes_outside_original_review": _ordered(changed - before_review),
            "clarified_creative_without_dollar_change": _ordered(cleared - changed),
            "response_changes_without_dollars_or_creative_status": _ordered(analysis_only),
            "nondollar_changes_outside_original_review": _ordered((cleared | analysis_only) - before_review - changed),
            "unallocated_before_cents": sum(_cents(x["unallocated_budget_usd"]) for x in previous.values()),
            "unallocated_after_cents": sum(_cents(x["unallocated_budget_usd"]) for x in current.values()),
            **{k: sum(row[k] for row in reports.values())
               for k in ("between_placements_cents", "from_unallocated_cents", "to_unallocated_cents")},
        },
        "issue_sets": {label: {
            "before": _ordered(previous_sets.get(label, set())), "after": _ordered(current_sets.get(label, set()))
        } for label in sorted(previous_sets.keys() | current_sets.keys())},
        "potential_exposure": sorted(exposure, key=lambda e: -e["baseline"]["maximum_cents"]),
        "cases": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--revised", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.baseline, args.revised)
    args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
