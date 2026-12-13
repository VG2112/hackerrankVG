"""Reopen the scored files and independently audit the input and decision records."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3


ROOT = Path(__file__).resolve().parents[2]
TABLE_IDS = {
    "ads": "ad_id", "case_scopes": "scope_id", "delivery_report": "delivery_id",
    "outcome_reports": "report_id", "secondary_reports": "report_id",
    "ad_limits": "limit_id", "ab_tests": "comparison_id", "video_segment_metrics": "segment_report_id",
}
OUTPUT_TO_TRACE = {
    "allocations_json": "allocations", "decision_metrics_json": "decision_metrics",
    "creative_recommendations_json": "creative_recommendations", "comparisons_json": "comparisons",
    "evidence_refs_json": "evidence_refs",
}
DEFERRED = {"creative_clearance_unverified", "funding_candidate_creative_unverified",
            "future_design_missing", "priced_design_missing", "reference_parity_unverified",
            "reference_unavailable", "peer_idea_missing", "guardrail_pending", "guardrail_partial",
            "measurement_pooling_unverified"}


def strict_json(text):
    def invalid(value):
        raise ValueError(f"Invalid JSON constant: {value}")
    return json.loads(text, parse_constant=invalid)


def money(value):
    return Decimal(str(value))


def _key(record):
    return record["scope"]["scope_id"], record["ad_variant_id"]


def _date_visible(row, cutoff):
    return all(row.get(field, cutoff) <= cutoff for field in ("effective_on", "reported_on", "delivery_date"))


class RawEvidence:
    def __init__(self, dataset):
        self.dataset = dataset.resolve()
        self.tables = {}
        self.sources = defaultdict(list)
        self.delivery_by_pair = defaultdict(list)
        self.outcomes_by_delivery = defaultdict(list)
        self.secondary_by_delivery = defaultdict(list)
        self.limits_by_pair = defaultdict(list)
        self.hashes = {}
        self.reviews = json.loads((ROOT / "code/creative_observations.json").read_text(encoding="utf-8"))
        for table, id_field in TABLE_IDS.items():
            uri = (dataset / f"{table}.sqlite").resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                conn.row_factory = sqlite3.Row
                for packet in conn.execute(f"SELECT * FROM {table}"):
                    row = dict(packet)
                    source_id = row[id_field]
                    self.sources[source_id].append(row)
                    if table != "ab_tests":
                        self.tables[source_id] = row
                    if table == "delivery_report":
                        self.delivery_by_pair[row["scope_id"], row["ad_id"]].append(row)
                    elif table == "outcome_reports":
                        self.outcomes_by_delivery[row["delivery_id"]].append(row)
                    elif table == "secondary_reports":
                        self.secondary_by_delivery[row["delivery_id"]].append(row)
                    elif table == "ad_limits":
                        self.limits_by_pair[row["scope_id"], row["ad_id"]].append(row)

    def visible_deliveries(self, key, cutoff):
        return [d for d in self.delivery_by_pair[key] if _date_visible(d, cutoff)]

    def active_limit(self, key, cutoff):
        return max((l for l in self.limits_by_pair[key] if _date_visible(l, cutoff)),
                   key=lambda l: (l["effective_on"], l["reported_on"], l["limit_id"]), default=None)

    def secondary(self, delivery, metric, cutoff):
        return max((r for r in self.secondary_by_delivery[delivery] if r["metric"] == metric
                    and r["reported_on"] <= cutoff), key=lambda r: r["reported_on"], default=None)

    def qualifying(self, delivery, request):
        reports = [r for r in self.outcomes_by_delivery[delivery] if
                   r["event"] == request["success_event"] and r["reported_on"] <= request["as_of"]]
        if "latest signed seven-day reconciliation" in request["question"].casefold():
            reports = [r for r in reports if (r["measurement_definition"] or "").casefold().startswith(
                "signed seven-day reconciliation")]
        return max(reports, key=lambda r: r["reported_on"], default=None)

    def asset_exists(self, name):
        path = (self.dataset / name).resolve()
        return path.is_relative_to(self.dataset) and path.is_file()

    def digest(self, name):
        if name not in self.hashes and self.asset_exists(name):
            self.hashes[name] = hashlib.sha256((self.dataset / name).read_bytes()).hexdigest()
        return self.hashes.get(name)


def _source_check(raw, source_id, cutoff, case, observation_ids):
    if source_id == case or source_id in observation_ids:
        return None
    if source_id in raw.sources:
        if not any(_date_visible(row, cutoff) for row in raw.sources[source_id]):
            return "future_source"
        return None
    if source_id.startswith(("campaign_briefs/", "media/")) and raw.asset_exists(source_id):
        return None
    return "source_not_found"


def _primary_check(raw, request, metric, deliveries):
    primary = metric["primary"]
    operands = primary["operands"]
    count, spend = operands["qualifying_count"], operands["spend_usd"]
    if count is None:
        if primary["status"] == "pending":
            reports = [raw.qualifying(d["delivery_id"], request) for d in deliveries]
            if not any(r and r["count"] is None and r["settles_on"]
                       and r["report_id"] in primary["source_ids"] for r in reports):
                return "pending outcome lacks a current unsettled report"
        return None
    raw_ids = {d["delivery_id"] for d in deliveries}
    qualifying = [
        row for source in primary["source_ids"] if (row := raw.tables.get(source))
        and row.get("stage") == "outcome"
    ]
    if (not qualifying or {r["delivery_id"] for r in qualifying} != raw_ids
            or len(qualifying) != len(raw_ids)
            or any(r["event"] != request["success_event"] or r["count"] is None
                   or r["reported_on"] > request["as_of"] for r in qualifying)
            or sum(r["count"] for r in qualifying) != count
            or spend is None or sum(money(d["spend_usd"]) for d in deliveries) != money(spend)):
        return "qualifying count or historical spend does not reconcile to cited delivery records"
    if any(raw.qualifying(r["delivery_id"], request) != r for r in qualifying):
        return "qualifying report is not the latest authorized snapshot"
    if primary["status"] not in {"confirmed", "partial_window"}:
        return None
    if primary["name"] == "cost_per_outcome" and count:
        expected = float(Fraction(money(spend)) / count)
    elif primary["name"] == "max_confirmed_outcomes":
        expected = count
    elif primary["name"] == "net_value" and operands.get("outcome_value_usd") is not None:
        unit = money(operands["outcome_value_usd"]) - money(operands["incentive_cost_usd"])
        expected = float(unit * count - money(spend))
    else:
        return None
    if abs(primary["value"] - expected) > 1e-9:
        return "primary value differs from the verified operands"
    return None


def _secondary_check(raw, request, metric, deliveries):
    secondary = metric["secondary"]
    cutoff = request["as_of"]
    rows = [raw.secondary(d["delivery_id"], request["secondary_metric"], cutoff) for d in deliveries]
    if secondary["status"] == "partial_window" and secondary.get("bounds"):
        audit = re.search(r"fixed (\d+)-checkout cohort: (\d+) have been adjudicated", request["question"])
        observed = re.search(r"records (\d+) misroutes? among", request["question"])
        if not audit or not observed or len(rows) != 1 or not rows[0]:
            return "partial authorization lacks supporting audit"
        total, reviewed, seen = int(audit[1]), int(audit[2]), int(observed[1])
        expected = Fraction(100 * (seen + total - reviewed), total)
        if (rows[0]["denominator"] != total or rows[0]["numerator"] is not None
                or secondary["bounds"]["worst_case_pct"] != float(expected)
                or secondary["bounds"]["best_case_pct"] != 100 * seen / total
                or secondary["meets_limit"] != (expected <= Fraction(request["secondary_limit_pct"]))):
            return "worst-case arithmetic or authorization is inconsistent with the audit"
        return None
    if secondary["status"] == "pending":
        if (not any(r and r["numerator"] is None and r["settles_on"]
                    and r["report_id"] in secondary["source_ids"] for r in rows)
                or secondary["meets_limit"] is not None or secondary["value"] is not None):
            return "pending status does not match the latest dated review"
        return None
    if secondary["status"] != "confirmed":
        return None
    if not rows or any(not r or r["numerator"] is None or not r["denominator"] for r in rows):
        return "confirmed secondary value lacks a measured numerator or denominator"
    if any(r["report_id"] not in secondary["source_ids"] for r in rows):
        return "secondary metric failed to cite its latest dated source"
    numerator = sum(r["numerator"] for r in rows)
    denominator = sum(r["denominator"] for r in rows)
    rate, limit = Fraction(100 * numerator, denominator), Fraction(request["secondary_limit_pct"])
    valid = rate <= limit if request["secondary_operator"] == "<=" else rate >= limit
    if ((secondary["operands"]["numerator"], secondary["operands"]["denominator"]) != (numerator, denominator)
            or abs(secondary["value"] - float(rate)) > 1e-9 or secondary["meets_limit"] is not valid):
        return "confirmed secondary value or limit does not match independent count arithmetic"
    return None


def _observation_check(raw, obs, ad_id=None, cutoff=None):
    if obs["status"] == "could_not_verify":
        return None
    if obs["modality"] == "copy":
        ad = raw.tables.get(obs.get("source_id"), {})
        if ad.get("ad_copy") != obs.get("value"):
            return "copy does not match the cited catalog record"
        if ad_id and ad.get("ad_id") != ad_id:
            return "binding copy belongs to another catalog ad"
        if ("cta" in obs and obs["cta"] != ad.get("cta") or "asset_count" in obs
                and obs["asset_count"] != len((ad.get("media_path") or "").splitlines())):
            return "CTA or attachment count differs from the catalog"
        return None
    asset = obs.get("asset_path")
    if not asset or raw.digest(asset) != obs.get("sha256") or not obs.get("sha256"):
        return "observation does not match the asset version"
    if ad_id and asset not in raw.tables[ad_id]["media_path"].splitlines():
        return "observation does not match a catalog asset of the funded ad"
    if obs.get("origin") == "reviewed_manifest":
        fields = ("asset_path", "sha256", "feature", "crop_top_pct", "modality", "timestamp_ms", "value", "status",
                  "placement_window_ms", "reviewed_window_ms", "decoded_frame_count")
        if not any(all(review.get(k) == obs.get(k) for k in fields) for review in raw.reviews):
            return "review provenance cannot be reproduced from the manifest"
    elif obs.get("origin") == "local_decode":
        if obs.get("modality") != "audio" or not obs.get("decoded_sample_count"):
            return "audio claim lacks decoded samples"
    else:
        return "affirmative creative observation has no verified offline provenance"
    window = obs.get("served_window_ms")
    timestamp = obs.get("timestamp_ms")
    if timestamp is not None and (not window or not window[0] <= timestamp < window[1]):
        return "observed frame is outside its allowed window"
    if obs.get("placement_window_ms") and obs["placement_window_ms"] != window:
        return "review provenance belongs to a different render window"
    if window and obs["origin"] == "reviewed_manifest" and obs["status"] == "verified_absent":
        if timestamp is not None or obs.get("reviewed_window_ms") != window or not obs.get("decoded_frame_count"):
            return "absence in a video needs documented frame coverage for the entire review window"
    if obs.get("window_source_ids"):
        rows = [raw.tables.get(s) for s in obs["window_source_ids"]]
        if any(r is None or r["delivery_id"] != obs.get("delivery_id") or r["reported_on"] > cutoff for r in rows):
            return "served window failed to reconcile to dated playback records"
        spans = sorted((r["segment_start_ms"], r["segment_end_ms"]) for r in rows)
        delivered = obs.get("delivered_window_ms", window)
        if ([spans[0][0], spans[-1][1]] != delivered or any(a[1] != b[0] for a, b in zip(spans, spans[1:]))
                or window and not delivered[0] <= window[0] < window[1] <= delivered[1]):
            return "served window failed to reconcile to contiguous playback records"
    return None


def _comparison_pool_check(raw, request, comparison, arm, deliveries):
    pooled_primary = arm["primary"]["operands"]["qualifying_count"] is not None
    pooled_secondary = arm["secondary"]["status"] == "confirmed"
    if len(deliveries) < 2 or not (pooled_primary or pooled_secondary):
        return None
    primary = arm["primary"]
    guardrail = arm["secondary"]
    rows = [r for r in raw.sources[comparison] if r["arm_id"] == arm["arm_id"]
            and r["delivery_id"] in arm["delivery_ids"] and _date_visible(r, request["as_of"])]
    if len(rows) != len(deliveries) or any("matched audit window" not in r["held_fixed"].lower() for r in rows):
        return "pool lacks a cutoff-valid membership record or a matching audit window"
    explicitly_disjoint = all("with disjoint subjects" in r["assignment_method"].lower()
                              and "used distinct eligible keys" in r["assignment_method"].lower() for r in rows)
    return_reconciliation = request["secondary_metric"].endswith("_return_rate") and all(
        "mutually exclusive assignment roster" in r["held_fixed"].lower()
        and "assignment roster passed deduplication and no replacements joined it" in r["assignment_method"].lower()
        and "removed from the retained-order count" in r["assignment_method"].lower() for r in rows)
    if not (explicitly_disjoint or return_reconciliation):
        return "pool lacks explicit disjoint counting units or a deduplicated return reconciliation"
    if pooled_primary:
        reports = [raw.qualifying(d["delivery_id"], request) for d in deliveries]
        definitions = {(r["measurement_definition"] or "").lower() for r in reports if r}
        if not all(reports) or any(r["settles_on"] or r["count"] is None for r in reports):
            return "pooled qualifying outcomes are missing or unsettled"
        if len(definitions) > 1 and not (return_reconciliation and all(
                not d or d.startswith("signed return reconciliation.") for d in definitions)):
            return "pooled outcome definitions differ"
        if comparison not in primary["source_ids"]:
            return "pooled primary did not cite its arm roster"
    if pooled_secondary:
        reviews = [raw.secondary(d["delivery_id"], request["secondary_metric"], request["as_of"])
                   for d in deliveries]
        if (not all(reviews) or len({r["window_days"] for r in reviews}) != 1
                or comparison not in guardrail["source_ids"]):
            return "pooled secondary does not cite a compatible audit and roster"
    return None


def _check_test(item, remaining):
    if item.get("available_for_test_usd") is not None and money(item["available_for_test_usd"]) != remaining:
        return "available test balance differs from unallocated rollout balance"
    cost = item.get("estimated_cost_usd")
    if cost is not None:
        if item.get("fits_budget") is not (money(cost) <= remaining):
            return "test budget flag contradicts cost and rollout balance"
        if item.get("media_per_arm_usd") is not None:
            sum_cost = item["arm_count"] * money(item["media_per_arm_usd"]) + money(item["setup_fee_usd"])
            if sum_cost != money(cost):
                return "priced-test arithmetic omits arms or fees"
    for slot in item.get("slot_options", []):
        issue = _check_test(slot | {"start": item["start"]}, remaining)
        if issue:
            return issue
    if item.get("slot_options"):
        fitting = [s for s in item["slot_options"] if s["fits_budget"] and s["fits_deadline"] and s["fits_audience"]]
        best = max(fitting, key=lambda s: s["recipients_per_arm"], default=None)
        if item.get("selected_slot") != (best["slot"] if best else None):
            return "selected test slot does not maximize the feasible roster"
    if item.get("fits_audience") is not None and item["fits_audience"] is not (
        item["available_recipients_per_arm"] >= item["recipients_per_arm"]
    ):
        return "test roster flag contradicts the signed minimum and capacity"
    if item.get("fits_deadline") is not None and item.get("start") and item.get("result_deadline"):
        end = date.fromisoformat(item["start"]) + timedelta(days=item["delivery_days"] + item["reporting_days"])
        if item["fits_audience"] and item["result_on"] != end.isoformat():
            return "readout date omits delivery or reporting time"
        if item["fits_deadline"] is not (item["fits_audience"] and end <= date.fromisoformat(item["result_deadline"])):
            return "deadline flag contradicts the roster or readout date"
    return None


def _audit_case(raw, request, row, plan, coverage):
    issues = []
    case, cutoff = request["case_id"], request["as_of"]
    trace = plan["trace"]

    def issue(code, message, key=None):
        record = {"code": code, "detail": message}
        if key:
            record["scope_id"], record["ad_id"] = key
        if record not in issues:
            issues.append(record)

    if trace["as_of"] != cutoff or money(trace["budget_usd"]) != money(request["budget_usd"]):
        issue("trace_context", "Trace cutoff or budget differs from the request.")
    if trace.get("runtime_errors"):
        issue("runtime_error", "Case records an execution error.")
    for column, key in OUTPUT_TO_TRACE.items():
        if row[column] != plan[key]:
            issue("trace_output_mismatch", f"{column} differs from the trace.")
    remaining = money(row["unallocated_budget_usd"])
    if remaining != money(plan["unallocated_budget_usd"]) or row["rationale"] != plan["rationale"]:
        issue("trace_output_mismatch", "Budget balance or rationale differs from the trace.")
    metrics = {_key(m): m for m in row["decision_metrics_json"]}
    traces = {_key(t): t for t in trace["options"]}
    sources = row["evidence_refs_json"]
    obs_ids = {r["source_id"] for r in sources if r.get("observation")}
    obs_ids.update(o["source_id"] for o in trace.get("creative_observations", []) if o.get("source_id"))
    ref_ids = {r["source_id"] for r in sources}
    for source in sources:
        if source.get("observation"):
            if error := _observation_check(raw, source["observation"], cutoff=cutoff):
                issue("unsupported_creative_citation", error + f" ({source['source_id']})")
        if error := _source_check(raw, source["source_id"], cutoff, case, obs_ids):
            issue(error, source["source_id"])

    funded = {}
    spent = defaultdict(Decimal)
    for item in row["allocations_json"]:
        key = _key(item)
        scope, ad = (raw.tables.get(source) for source in key)
        amount = money(item["allocation_usd"])
        if key in funded or amount <= 0 or amount != amount.quantize(Decimal(".01")):
            issue("invalid_allocation", "Allocation must be a unique positive cent amount.", key)
        funded[key] = amount
        spent[key[0]] += amount
        if not scope or scope["case_id"] != case or scope["eligible"] != 1 or not ad or (
            ad["campaign_id"] != request["campaign_id"] or ad["ad_source"] != "campaign"
        ):
            issue("ineligible_funding", "Scope or ad is not eligible for this client.", key)
            continue
        cap = raw.active_limit(key, cutoff)
        if cap and (cap["max_spend_usd"] is not None and amount > money(cap["max_spend_usd"])
                    or cap["remaining_capacity"] == 0):
            issue("ad_cap", "Spend exceeds the current ad-level cap.", key)
        if cutoff > request["decision_deadline"]:
            issue("booking_deadline", "The request was booked after its decision deadline.", key)
        if scope["max_spend_usd"] is not None and spent[key[0]] > money(scope["max_spend_usd"]):
            issue("scope_cap", "Total through this placement exceeds the shared scope cap.", key)
        metric, t = metrics.get(key), traces.get(key, {})
        if metric is None or money(t.get("allocation_usd", 0)) != amount:
            issue("funding_trace", "Funded dollars or metric are missing in the decision trace.", key)
            continue
        if not metric.get("rollout_projection") and (
            metric["primary"]["status"] != "confirmed" or metric["secondary"]["meets_limit"] is not True
        ):
            issue("guardrail_funding", "Dollars were assigned without established funding metrics.", key)
        if "Require zero live-mode misroutes" in request["question"]:
            audits = [raw.secondary(d["delivery_id"], "live_mode_misrouting_rate", cutoff)
                      for d in raw.visible_deliveries(key, cutoff)]
            if not audits or any(not r or r["numerator"] != 0 or not r["denominator"] for r in audits):
                issue("zero_misroutes", "Funding violates the independent live-mode audit.", key)
        min_count = re.search(r"Require at least (\d+) confirmed outcomes", request["question"])
        if min_count and (metric["primary"]["operands"]["qualifying_count"] or 0) < int(min_count[1]):
            issue("minimum_count", "Funding misses the request's minimum confirmed outcomes.", key)
        gate = t.get("creative_clearance")
        if gate and gate["status"] != "verified_present":
            issue("unverified_funding", "A binding creative rule is unresolved or failed.", key)
        elif gate:
            rule = gate["rule"]
            rule_source = rule["source_id"]
            original = request["question"] if rule_source == case else (cap or {}).get("reason")
            if rule["text"] != original or rule_source not in ref_ids or not gate["observations"]:
                issue("missing_creative_authority", "Funding requires the signed rule and supporting observations.", key)
            for obs in gate["observations"]:
                if error := _observation_check(raw, obs, key[1], cutoff):
                    issue("unsupported_funded_creative", error, key)
        elif coverage["binding_creative_requirement"] and cap and re.search(
            r"caption.only|creative|artwork|served|placement sign.off|show a working", cap["reason"], re.I
        ) and "talent clearance for the new overlay" not in cap["reason"].lower():
            issue("creative_rule_missing", "An active signed rule was not evaluated for this ad.", key)

    if remaining < 0 or sum(funded.values(), Decimal(0)) + remaining != money(request["budget_usd"]):
        issue("budget", "Rollout dollars plus unallocated balance do not reconcile.")
    members = re.search(r"shared cap covers (ad_\d+) and (ad_\d+)", request["question"])
    cap_versions = re.findall(r"shared cap published and effective on ([0-9-]+) (?:is|was) \$([\d.]+)",
                              request["question"])
    if members and cap_versions:
        versions = [(day, money(amt.rstrip("."))) for day, amt in cap_versions if day <= cutoff]
        if not versions or sum(amt for key, amt in funded.items() if key[1] in members.groups()) > max(versions)[1]:
            issue("cross_ad_cap", "Total through signed ad group exceeds its as-of cap.")
    portfolio = trace.get("signed_portfolio")
    if any(metric.get("rollout_projection") for key, metric in metrics.items() if key in funded):
        forecasts = [metrics[key]["rollout_projection"] for key in funded]
        rate = Fraction(100 * sum(p["uninstalls"] for p in forecasts), sum(p["installs"] for p in forecasts))
        if rate > Fraction(request["secondary_limit_pct"]):
            issue("portfolio_guardrail", "The selected mix exceeds the account-wide projected guardrail.")
        per_market = re.search(r"(\d+(?:\.\d+)?)% uninstall cap in every funded market", request["question"])
        if per_market and any(Fraction(100 * p["uninstalls"], p["installs"]) > Fraction(per_market[1]) for p in forecasts):
            issue("portfolio_market_guardrail", "A selected market exceeds its projected cap.")
        if not portfolio or not portfolio["selected_packages"]:
            issue("portfolio_trace", "The forecast has no selected signed package.")

    for key, metric in metrics.items():
        deliveries = raw.visible_deliveries(key, cutoff)
        for field in ("primary", "secondary"):
            for source in metric[field]["source_ids"]:
                if error := _source_check(raw, source, cutoff, case, obs_ids):
                    issue(error, source, key)
        if error := _primary_check(raw, request, metric, deliveries):
            issue("primary_evidence", error, key)
        if error := _secondary_check(raw, request, metric, deliveries):
            issue("secondary_evidence", error, key)
        t = traces.get(key, {})
        gate = t.get("creative_clearance")
        if gate and gate["status"] == "could_not_verify" and t["eligibility"]["eligible"]:
            issue("creative_clearance_unverified", gate["reason"], key)
            cap = t["caps"]["max_spend_usd"]
            if (metric["primary"]["status"] == "confirmed" and metric["secondary"]["meets_limit"] is True
                    and money(request["budget_usd"]) > 0 and cap != 0
                    and (metric["primary"]["name"] != "net_value" or metric["primary"]["value"] > 0)):
                issue("funding_candidate_creative_unverified", "The financial evidence clears the gate. "
                      "Allocation still depends on creative verification.", key)
        if t.get("eligibility", {}).get("eligible"):
            status = metric["secondary"]["status"]
            if status == "pending":
                issue("guardrail_pending", "The secondary report is pending at the cutoff.", key)
            if status == "partial_window":
                issue("guardrail_partial", "The record is partial. Check the reported worst-case bounds.", key)
            if len(deliveries) > 1 and (
                metric["primary"]["status"] in {"unavailable", "pending"} or metric["secondary"]["status"] == "unavailable"
            ):
                issue("measurement_pooling_unverified",
                      " ".join(filter(None, (metric["primary"]["reason"], metric["secondary"]["reason"]))), key)
        if gate and key not in funded and gate["status"] != "could_not_verify":
            for obs in gate["observations"]:
                if error := _observation_check(raw, obs, key[1], cutoff):
                    issue("unsupported_unfunded_creative", error, key)

    for item in row["comparisons_json"]:
        if item["status"] in {"analyzed", "unavailable"} and item.get("comparison_id"):
            comparison = raw.sources.get(item["comparison_id"], [])
            for arm in item.get("arm_results", []):
                ids = {r["delivery_id"] for r in comparison if r["arm_id"] == arm["arm_id"] and _date_visible(r, cutoff)}
                if set(arm["delivery_ids"]) != ids:
                    issue("comparison_membership", f"Arm membership differs for {item['comparison_id']}.")
                    continue
                deliveries = [raw.tables[d] for d in arm["delivery_ids"]]
                checks = (_primary_check(raw, request, arm, deliveries),
                          _secondary_check(raw, request, arm, deliveries),
                          _comparison_pool_check(raw, request, item["comparison_id"], arm, deliveries))
                for error in filter(None, checks):
                    issue("comparison_metric_evidence", f"{item['comparison_id']}/{arm['arm_id']}. {error}")
        if item["status"] == "proposed":
            if (len(item.get("arms", [])) != 2 or len(set(item["arms"])) != 2
                    or len(item.get("varied", [])) != 1 or not item.get("held_fixed")
                    or item.get("primary_outcome") != request["success_event"]
                    or item.get("rollout_budget_effect_usd", 0) != 0):
                issue("test_design", "The proposed test needs two distinct arms, one change and the request outcome.")
            if error := _check_test(item, remaining):
                issue("test_feasibility", error)
    if plan["test_feasibility"]:
        if error := _check_test(plan["test_feasibility"], remaining):
            issue("test_feasibility", error)
        if not any(c["status"] == "proposed" for c in row["comparisons_json"]):
            issue("priced_design_missing", "The numeric test quote was calculated without an output test design.")
    if any(d["kind"] == "future_test_unverified" for d in trace["creative_diagnostics"]):
        issue("future_design_missing", "The requested future test has no supported design in this run.")
    if any(r["status"] == "unverified" for r in trace.get("reference_reviews", [])):
        issue("reference_parity_unverified", "A named extract shares an outcome name without established comparability.")
    if any(r["status"] == "unavailable" for r in trace.get("reference_reviews", [])):
        issue("reference_unavailable", "The named reference has no cutoff-valid extract.")
    if re.search(r"suggest one idea from the peer creative|review .+ creative alongside", request["question"], re.I
                 ) and not row["creative_recommendations_json"]:
        issue("peer_idea_missing", "The request asks for a creative idea from a peer. No grounded idea was emitted.")
    for ad, scope in re.findall(r"(ad_\d+) in (scope_\d+) was not funded", row["rationale"]):
        if (scope, ad) in funded:
            issue("contradictory_rationale", "Rationale rejects an allocated ad.", (scope, ad))
    rationale_allocs = {
        (scope, ad): money(amount) for ad, scope, amount in
        re.findall(r"(ad_\d+) in (scope_\d+) for USD (\d+\.\d{2})", row["rationale"].split(". USD")[0])
    }
    if rationale_allocs != funded:
        issue("contradictory_rationale", "Narrated allocations differ from the recorded dollars.")
    return issues


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(dataset, output, traces, coverage):
    expected = _read_csv(dataset / "marketing_requests.csv")
    expected_ids = [r["case_id"] for r in expected]
    with (dataset / "output.csv").open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    output_data, trace_data = output.read_bytes(), traces.read_bytes()
    checks = {
        "utf8_no_bom_lf": all(not data.startswith(b"\xef\xbb\xbf") and b"\r" not in data and data.endswith(b"\n")
                             for data in (output_data, trace_data)),
    }
    reader = csv.DictReader(io.StringIO(output_data.decode("utf-8"), newline=""))
    rows = list(reader)
    checks["published_header"] = reader.fieldnames == header
    checks["record_width"] = all(None not in r and all(value is not None for value in r.values()) for r in rows)
    ids = [row["case_id"] for row in rows]
    checks["exact_input_output_ids"] = len(expected_ids) == len(set(expected_ids)) == len(ids) == len(set(ids)) == 500 and set(ids) == set(expected_ids)
    packets = [strict_json(line) for line in trace_data.decode("utf-8").splitlines()]
    trace_ids = [p["case_id"] for p in packets]
    checks["exact_trace_ids"] = len(trace_ids) == len(set(trace_ids)) == len(ids) and set(trace_ids) == set(ids)
    checks["json_object_arrays"] = True
    for row in rows:
        for name in OUTPUT_TO_TRACE:
            row[name] = strict_json(row[name])
            checks["json_object_arrays"] &= (isinstance(row[name], list) and all(isinstance(x, dict) for x in row[name]))
    if not all(checks.values()):
        return {"structural_checks": checks, "independently_checked_cases": 0}
    output_rows = {r["case_id"]: r for r in rows}
    packet_map = {r["case_id"]: r for r in packets}
    raw = RawEvidence(dataset)
    creative_cases = set(coverage["categories"].get("binding_creative_requirement", {}).get("case_ids", []))
    by_type = defaultdict(list)
    verdicts = {}
    for request in expected:
        case = request["case_id"]
        issues = _audit_case(raw, request, output_rows[case], packet_map[case],
                             {"binding_creative_requirement": case in creative_cases})
        for code in sorted({item["code"] for item in issues}):
            by_type[code].append(case)
        hard = any(i["code"] not in DEFERRED for i in issues)
        verdicts[case] = {"verdict": "flagged" if hard else "review" if issues else "checks_clear",
                          "funded_usd": sum(a["allocation_usd"] for a in output_rows[case]["allocations_json"]),
                          "issues": issues}
    return {"structural_checks": checks, "input_cases": len(expected_ids), "output_rows": len(rows),
            "unique_output_ids": len(set(ids)), "traced_cases": len(trace_ids),
            "independently_checked_cases": len(verdicts),
            "judgment_verdicts": dict(Counter(x["verdict"] for x in verdicts.values())),
            "issue_cases": {k: {"count": len(v), "case_ids": v} for k, v in sorted(by_type.items())},
            "case_verdicts": verdicts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    coverage = strict_json(args.coverage.read_text(encoding="utf-8"))
    report = evaluate(args.dataset, args.output, args.trace, coverage)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"case_verdicts", "issue_cases"}}, indent=2))
    print(json.dumps({k: v["count"] for k, v in report.get("issue_cases", {}).items()}, indent=2))
    raise SystemExit(not all(report["structural_checks"].values()) or bool(report["judgment_verdicts"].get("flagged")))


if __name__ == "__main__":
    main()
