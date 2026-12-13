"""Select and independently check a small pilot of real creative clearances."""

import argparse
from collections import defaultdict
from contextlib import closing
import csv
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sqlite3

from creative_evidence import CreativeInspector, VisionProvider
from evidence import DEFAULT_DATASET
from planner import plan_campaign


def _select(db, requests, include_unreviewed):
    checks = [
        ("approved crop", lambda question: "display only the top" in question and "store address" in question),
        ("locked full image", lambda question: "must run in full" in question and "store address" in question),
    ]
    chosen = []
    for kind, condition in checks:
        chosen.append((kind, next(r for r in requests if condition(r["question"].lower()))))
    terms = [("served video duration", "%maximum 4-second video slot%"),
             ("body-copy language", "%requires%Telugu body copy%")]
    if include_unreviewed:
        terms.append(("unreviewed still image", "%white SKU display is the only approved presentation%"))
    for kind, pattern in terms:
        for request in requests:
            if db.execute("""
                SELECT 1 FROM ad_limits l JOIN case_scopes s USING(scope_id)
                WHERE s.case_id = ? AND l.reported_on <= ? AND l.effective_on <= ? AND l.reason LIKE ?
                  AND NOT EXISTS (
                    SELECT 1 FROM ad_limits newer WHERE l.scope_id = newer.scope_id AND l.ad_id = newer.ad_id
                    AND newer.reported_on <= ? AND newer.effective_on <= ?
                    AND (newer.effective_on, newer.reported_on) > (l.effective_on, l.reported_on)
                  )
                LIMIT 1
            """, (request["case_id"], request["as_of"], request["as_of"], pattern,
                  request["as_of"], request["as_of"])).fetchone():
                chosen.append((kind, request))
                break
        else:
            raise ValueError(f"No pilot request matched {kind}.")
    return chosen


def _audit(db, dataset, request, plan):
    errors = []
    sums = defaultdict(Decimal)
    traces = {(t["scope"]["scope_id"], t["ad_variant_id"]): t for t in plan["trace"]["options"]}
    for allocation in plan["allocations"]:
        scope, ad = key = allocation["scope"]["scope_id"], allocation["ad_variant_id"]
        amount = Decimal(str(allocation["allocation_usd"]))
        sums[scope] += amount
        raw_scope = db.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (scope,)).fetchone()
        raw_ad = db.execute("SELECT * FROM ads WHERE ad_id = ?", (ad,)).fetchone()
        if (not raw_scope or raw_scope["case_id"] != request["case_id"] or raw_scope["eligible"] != 1
                or not raw_ad or raw_ad["ad_source"] != "campaign" or amount <= 0):
            errors.append(f"Invalid booking scope or catalog entry for {key}.")
            continue
        if raw_scope["max_spend_usd"] is not None and sums[scope] > Decimal(str(raw_scope["max_spend_usd"])):
            errors.append(f"Scope cap exceeded for {scope}.")
        limit = db.execute("""
            SELECT * FROM ad_limits WHERE scope_id = ? AND ad_id = ? AND reported_on <= ? AND effective_on <= ?
            ORDER BY effective_on DESC, reported_on DESC LIMIT 1
        """, (scope, ad, request["as_of"], request["as_of"])).fetchone()
        if limit and limit["max_spend_usd"] is not None and amount > Decimal(str(limit["max_spend_usd"])):
            errors.append(f"Ad cap exceeded for {key}.")
        gate = traces[key]["creative_clearance"]
        if gate is None or gate["status"] != "verified_present":
            errors.append(f"Funded creative without an affirmative check for {key}.")
            continue
        deliveries = db.execute("""
            SELECT delivery_id, spend_usd FROM delivery_report
            WHERE ad_id = ? AND scope_id = ? AND delivery_date <= ?
        """, (ad, scope, request["as_of"])).fetchall()
        if len(deliveries) != 1:
            errors.append(f"Pilot audit needs a single mature delivery for {key}.")
        else:
            delivery = deliveries[0]
            guardrail = db.execute("""
                SELECT * FROM secondary_reports WHERE delivery_id = ? AND metric = ? AND reported_on <= ?
                ORDER BY reported_on DESC LIMIT 1
            """, (delivery["delivery_id"], request["secondary_metric"], request["as_of"])).fetchone()
            rate = (Fraction(100 * guardrail["numerator"], guardrail["denominator"])
                    if guardrail and guardrail["numerator"] is not None and guardrail["denominator"] else None)
            threshold = Fraction(request["secondary_limit_pct"])
            if rate is None or (rate > threshold if request["secondary_operator"] == "<=" else rate < threshold):
                errors.append(f"Funded placement fails the independent guardrail for {key}.")
        for obs in gate["observations"]:
            if obs["modality"] == "copy" and obs.get("value") != raw_ad["ad_copy"]:
                errors.append(f"Copy observation differs from the catalog for {key}.")
            if obs["modality"] == "visual":
                path = (dataset / raw_ad["media_path"]).resolve()
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != obs.get("sha256"):
                    errors.append(f"The visual observation has the wrong asset bytes for {key}.")
            if obs.get("window_source_ids"):
                segments = [db.execute("SELECT * FROM video_segment_metrics WHERE segment_report_id = ?",
                                       (source,)).fetchone() for source in obs["window_source_ids"]]
                if (any(s is None or s["delivery_id"] != obs["delivery_id"] or s["reported_on"] > request["as_of"]
                        for s in segments)
                        or [min(s["segment_start_ms"] for s in segments), max(s["segment_end_ms"] for s in segments)]
                        != list(obs["served_window_ms"])):
                    errors.append(f"The asserted playback window does not reconcile for {key}.")
                elif gate["rule"].get("max_duration_ms") is not None and (
                    obs["served_window_ms"][1] - obs["served_window_ms"][0] > gate["rule"]["max_duration_ms"]
                ):
                    errors.append(f"The recorded playback is longer than the slot for {key}.")
    if sum(sums.values()) + Decimal(str(plan["unallocated_budget_usd"])) != Decimal(request["budget_usd"]):
        errors.append("Budget does not reconcile.")
    return errors


def run_pilot(dataset=DEFAULT_DATASET, *, inspector=None, include_unreviewed=False):
    dataset = Path(dataset).resolve()
    if inspector is None:
        inspector = CreativeInspector(dataset)
    with (dataset / "marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
        requests = list(csv.DictReader(stream))
    result = []
    with closing(sqlite3.connect(":memory:", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for name in ("ad_limits", "case_scopes", "ads", "video_segment_metrics", "delivery_report",
                     "secondary_reports"):
            db.execute(f"ATTACH DATABASE ? AS source_{name}", ((dataset / f"{name}.sqlite").as_uri() + "?mode=ro",))
        for kind, request in _select(db, requests, include_unreviewed):
            plan = plan_campaign(request, dataset_dir=dataset, creative_inspector=inspector)
            result.append({
                "kind": kind, "case_id": request["case_id"], "as_of": request["as_of"],
                "allocations": plan["allocations"], "unallocated_usd": plan["unallocated_budget_usd"],
                "invariant_errors": _audit(db, dataset, request, plan),
                "clearance": [{
                    "ad": trace["ad_variant_id"], "scope": trace["scope"]["scope_id"],
                    "gate": trace["creative_clearance"], "funding": trace["allocation_usd"],
                } for trace in plan["trace"]["options"] if trace["creative_clearance"]],
                "model_usage": plan["trace"]["model_usage"],
            })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Enable the separately configured vision endpoint.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    provider = VisionProvider.from_env() if args.live else None
    if args.live and provider is None:
        parser.error("Set ORCHESTRATE_ENABLE_VISION=1 and supply the provider configuration.")
    observations = run_pilot(args.dataset, inspector=CreativeInspector(args.dataset, provider=provider),
                             include_unreviewed=args.live)
    print(json.dumps(observations, ensure_ascii=False, indent=2))
    raise SystemExit(any(case["invariant_errors"] for case in observations))
