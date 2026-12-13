"""Read-only decision evidence for a campaign request.

Call retrieve_evidence with a row from either request CSV. The result is a
JSON-compatible dictionary of ad/scope options, with SQLite records and IDs
under each option. Scope eligibility is independent of metric and cap checks.
Peer records are context for the campaign; their comparability is unverified.
"""

from collections import defaultdict
from collections.abc import Mapping
from contextlib import closing
from datetime import date
from decimal import Decimal
from operator import ge, le
from pathlib import Path
import sqlite3


DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "dataset"
DATABASES = (
    "ads",
    "case_scopes",
    "delivery_report",
    "outcome_reports",
    "secondary_reports",
    "ad_limits",
    "ab_tests",
    "video_segment_metrics",
)
LIMIT_OPERATORS = {"<=": le, ">=": ge}

DELIVERIES_SQL = """
SELECT d.*
FROM delivery_report d
JOIN case_scopes s USING (scope_id)
JOIN ads a USING (ad_id)
WHERE d.delivery_date <= :as_of AND a.campaign_id = :campaign_id
  AND (s.case_id = :case_id OR (s.case_id IS NULL AND a.ad_source = 'peer'))
ORDER BY d.delivery_id
"""

LIMITS_SQL = """
SELECT l.*
FROM ad_limits l
JOIN case_scopes s USING (scope_id)
JOIN ads a USING (ad_id)
WHERE s.case_id = :case_id AND a.campaign_id = :campaign_id
  AND a.ad_source = 'campaign'
  AND l.effective_on <= :as_of AND l.reported_on <= :as_of
ORDER BY l.effective_on DESC, l.reported_on DESC, l.limit_id
"""


def _read_brief(dataset: Path, campaign_id: str) -> dict:
    outcome_prefix = "- **Qualifying outcome** "
    for path in sorted((dataset / "campaign_briefs").glob("*.md")):
        brief = path.read_text(encoding="utf-8-sig")
        lines = brief.splitlines()
        if f"- **Campaign ID** `{campaign_id}`" not in lines:
            continue
        for line in lines:
            if line.startswith(outcome_prefix) and line[len(outcome_prefix):].strip():
                return {
                    "source_id": path.relative_to(dataset).as_posix(),
                    "qualifying_outcome": line[len(outcome_prefix):].strip(),
                    "text": brief,
                }
        raise ValueError(f"Qualifying outcome missing from {path.name}")
    raise ValueError(f"Campaign brief missing for {campaign_id}")


def _read_reports(db, table, delivery_ids, as_of, snapshot_key=()):
    if not delivery_ids:
        return {}
    placeholders = ", ".join("?" for _ in delivery_ids)
    # Table names and keys are constants at the call sites. All data is bound.
    rows = db.execute(
        f"SELECT * FROM {table} WHERE delivery_id IN ({placeholders})"
        " AND reported_on <= ? ORDER BY reported_on DESC, rowid",
        (*delivery_ids, as_of),
    )
    by_delivery = defaultdict(list)
    seen = set()
    for row in rows:
        if snapshot_key:
            key = (row["delivery_id"], *(row[name] for name in snapshot_key))
            if key in seen:
                continue
            seen.add(key)
        by_delivery[row["delivery_id"]].append(dict(row))
    return by_delivery


def _delivery_evidence(db, deliveries, as_of, success_event, question):
    ids = [d["delivery_id"] for d in deliveries]
    outcomes = _read_reports(db, "outcome_reports", ids, as_of)
    secondary = _read_reports(db, "secondary_reports", ids, as_of, ("metric",))
    comparisons = _read_reports(db, "ab_tests", ids, as_of)
    segments = _read_reports(
        db, "video_segment_metrics", ids, as_of,
        ("segment_start_ms", "segment_end_ms"),
    )
    signed = "latest signed seven-day reconciliation" in question.casefold()

    for row in deliveries:
        delivery = dict(row)
        delivery_id = row["delivery_id"]
        latest = {}
        for report in outcomes.get(delivery_id, []):
            latest.setdefault(report["event"], report)
        qualifying = latest.get(success_event)
        history = [r for r in outcomes.get(delivery_id, []) if r["event"] == success_event]
        definitions = {r["measurement_definition"].strip()
                       for r in history if r["measurement_definition"]}
        # A shared event key can contain differently defined measurements.
        # Retain those records for review instead of selecting by date alone.
        conflict = len(definitions) > 1 or len({r["stage"] for r in history}) > 1
        if signed:
            qualifying = next((r for r in history if (r["measurement_definition"] or "")
                               .casefold().startswith("signed seven-day reconciliation")), None)
            conflict = False
        elif qualifying and (qualifying["measurement_definition"] or "").casefold().startswith(
            "signed review replacing the cumulative snapshot."
        ):
            conflict = False
        delivery["outcome_reports"] = list(latest.values())
        delivery["qualifying_report"] = (
            qualifying if qualifying and qualifying["stage"] == "outcome" and not conflict
            else None
        )
        delivery["qualifying_report_conflict"] = history if conflict else []
        delivery["secondary_reports"] = secondary.get(delivery_id, [])
        delivery["comparison_arms"] = comparisons.get(delivery_id, [])
        delivery["video_segments"] = segments.get(delivery_id, [])
        yield delivery


def _metric_status(delivery_count, report, field):
    if not delivery_count:
        return "unavailable", "No delivery was available at the cutoff."
    if delivery_count > 1:
        return "unavailable", "Multiple deliveries require a cohort pooling rule."
    if report is None:
        return "unavailable", "No compatible report was available at the cutoff."
    if report[field] is not None and "partial export" in (report.get("measurement_definition") or "").casefold():
        return "partial_window", "The report explicitly describes a partial export."
    if report[field] is not None:
        return "confirmed", None
    if report["settles_on"]:
        return "pending", "Awaiting a published settlement."
    return "unavailable", "The report provides no measured value."


def _primary_metric(objective, success_event, deliveries):
    delivery = deliveries[0] if len(deliveries) == 1 else {}
    report = delivery.get("qualifying_report")
    conflict = delivery.get("qualifying_report_conflict", [])
    spend = delivery.get("spend_usd")
    count = report["count"] if report else None
    status, reason = _metric_status(len(deliveries), report, "count")
    value = None
    unit = {"cost_per_outcome": "USD", "max_confirmed_outcomes": "count", "net_value": "USD"}.get(objective)
    if unit is None:
        status, reason = "unavailable", f"Unsupported primary objective: {objective}."
    elif conflict:
        status, reason = "unavailable", "The event has conflicting measurement definitions."
    elif objective == "net_value" and status == "confirmed":
        status, reason = "unavailable", "Unit contribution is required to calculate net value."
    elif status in {"confirmed", "partial_window"}:
        if objective == "max_confirmed_outcomes":
            value = count
        elif count == 0:
            status, reason = "unavailable", "Cost per outcome has a zero denominator."
        else:
            value = spend / count

    return {
        "name": objective,
        "value": value,
        "unit": unit,
        "status": status,
        "reason": reason,
        "operands": {"spend_usd": spend, "qualifying_count": count, "event": success_event},
        "source_ids": [
            *(d["delivery_id"] for d in deliveries),
            *(r["report_id"] for r in (conflict or ([report] if report else []))),
        ],
    }


def _secondary_metric(metric, operator, limit, deliveries):
    delivery = deliveries[0] if len(deliveries) == 1 else {}
    report = next((r for r in delivery.get("secondary_reports", []) if r["metric"] == metric), None)
    status, reason = _metric_status(len(deliveries), report, "numerator")
    numerator = report["numerator"] if report else None
    denominator = report["denominator"] if report else None
    value = meets_limit = None
    if status == "confirmed":
        if denominator:
            value = 100 * numerator / denominator
            meets_limit = LIMIT_OPERATORS[operator](100 * numerator, limit * denominator)
        else:
            status, reason = "unavailable", "The secondary metric has a zero denominator."
    return {
        "name": metric,
        "value": value,
        "unit": "percent",
        "status": status,
        "reason": reason,
        "operator": operator,
        "limit": float(limit),
        "meets_limit": meets_limit,
        "operands": {
            "numerator": numerator,
            "denominator": denominator,
            "window_days": report["window_days"] if report else None,
        },
        "source_ids": [report["report_id"]] if report else [],
    }


def _option(ad, scope, deliveries, ad_limit, request, limit):
    is_peer = ad["ad_source"] == "peer"
    eligible = not is_peer and scope["eligible"] == 1
    if is_peer:
        eligibility_reason = "Peer ad. The catalog marks this as benchmark evidence."
    else:
        eligibility_reason = f"case_scopes.eligible={scope['eligible']} for this exact scope_id."
    scope_cap = scope["max_spend_usd"]
    ad_cap = ad_limit["max_spend_usd"] if ad_limit else None
    cap = min((amount for amount in (scope_cap, ad_cap) if amount is not None), default=None)
    cap_sources = [scope["scope_id"]]
    if ad_limit:
        cap_sources.append(ad_limit["limit_id"])
    source_ids = {ad["ad_id"], *cap_sources}
    for delivery in deliveries:
        source_ids.add(delivery["delivery_id"])
        if delivery["qualifying_report"]:
            source_ids.add(delivery["qualifying_report"]["report_id"])
        for field in ("outcome_reports", "secondary_reports", "qualifying_report_conflict"):
            source_ids.update(report["report_id"] for report in delivery[field])
        source_ids.update(arm["comparison_id"] for arm in delivery["comparison_arms"])
        source_ids.update(segment["segment_report_id"] for segment in delivery["video_segments"])
    return {
        "ad": ad,
        "scope": scope,
        "eligibility": {
            "eligible": eligible,
            "reason": eligibility_reason,
            "source_ids": [ad["ad_id"], scope["scope_id"]],
        },
        "caps": {
            "scope_max_spend_usd": scope_cap,
            "ad_max_spend_usd": ad_cap,
            "max_spend_usd": cap,
            "remaining_capacity": ad_limit["remaining_capacity"] if ad_limit else None,
            "ad_limit": ad_limit,
            "source_ids": cap_sources,
        },
        "delivery_ids": [delivery["delivery_id"] for delivery in deliveries],
        "deliveries": deliveries,
        "primary": _primary_metric(request["objective"], request["success_event"], deliveries),
        "secondary": _secondary_metric(
            request["secondary_metric"], request["secondary_operator"], limit, deliveries
        ),
        "source_ids": sorted(source_ids),
    }


def retrieve_evidence(
    request: Mapping[str, str | int | float], *, dataset_dir: str | Path = DEFAULT_DATASET
) -> dict:
    """Return case evidence available on the request's ISO-date cutoff.

    Computes cost_per_outcome, max_confirmed_outcomes, and reported secondary
    percentages for single-delivery options. The request's success_event
    selects the outcome report and the campaign brief supplies its definition.
    Conflicting definitions and multi-delivery options retain individual
    records for review. The scope cap is shared by all ads in that scope.
    A missing monetary cap is None. Remaining capacity is in reported units.
    This layer does not infer partial windows, forecast, or calculate net value.
    """
    dataset = Path(dataset_dir)
    params = {
        "case_id": request["case_id"],
        "campaign_id": request["campaign_id"],
        "as_of": date.fromisoformat(str(request["as_of"])).isoformat(),
    }
    if request["secondary_operator"] not in LIMIT_OPERATORS:
        raise ValueError(f"Unsupported secondary operator: {request['secondary_operator']}")
    limit = Decimal(str(request["secondary_limit_pct"]))
    if not limit.is_finite() or not 0 <= limit <= 100:
        raise ValueError("Secondary limit must be a percentage between 0 and 100.")
    brief = _read_brief(dataset, params["campaign_id"])

    with closing(sqlite3.connect(":memory:", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for name in DATABASES:
            uri = (dataset / f"{name}.sqlite").resolve().as_uri() + "?mode=ro"
            db.execute(f"ATTACH DATABASE ? AS db_{name}", (uri,))

        deliveries = db.execute(DELIVERIES_SQL, params).fetchall()
        by_option = defaultdict(list)
        for delivery in _delivery_evidence(
            db, deliveries, params["as_of"], request["success_event"], request.get("question", "")
        ):
            by_option[(delivery["scope_id"], delivery["ad_id"])].append(delivery)

        limits = {}
        for row in db.execute(LIMITS_SQL, params):
            limits.setdefault((row["scope_id"], row["ad_id"]), dict(row))

        options = []
        for scope_id, ad_id in sorted(by_option.keys() | limits.keys()):
            scope = dict(db.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (scope_id,)).fetchone())
            ad = dict(db.execute("SELECT * FROM ads WHERE ad_id = ?", (ad_id,)).fetchone())
            key = (scope_id, ad_id)
            options.append(_option(ad, scope, by_option[key], limits.get(key), request, limit))

    return {
        **params,
        "decision_deadline": request.get("decision_deadline"),
        "budget_usd": float(request["budget_usd"]),
        "success_event": request["success_event"],
        "brief": brief,
        "options": options,
    }
