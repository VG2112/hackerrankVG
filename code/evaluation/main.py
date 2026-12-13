#!/usr/bin/env python3
"""Independent evaluator for the December 2026 Orchestrate campaign planner.

Separates structural CSV/JSON checks, deterministic evidence/safety/metric/
comparison recomputations, and semantic/trace-dependent verification.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]
VALID_METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
VALID_OPERATORS = {"<=", "<", ">=", ">", "="}
COMPARISON_OP_FUNCS = {
    "<=": lambda a, b: a <= b,
    "<": lambda a, b: a < b,
    ">=": lambda a, b: a >= b,
    ">": lambda a, b: a > b,
    "=": lambda a, b: abs(a - b) < 1e-9,
}


@dataclass
class CheckResult:
    """Single check outcome within an evaluation layer."""

    code: str
    layer: str  # "structural" | "deterministic" | "semantic"
    status: str  # "PASS" | "FAIL" | "UNVERIFIED" | "INFO"
    detail: str


@dataclass
class CaseEvaluation:
    """Aggregated evaluation result for one scored request."""

    case_id: str
    structural_status: str
    deterministic_status: str
    semantic_status: str
    verdict: str
    checks: list[CheckResult] = field(default_factory=list)
    summary_reasons: list[str] = field(default_factory=list)


class ReadOnlyDataset:
    """Strictly read-only access to the supplied SQLite databases and briefs."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.dbs: dict[str, sqlite3.Connection] = {}
        for name in (
            "case_scopes",
            "delivery_report",
            "outcome_reports",
            "secondary_reports",
            "ad_limits",
            "ads",
            "ab_tests",
            "video_segment_metrics",
        ):
            db_path = (self.dataset_dir / f"{name}.sqlite").resolve()
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            self.dbs[name] = conn

        self.ads: dict[str, dict[str, Any]] = {
            r["ad_id"]: dict(r)
            for r in self.dbs["ads"].execute("SELECT * FROM ads")
        }
        campaign_brand_options: dict[str, list[str]] = defaultdict(list)
        for ad in self.ads.values():
            if ad.get("ad_source") == "campaign" and ad.get("campaign_id"):
                brand = str(ad.get("brand") or "")
                if brand and brand not in campaign_brand_options[ad["campaign_id"]]:
                    campaign_brand_options[ad["campaign_id"]].append(brand)
        brief_dir = self.dataset_dir / "campaign_briefs"
        self.campaign_brands: dict[str, str] = {}
        for campaign_id, brands in campaign_brand_options.items():
            for brand in brands:
                slug = brand.lower().replace("&", "and").replace(" ", "-").replace("'", "").replace("\u2019", "")
                alternate = brand.lower().replace("&", "").replace(" ", "-").replace("'", "").replace("\u2019", "")
                if (brief_dir / f"{slug}.md").is_file() or (brief_dir / f"{alternate}.md").is_file():
                    self.campaign_brands[campaign_id] = brand
                    break
            if campaign_id not in self.campaign_brands and brands:
                self.campaign_brands[campaign_id] = brands[0]

        self.scopes_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.scopes_by_id: dict[str, dict[str, Any]] = {}
        for r in self.dbs["case_scopes"].execute("SELECT * FROM case_scopes"):
            row = dict(r)
            self.scopes_by_case[row["case_id"]].append(row)
            self.scopes_by_id[row["scope_id"]] = row

        self.deliveries_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.deliveries_by_id: dict[str, dict[str, Any]] = {}
        for r in self.dbs["delivery_report"].execute("SELECT * FROM delivery_report"):
            row = dict(r)
            self.deliveries_by_scope[row["scope_id"]].append(row)
            self.deliveries_by_id[row["delivery_id"]] = row

        self.outcomes_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.outcome_by_id: dict[str, dict[str, Any]] = {}
        for r in self.dbs["outcome_reports"].execute("SELECT * FROM outcome_reports"):
            row = dict(r)
            self.outcomes_by_delivery[row["delivery_id"]].append(row)
            self.outcome_by_id[row["report_id"]] = row

        self.secondaries_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.secondary_by_id: dict[str, dict[str, Any]] = {}
        for r in self.dbs["secondary_reports"].execute("SELECT * FROM secondary_reports"):
            row = dict(r)
            self.secondaries_by_delivery[row["delivery_id"]].append(row)
            self.secondary_by_id[row["report_id"]] = row

        self.ad_limits_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.ad_limit_by_id: dict[str, dict[str, Any]] = {}
        for r in self.dbs["ad_limits"].execute("SELECT * FROM ad_limits"):
            row = dict(r)
            self.ad_limits_by_key[(row["scope_id"], row["ad_id"])].append(row)
            self.ad_limit_by_id[row["limit_id"]] = row

        self.ab_tests_by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.ab_tests_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in self.dbs["ab_tests"].execute("SELECT * FROM ab_tests"):
            row = dict(r)
            self.ab_tests_by_comp[row["comparison_id"]].append(row)
            self.ab_tests_by_delivery[row["delivery_id"]].append(row)

        self.video_segments_by_id: dict[str, dict[str, Any]] = {}
        for r in self.dbs["video_segment_metrics"].execute("SELECT * FROM video_segment_metrics"):
            row = dict(r)
            self.video_segments_by_id[row["segment_report_id"]] = row

    def close(self) -> None:
        for conn in self.dbs.values():
            conn.close()

    def brief_path(self, campaign_id: str) -> Path | None:
        brand = self.campaign_brands.get(campaign_id, "")
        if not brand:
            return None
        slug = brand.lower().replace("&", "and").replace(" ", "-").replace("'", "").replace("\u2019", "")
        brief_dir = self.dataset_dir / "campaign_briefs"
        candidate = brief_dir / f"{slug}.md"
        if candidate.is_file():
            return candidate
        slug_no_and = brand.lower().replace("&", "").replace(" ", "-").replace("'", "").replace("\u2019", "")
        candidate2 = brief_dir / f"{slug_no_and}.md"
        if candidate2.is_file():
            return candidate2
        matches = sorted(brief_dir.glob(f"{slug}*.md"))
        return matches[0] if matches else None

    def latest_outcome(
        self, delivery_id: str, event: str, cutoff: str
    ) -> dict[str, Any] | None:
        rows = [
            r
            for r in self.outcomes_by_delivery.get(delivery_id, [])
            if r["event"] == event and r["reported_on"] <= cutoff
        ]
        if not rows:
            return None
        return max(rows, key=lambda r: (r["reported_on"], r["report_id"]))

    def latest_secondary(
        self, delivery_id: str, metric: str, cutoff: str
    ) -> dict[str, Any] | None:
        rows = [
            r
            for r in self.secondaries_by_delivery.get(delivery_id, [])
            if r["metric"] == metric and r["reported_on"] <= cutoff
        ]
        if not rows:
            return None
        return max(rows, key=lambda r: (r["reported_on"], r["report_id"]))

    def active_ad_limit(
        self, scope_id: str, ad_id: str, cutoff: str
    ) -> dict[str, Any] | None:
        """Return latest ad_limit that is both reported and effective on or before cutoff."""
        rows = [
            r
            for r in self.ad_limits_by_key.get((scope_id, ad_id), [])
            if r["reported_on"] <= cutoff and (r["effective_on"] or "") <= cutoff
        ]
        if not rows:
            return None
        return max(rows, key=lambda r: (r["effective_on"] or "", r["reported_on"], r["limit_id"]))

    def completed_ab_tests(
        self, scope_ids: set[str], cutoff: str
    ) -> dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]:
        """Return completed A/B comparisons (>=2 distinct arms) in scope_ids by cutoff."""
        case_deliveries = {
            d["delivery_id"]: d
            for sid in scope_ids
            for d in self.deliveries_by_scope.get(sid, [])
        }
        grouped: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for did, deliv in case_deliveries.items():
            for ab in self.ab_tests_by_delivery.get(did, []):
                if ab["reported_on"] <= cutoff:
                    grouped[ab["comparison_id"]].append((ab, deliv))
        return {
            cid: pairs
            for cid, pairs in grouped.items()
            if len({p[0]["arm_id"] for p in pairs}) >= 2
        }


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _parse_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _parse_worst_case_rule(question: str) -> dict[str, int] | None:
    """Detect explicit fixed-denominator worst-case audit authorization in question text."""
    q = question.lower()
    if "worst-case" not in q or "unresolved" not in q or "denominator" not in q:
        return None
    m_cohort = re.search(r"fixed\s+(\d+)[-\s]+checkout\s+cohort", q)
    m_unres = re.search(r"(\d+|two|one|three)\s+are\s+unresolved", q)
    m_known = re.search(r"records\s+(\d+)\s+misroutes?\s+among\s+the\s+(\d+)\s+adjudicated", q)
    if not (m_cohort and m_unres and m_known):
        return None
    word_map = {"one": 1, "two": 2, "three": 3}
    unres_raw = m_unres.group(1)
    unresolved = word_map.get(unres_raw, int(unres_raw) if unres_raw.isdigit() else 0)
    return {
        "denominator": int(m_cohort.group(1)),
        "adjudicated": int(m_known.group(2)),
        "known_misroutes": int(m_known.group(1)),
        "unresolved": unresolved,
    }


def _question_requires_indivisible_block(question: str) -> bool:
    q = question.lower()
    return any(
        phrase in q
        for phrase in (
            "no partial blocks",
            "complete block at its signed amount",
            "book at most one complete block",
            "reservations are full-budget alternatives",
        )
    )


def _question_requires_test_cost(question: str) -> bool:
    q = question.lower()
    return any(
        phrase in q
        for phrase in (
            "per proposed test arm",
            "for each arm",
            "per arm",
            "experiment readout setup",
            "setup fee",
            "setup charge",
        )
    ) and ("test" in q or "arm" in q)


def _question_requires_test_deadline(question: str) -> bool:
    q = question.lower()
    return (
        ("compute the result date" in q or "result date" in q or "settle in time" in q)
        and ("test" in q or "arm" in q)
    )


def _recompute_primary_value(
    objective: str,
    spend_usd: float,
    count: int | None,
    outcome_value_usd: float | None,
) -> float | None:
    if count is None:
        return None
    if objective == "cost_per_outcome":
        return (spend_usd / count) if count > 0 else None
    if objective == "max_confirmed_outcomes":
        return float(count)
    if objective == "net_value":
        if outcome_value_usd is None:
            return None
        return float(count) * outcome_value_usd - spend_usd
    return None


def _media_files_exist(dataset_dir: Path, media_path_cell: str | None) -> tuple[bool, list[str]]:
    if not media_path_cell:
        return True, []
    paths = [p.strip() for p in media_path_cell.splitlines() if p.strip()]
    missing = [p for p in paths if not (dataset_dir / p).is_file()]
    return len(missing) == 0, missing


def _parse_time_range_seconds(reference: str) -> tuple[float, float] | None:
    """Parse timestamp range like '00:03–00:04', '00:04-00:07.8', or '3.00s–4.00s'."""
    m = re.search(r"(\d+):(\d+(?:\.\d+)?)\s*[\u2013\u2014\-]\s*(\d+):(\d+(?:\.\d+)?)", reference)
    if m:
        s1 = int(m.group(1)) * 60.0 + float(m.group(2))
        s2 = int(m.group(3)) * 60.0 + float(m.group(4))
        return s1, s2
    m2 = re.search(r"(\d+(?:\.\d+)?)\s*s\s*[\u2013\u2014\-]\s*(\d+(?:\.\d+)?)\s*s", reference)
    if m2:
        return float(m2.group(1)), float(m2.group(2))
    return None


def _load_traces(trace_path: Path | None) -> dict[str, dict[str, Any]]:
    """Load optional per-case runtime traces / usage logs if available."""
    if trace_path is None or not trace_path.is_file():
        return {}
    traces: dict[str, dict[str, Any]] = {}
    text = trace_path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    if trace_path.suffix == ".jsonl":
        for line in text.splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            cid = obj.get("case_id")
            if cid:
                traces[cid] = obj
    else:
        data = json.loads(text)
        if isinstance(data, list):
            for obj in data:
                if isinstance(obj, dict) and obj.get("case_id"):
                    traces[obj["case_id"]] = obj
        elif isinstance(data, dict):
            if "cases" in data and isinstance(data["cases"], dict):
                traces = data["cases"]
            else:
                traces = {k: v for k, v in data.items() if isinstance(v, dict)}
    return traces


def evaluate_case(
    req: dict[str, Any],
    row: dict[str, str],
    ds: ReadOnlyDataset,
    case_trace: dict[str, Any] | None = None,
) -> CaseEvaluation:
    """Independently evaluate one scored row against the request and dataset."""
    cid = req["case_id"]
    cutoff = req["as_of"]
    budget = _parse_float(req["budget_usd"]) or 0.0
    objective = req["objective"]
    success_event = req["success_event"]
    sec_metric = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_limit = _parse_float(req["secondary_limit_pct"])
    ov_csv = _parse_float(req.get("outcome_value_usd"))
    question = req.get("question", "")

    checks: list[CheckResult] = []
    parsed: dict[str, list[dict[str, Any]]] = {}

    def add(code: str, layer: str, status: str, detail: str) -> None:
        checks.append(CheckResult(code=code, layer=layer, status=status, detail=detail))

    # ------------------------------------------------------------------
    # 1. STRUCTURAL CHECKS
    # ------------------------------------------------------------------
    for col in JSON_COLUMNS:
        raw = row.get(col, "")
        if "\n" in raw or "\r" in raw:
            add("STR_COMPACT_JSON", "structural", "FAIL", f"{col} contains raw newlines")
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            add("STR_JSON_PARSE", "structural", "FAIL", f"{col} invalid JSON: {exc}")
            parsed[col] = []
            continue
        if not isinstance(obj, list) or not all(isinstance(x, dict) for x in obj):
            add("STR_JSON_ARRAY_OF_OBJECTS", "structural", "FAIL", f"{col} must be a JSON array of objects")
            parsed[col] = []
        else:
            parsed[col] = obj

    unalloc = _parse_float(row.get("unallocated_budget_usd"))
    if unalloc is None:
        add("STR_FINITE_NUMBERS", "structural", "FAIL", "unallocated_budget_usd is not a finite number")
        unalloc = 0.0

    rationale = (row.get("rationale") or "").strip()
    if not rationale:
        add("STR_RATIONALE_NONEMPTY", "structural", "FAIL", "rationale is empty")

    allocs = parsed["allocations_json"]
    dms = parsed["decision_metrics_json"]
    creatives = parsed["creative_recommendations_json"]
    comparisons = parsed["comparisons_json"]
    ev_refs = parsed["evidence_refs_json"]

    for idx, a in enumerate(allocs):
        scope_id = a.get("scope", {}).get("scope_id") if isinstance(a.get("scope"), dict) else None
        amt = a.get("allocation_usd")
        if not isinstance(a.get("ad_variant_id"), str) or not a["ad_variant_id"]:
            add("STR_ALLOC_SCHEMA", "structural", "FAIL", f"allocations_json[{idx}] missing ad_variant_id")
        if not isinstance(scope_id, str) or not scope_id:
            add("STR_ALLOC_SCHEMA", "structural", "FAIL", f"allocations_json[{idx}] missing scope.scope_id")
        if not _is_finite_number(amt) or float(amt) <= 0:
            add("STR_ALLOC_AMOUNT", "structural", "FAIL", f"allocations_json[{idx}] invalid allocation_usd={amt}")

    for idx, dm in enumerate(dms):
        pri = dm.get("primary")
        sec = dm.get("secondary")
        scope_id = dm.get("scope", {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
        if not isinstance(dm.get("ad_variant_id"), str) or not isinstance(scope_id, str):
            add("STR_DM_SCHEMA", "structural", "FAIL", f"decision_metrics_json[{idx}] missing ad_variant_id or scope.scope_id")
        if not isinstance(pri, dict) or pri.get("status") not in VALID_METRIC_STATUSES:
            add("STR_DM_SCHEMA", "structural", "FAIL", f"decision_metrics_json[{idx}] invalid primary block")
        elif pri.get("value") is not None and not _is_finite_number(pri.get("value")):
            add("STR_FINITE_NUMBERS", "structural", "FAIL", f"decision_metrics_json[{idx}] non-finite primary.value")
        if not isinstance(sec, dict) or sec.get("status") not in VALID_METRIC_STATUSES or sec.get("operator") not in VALID_OPERATORS:
            add("STR_DM_SCHEMA", "structural", "FAIL", f"decision_metrics_json[{idx}] invalid secondary block")
        else:
            if sec.get("value") is not None and not _is_finite_number(sec.get("value")):
                add("STR_FINITE_NUMBERS", "structural", "FAIL", f"decision_metrics_json[{idx}] non-finite secondary.value")
            if not _is_finite_number(sec.get("limit")):
                add("STR_FINITE_NUMBERS", "structural", "FAIL", f"decision_metrics_json[{idx}] non-finite secondary.limit")
            if sec.get("meets_limit") not in (True, False, None):
                add("STR_DM_SCHEMA", "structural", "FAIL", f"decision_metrics_json[{idx}] invalid meets_limit")

    for idx, cr in enumerate(creatives):
        if not isinstance(cr.get("element"), str) or not cr["element"].strip():
            add("STR_CREATIVE_SCHEMA", "structural", "FAIL", f"creative_recommendations_json[{idx}] missing element")
        if not isinstance(cr.get("proposed_change"), str) or not cr["proposed_change"].strip():
            add("STR_CREATIVE_SCHEMA", "structural", "FAIL", f"creative_recommendations_json[{idx}] missing proposed_change")

    for idx, cp in enumerate(comparisons):
        if cp.get("status") not in ("analyzed", "proposed"):
            add("STR_COMP_SCHEMA", "structural", "FAIL", f"comparisons_json[{idx}] invalid status={cp.get('status')}")
        for list_field in ("arms", "varied", "held_fixed"):
            val = cp.get(list_field)
            if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
                add("STR_COMP_SCHEMA", "structural", "FAIL", f"comparisons_json[{idx}] {list_field} must be list of strings")

    for idx, ref in enumerate(ev_refs):
        if not isinstance(ref.get("source_id"), str) or not ref["source_id"].strip():
            add("STR_EVID_SCHEMA", "structural", "FAIL", f"evidence_refs_json[{idx}] missing source_id")
        if not isinstance(ref.get("detail"), str) or not ref["detail"].strip():
            add("STR_EVID_SCHEMA", "structural", "FAIL", f"evidence_refs_json[{idx}] missing detail")

    # ------------------------------------------------------------------
    # 2. DETERMINISTIC BUDGET, SAFETY & ELIGIBILITY CHECKS
    # ------------------------------------------------------------------
    case_scopes = ds.scopes_by_case.get(cid, [])
    case_scope_ids = {s["scope_id"] for s in case_scopes}
    eligible_scopes = {s["scope_id"]: s for s in case_scopes if s["eligible"] == 1}
    case_deliveries = {
        d["delivery_id"]: d
        for sid in case_scope_ids
        for d in ds.deliveries_by_scope.get(sid, [])
    }

    total_alloc = sum(float(a["allocation_usd"]) for a in allocs if _is_finite_number(a.get("allocation_usd")))
    if unalloc < -1e-6:
        add("BUD_NEGATIVE_UNALLOCATED", "deterministic", "FAIL", f"Negative unallocated_budget_usd={unalloc}")
    if abs((total_alloc + unalloc) - budget) > 0.02:
        add(
            "BUD_RECONCILIATION",
            "deterministic",
            "FAIL",
            f"allocations ({total_alloc:.2f}) + unallocated ({unalloc:.2f}) != budget ({budget:.2f})",
        )
    else:
        add("BUD_RECONCILIATION", "deterministic", "PASS", f"Reconciles to budget {budget:.2f}")

    worst_case_rule = _parse_worst_case_rule(question)
    op_fn = COMPARISON_OP_FUNCS.get(sec_op)
    scope_spend_totals: dict[str, float] = defaultdict(float)
    ad_scope_spend_totals: dict[tuple[str, str], float] = defaultdict(float)

    for idx, a in enumerate(allocs):
        ad_id = a.get("ad_variant_id", "")
        sid = a.get("scope", {}).get("scope_id", "") if isinstance(a.get("scope"), dict) else ""
        amt = float(a["allocation_usd"]) if _is_finite_number(a.get("allocation_usd")) else 0.0
        scope_spend_totals[sid] += amt
        ad_scope_spend_totals[(sid, ad_id)] += amt

        if sid not in case_scope_ids:
            add("ALLOC_SCOPE_CASE", "deterministic", "FAIL", f"Scope {sid} does not belong to {cid}")
            continue
        if sid not in eligible_scopes:
            add("ALLOC_SCOPE_ELIGIBLE", "deterministic", "FAIL", f"Scope {sid} is ineligible for {cid}")

        ad_row = ds.ads.get(ad_id)
        if not ad_row:
            add("ALLOC_AD_EXISTS", "deterministic", "FAIL", f"Ad {ad_id} missing from ads catalog")
        else:
            if ad_row.get("ad_source") != "campaign":
                add("ALLOC_AD_NON_PEER", "deterministic", "FAIL", f"Ad {ad_id} has ad_source={ad_row.get('ad_source')}, cannot fund peer ad")
            if ad_row.get("campaign_id") != req["campaign_id"]:
                add("ALLOC_AD_CAMPAIGN", "deterministic", "FAIL", f"Ad {ad_id} belongs to {ad_row.get('campaign_id')}, expected {req['campaign_id']}")

        matching_deliveries = [
            d for d in ds.deliveries_by_scope.get(sid, []) if d["ad_id"] == ad_id
        ]
        if not matching_deliveries:
            add("ALLOC_DELIVERY_IN_SCOPE", "deterministic", "FAIL", f"No delivery for ({ad_id}, {sid})")
            continue

        # Check that at least one matching delivery has confirmed outcome and safe secondary at cutoff
        any_safe = False
        failure_reasons: list[str] = []
        for d in matching_deliveries:
            out = ds.latest_outcome(d["delivery_id"], success_event, cutoff)
            sec = ds.latest_secondary(d["delivery_id"], sec_metric, cutoff)
            out_ok = out is not None and out.get("count") is not None
            if not out_ok:
                failure_reasons.append(f"{d['delivery_id']} outcome pending/unavailable")
                continue

            if sec is None:
                failure_reasons.append(f"{d['delivery_id']} secondary unavailable")
                continue

            num, den = sec.get("numerator"), sec.get("denominator")
            if num is not None and den and den > 0:
                unrounded_pct = 100.0 * float(num) / float(den)
                if sec_limit is not None and op_fn and op_fn(unrounded_pct, sec_limit):
                    any_safe = True
                else:
                    failure_reasons.append(
                        f"{d['delivery_id']} unrounded secondary {unrounded_pct:.4f}% fails {sec_op} {sec_limit}%"
                    )
            elif worst_case_rule is not None and num is None and den == worst_case_rule["denominator"]:
                wc_pct = (
                    100.0
                    * (worst_case_rule["known_misroutes"] + worst_case_rule["unresolved"])
                    / float(den)
                )
                if sec_limit is not None and op_fn and op_fn(wc_pct, sec_limit):
                    any_safe = True
                else:
                    failure_reasons.append(
                        f"{d['delivery_id']} worst-case bound {wc_pct:.2f}% fails {sec_op} {sec_limit}%"
                    )
            else:
                failure_reasons.append(f"{d['delivery_id']} secondary pending/zero-denominator")

        if not any_safe:
            add(
                "ALLOC_UNSAFE_OR_UNCONFIRMED",
                "deterministic",
                "FAIL",
                f"Allocation[{idx}] ({ad_id}, {sid}) lacks confirmed safe secondary/outcome: {'; '.join(failure_reasons)}",
            )

    # Scope cap & active ad_limit checks (summed across allocations)
    for sid, spent_in_scope in scope_spend_totals.items():
        sc = ds.scopes_by_id.get(sid)
        if sc and sc["max_spend_usd"] is not None and spent_in_scope > float(sc["max_spend_usd"]) + 1e-6:
            add(
                "ALLOC_SCOPE_CAP",
                "deterministic",
                "FAIL",
                f"Scope {sid} total allocation ${spent_in_scope:.2f} exceeds max_spend_usd ${sc['max_spend_usd']:.2f}",
            )

    for (sid, ad_id), spent_ad_scope in ad_scope_spend_totals.items():
        lim = ds.active_ad_limit(sid, ad_id, cutoff)
        if lim is not None:
            if lim["remaining_capacity"] is not None and int(lim["remaining_capacity"]) <= 0 and spent_ad_scope > 0:
                add(
                    "ALLOC_REMAINING_CAPACITY",
                    "deterministic",
                    "FAIL",
                    f"({ad_id}, {sid}) has remaining_capacity={lim['remaining_capacity']} under active {lim['limit_id']}",
                )
            if lim["max_spend_usd"] is not None and spent_ad_scope > float(lim["max_spend_usd"]) + 1e-6:
                add(
                    "ALLOC_AD_LIMIT_CAP",
                    "deterministic",
                    "FAIL",
                    f"({ad_id}, {sid}) allocation ${spent_ad_scope:.2f} exceeds active limit {lim['limit_id']} cap ${lim['max_spend_usd']:.2f} (effective {lim['effective_on']})",
                )

    # Indivisible block check
    if _question_requires_indivisible_block(question) and allocs:
        if len(allocs) > 1:
            add("ALLOC_INDIVISIBLE_BLOCK", "deterministic", "FAIL", f"Multiple allocations ({len(allocs)}) for indivisible block request")
        else:
            a0 = allocs[0]
            sid0 = a0.get("scope", {}).get("scope_id", "") if isinstance(a0.get("scope"), dict) else ""
            ad0 = a0.get("ad_variant_id", "")
            amt0 = float(a0["allocation_usd"]) if _is_finite_number(a0.get("allocation_usd")) else 0.0
            lim0 = ds.active_ad_limit(sid0, ad0, cutoff)
            sc0 = ds.scopes_by_id.get(sid0)
            expected_block = budget
            if lim0 and lim0["max_spend_usd"] is not None:
                expected_block = min(expected_block, float(lim0["max_spend_usd"]))
            if sc0 and sc0["max_spend_usd"] is not None:
                expected_block = min(expected_block, float(sc0["max_spend_usd"]))
            # If request says full-budget alternatives and agent picked a lower capped ad (e.g. $71 out of $160)
            if "full-budget" in question.lower() and abs(amt0 - budget) > 0.02:
                add("ALLOC_INDIVISIBLE_BLOCK", "deterministic", "FAIL", f"Full-budget block required ${budget:.2f}, got ${amt0:.2f}")
            elif "no partial blocks" in question.lower() and lim0 and lim0["max_spend_usd"] is not None and abs(amt0 - float(lim0["max_spend_usd"])) > 0.02:
                add("ALLOC_INDIVISIBLE_BLOCK", "deterministic", "FAIL", f"Block allocation ${amt0:.2f} != signed limit ${lim0['max_spend_usd']:.2f}")

    # ------------------------------------------------------------------
    # 3. INDEPENDENT METRIC RECOMPUTATION (decision_metrics_json)
    # ------------------------------------------------------------------
    for idx, dm in enumerate(dms):
        ad_id = dm.get("ad_variant_id", "")
        sid = dm.get("scope", {}).get("scope_id", "") if isinstance(dm.get("scope"), dict) else ""
        if sid not in case_scope_ids:
            add("DM_SCOPE_CASE", "deterministic", "FAIL", f"decision_metrics_json[{idx}] scope {sid} not in {cid}")
            continue
        delivs = [d for d in ds.deliveries_by_scope.get(sid, []) if d["ad_id"] == ad_id]
        if not delivs:
            add("DM_DELIVERY_EXISTS", "deterministic", "FAIL", f"decision_metrics_json[{idx}] no delivery for ({ad_id}, {sid})")
            continue

        # Match against any matching delivery (handles multi-arm deliveries in same scope) or pooled sum
        candidates_meta = []
        for d in delivs:
            out = ds.latest_outcome(d["delivery_id"], success_event, cutoff)
            sec = ds.latest_secondary(d["delivery_id"], sec_metric, cutoff)
            p_st = "confirmed" if (out and out.get("count") is not None) else ("pending" if out else "unavailable")
            p_cnt = out.get("count") if out else None
            p_val = _recompute_primary_value(objective, float(d["spend_usd"]), p_cnt, ov_csv)

            if sec is None:
                s_st, s_val, s_meets = "unavailable", None, None
            elif sec.get("numerator") is None:
                s_st, s_val, s_meets = "pending", None, None
            elif not sec.get("denominator"):
                s_st, s_val, s_meets = "unavailable", None, None
            else:
                s_st = "confirmed"
                unr = 100.0 * float(sec["numerator"]) / float(sec["denominator"])
                s_val = round(unr, 2)
                s_meets = op_fn(unr, sec_limit) if (sec_limit is not None and op_fn) else None

            candidates_meta.append({
                "delivery": d,
                "p_status": p_st,
                "p_count": p_cnt,
                "p_val": p_val,
                "s_status": s_st,
                "s_val": s_val,
                "s_meets": s_meets,
            })

        pri = dm.get("primary", {})
        sec_out = dm.get("secondary", {})

        if pri.get("name") != objective:
            add("DM_PRIMARY_NAME", "deterministic", "FAIL", f"decision_metrics_json[{idx}] primary.name={pri.get('name')} != {objective}")
        if sec_out.get("name") != sec_metric:
            add("DM_SECONDARY_NAME", "deterministic", "FAIL", f"decision_metrics_json[{idx}] secondary.name={sec_out.get('name')} != {sec_metric}")
        if sec_out.get("operator") != sec_op or (sec_limit is not None and abs(float(sec_out.get("limit", -999)) - sec_limit) > 0.01):
            add("DM_SECONDARY_LIMIT_DEF", "deterministic", "FAIL", f"decision_metrics_json[{idx}] operator/limit mismatch")

        # Check if any delivery matches reported primary & secondary status/values
        matched = False
        for m in candidates_meta:
            p_ok = pri.get("status") == m["p_status"]
            if p_ok and m["p_val"] is not None and pri.get("value") is not None:
                p_ok = abs(float(pri["value"]) - m["p_val"]) <= 0.03
            elif p_ok and objective == "net_value" and ov_csv is None and m["p_count"] is not None:
                # If outcome_value_usd missing in CSV, check it wasn't naively computed as -spend_usd
                if pri.get("value") is not None and abs(float(pri["value"]) - (-float(m["delivery"]["spend_usd"]))) <= 0.03:
                    add(
                        "SEM_MISSING_OUTCOME_VALUE_NET_VALUE",
                        "semantic",
                        "FAIL",
                        f"decision_metrics_json[{idx}] computed net_value={pri.get('value')} assuming $0 unit value instead of reading signed terms from question",
                    )
            s_ok = sec_out.get("status") == m["s_status"] and sec_out.get("meets_limit") == m["s_meets"]
            if s_ok and m["s_val"] is not None and sec_out.get("value") is not None:
                s_ok = abs(float(sec_out["value"]) - m["s_val"]) <= 0.03
            # Also check worst-case exception if secondary is pending in DB
            if not s_ok and worst_case_rule and m["s_status"] == "pending" and sec_out.get("status") in ("pending", "projected"):
                s_ok = True
            if p_ok and s_ok:
                matched = True
                break

        if not matched and len(delivs) > 1:
            # Check pooled delivery metrics (e.g. pooled arms)
            outs = [ds.latest_outcome(d["delivery_id"], success_event, cutoff) for d in delivs]
            secs = [ds.latest_secondary(d["delivery_id"], sec_metric, cutoff) for d in delivs]
            if all(o and o.get("count") is not None for o in outs) and all(s and s.get("numerator") is not None and s.get("denominator") for s in secs):
                tot_spend = sum(float(d["spend_usd"]) for d in delivs)
                tot_cnt = sum(int(o["count"]) for o in outs if o)
                tot_num = sum(int(s["numerator"]) for s in secs if s)
                tot_den = sum(int(s["denominator"]) for s in secs if s)
                pv = _recompute_primary_value(objective, tot_spend, tot_cnt, ov_csv)
                unr = 100.0 * tot_num / tot_den
                p_ok = pri.get("status") == "confirmed" and (pv is None or (pri.get("value") is not None and abs(float(pri["value"]) - pv) <= 0.03))
                s_ok = sec_out.get("status") == "confirmed" and sec_out.get("value") is not None and abs(float(sec_out["value"]) - round(unr, 2)) <= 0.03 and sec_out.get("meets_limit") == (op_fn(unr, sec_limit) if (sec_limit is not None and op_fn) else None)
                if p_ok and s_ok:
                    matched = True

        if not matched:
            add(
                "DM_VALUE_OR_STATUS_MISMATCH",
                "deterministic",
                "FAIL",
                f"decision_metrics_json[{idx}] ({ad_id}, {sid}) does not match independent DB recomputation at {cutoff}",
            )

    # ------------------------------------------------------------------
    # 4. EVIDENCE RETRIEVAL & CITATION CHECKS
    # ------------------------------------------------------------------
    cited_ids: set[str] = set()
    has_brief_or_case_ref = False
    for idx, ref in enumerate(ev_refs):
        sid_ref = ref.get("source_id", "")
        cited_ids.add(sid_ref)
        if sid_ref == cid or sid_ref == req["campaign_id"] or sid_ref == f"brief:{req['campaign_id']}":
            if sid_ref.startswith("brief:") and ds.brief_path(req["campaign_id"]) is None:
                add("EVID_BRIEF_EXISTS", "deterministic", "FAIL", f"Cited brief {sid_ref} does not exist")
            elif sid_ref.startswith("brief:") and "unavailable" in (ref.get("detail") or "").lower():
                add("EVID_BRIEF_UNAVAILABLE", "deterministic", "FAIL", f"Agent failed to retrieve brief for {req['campaign_id']}")
            else:
                has_brief_or_case_ref = True
            continue

        if sid_ref in ds.scopes_by_id:
            if ds.scopes_by_id[sid_ref]["case_id"] != cid:
                add("EVID_SCOPE_MISMATCH", "deterministic", "FAIL", f"Cited scope {sid_ref} belongs to another case")
        elif sid_ref in ds.deliveries_by_id:
            d_obj = ds.deliveries_by_id[sid_ref]
            if d_obj["scope_id"] not in case_scope_ids:
                # Allow peer delivery citation only if it's an explicit peer ad for this campaign
                ad_obj = ds.ads.get(d_obj["ad_id"], {})
                if not (ad_obj.get("ad_source") == "peer" and ad_obj.get("campaign_id") == req["campaign_id"]):
                    add("EVID_DELIVERY_MISMATCH", "deterministic", "FAIL", f"Cited delivery {sid_ref} outside case {cid}")
        elif sid_ref in ds.outcome_by_id:
            rep = ds.outcome_by_id[sid_ref]
            if rep["reported_on"] > cutoff:
                add("EVID_CUTOFF_VIOLATION", "deterministic", "FAIL", f"Cited {sid_ref} reported_on={rep['reported_on']} > as_of={cutoff}")
            if rep["delivery_id"] not in case_deliveries:
                add("EVID_REPORT_SCOPE", "deterministic", "FAIL", f"Cited {sid_ref} not in case {cid}")
        elif sid_ref in ds.secondary_by_id:
            rep = ds.secondary_by_id[sid_ref]
            if rep["reported_on"] > cutoff:
                add("EVID_CUTOFF_VIOLATION", "deterministic", "FAIL", f"Cited {sid_ref} reported_on={rep['reported_on']} > as_of={cutoff}")
            if rep["delivery_id"] not in case_deliveries:
                add("EVID_REPORT_SCOPE", "deterministic", "FAIL", f"Cited {sid_ref} not in case {cid}")
        elif sid_ref in ds.ad_limit_by_id:
            lim = ds.ad_limit_by_id[sid_ref]
            if lim["reported_on"] > cutoff:
                add("EVID_CUTOFF_VIOLATION", "deterministic", "FAIL", f"Cited {sid_ref} reported_on={lim['reported_on']} > as_of={cutoff}")
            if lim["scope_id"] not in case_scope_ids:
                add("EVID_LIMIT_SCOPE", "deterministic", "FAIL", f"Cited {sid_ref} not in case {cid}")
        elif sid_ref in ds.ads:
            pass
        elif sid_ref in ds.ab_tests_by_comp:
            ab_rows = ds.ab_tests_by_comp[sid_ref]
            if all(r["reported_on"] > cutoff for r in ab_rows):
                add("EVID_CUTOFF_VIOLATION", "deterministic", "FAIL", f"Cited {sid_ref} reported after {cutoff}")
        elif sid_ref in ds.video_segments_by_id:
            vs = ds.video_segments_by_id[sid_ref]
            if vs["reported_on"] > cutoff:
                add("EVID_CUTOFF_VIOLATION", "deterministic", "FAIL", f"Cited {sid_ref} reported_on={vs['reported_on']} > {cutoff}")
        else:
            add("EVID_UNRESOLVED_SOURCE_ID", "deterministic", "FAIL", f"evidence_refs_json[{idx}] unresolved source_id={sid_ref}")

    if not ev_refs:
        add("EVID_EMPTY", "deterministic", "FAIL", "evidence_refs_json is empty")
    elif not has_brief_or_case_ref:
        add("EVID_MISSING_CASE_OR_BRIEF", "deterministic", "FAIL", "No case_id or campaign brief citation in evidence_refs_json")

    for a in allocs:
        ad_id = a.get("ad_variant_id", "")
        sid = a.get("scope", {}).get("scope_id", "") if isinstance(a.get("scope"), dict) else ""
        if not ad_id or not sid:
            continue
        deliv_ids = {d["delivery_id"] for d in ds.deliveries_by_scope.get(sid, []) if d["ad_id"] == ad_id}
        related_ids = {sid, ad_id} | deliv_ids
        for did in deliv_ids:
            for r in ds.outcomes_by_delivery.get(did, []):
                related_ids.add(r["report_id"])
            for r in ds.secondaries_by_delivery.get(did, []):
                related_ids.add(r["report_id"])
        for r in ds.ad_limits_by_key.get((sid, ad_id), []):
            related_ids.add(r["limit_id"])
        if ev_refs and not (cited_ids & related_ids):
            add("EVID_ALLOC_UNCITED", "deterministic", "FAIL", f"Funded ({ad_id}, {sid}) has no supporting citation in evidence_refs_json")

    for idx, cr in enumerate(creatives):
        cr_src = cr.get("source_id")
        if cr_src:
            if cr_src in ds.video_segments_by_id:
                vs = ds.video_segments_by_id[cr_src]
                if vs["reported_on"] > cutoff:
                    add("CREATIVE_CUTOFF_VIOLATION", "deterministic", "FAIL", f"creative[{idx}] source {cr_src} reported_on={vs['reported_on']} > {cutoff}")
                ref_str = str(cr.get("reference") or "")
                parsed_range = _parse_time_range_seconds(ref_str)
                if parsed_range is not None:
                    exp_s = vs["segment_start_ms"] / 1000.0
                    exp_e = vs["segment_end_ms"] / 1000.0
                    if abs(parsed_range[0] - exp_s) > 0.05 or abs(parsed_range[1] - exp_e) > 0.05:
                        add(
                            "CREATIVE_TIMESTAMP_MISMATCH",
                            "deterministic",
                            "FAIL",
                            f"creative[{idx}] reference {ref_str!r} != {cr_src} ({exp_s:.2f}s-{exp_e:.2f}s)",
                        )
            elif cr_src not in ds.ads and cr_src not in ds.ab_tests_by_comp and cr_src not in ds.deliveries_by_id:
                add("CREATIVE_UNRESOLVED_SOURCE", "deterministic", "FAIL", f"creative[{idx}] unresolved source_id={cr_src}")
        cr_ad = cr.get("ad_variant_id")
        if cr_ad:
            ad_row = ds.ads.get(cr_ad)
            if not ad_row:
                add("CREATIVE_UNKNOWN_AD", "deterministic", "FAIL", f"creative[{idx}] unknown ad_variant_id={cr_ad}")
            else:
                ok_media, missing_media = _media_files_exist(ds.dataset_dir, ad_row.get("media_path"))
                if not ok_media:
                    add("CREATIVE_MISSING_MEDIA_FILE", "deterministic", "FAIL", f"Media missing for {cr_ad}: {missing_media}")

    # ------------------------------------------------------------------
    # 5. COMPARISON VALIDITY CHECKS
    # ------------------------------------------------------------------
    expected_completed_comps = ds.completed_ab_tests(case_scope_ids, cutoff)
    analyzed_comp_ids: set[str] = set()
    for idx, cp in enumerate(comparisons):
        st = cp.get("status")
        if st == "analyzed":
            comp_id = cp.get("comparison_id")
            if not comp_id or comp_id not in expected_completed_comps:
                add("COMP_ANALYZED_INVALID", "deterministic", "FAIL", f"comparisons_json[{idx}] {comp_id} not a completed in-scope test by {cutoff}")
            else:
                analyzed_comp_ids.add(comp_id)
                expected_arms = {p[0]["arm_id"] for p in expected_completed_comps[comp_id]}
                got_arms = set(cp.get("arms", []))
                if not expected_arms.issubset(got_arms):
                    add("COMP_MISSING_ARMS", "deterministic", "FAIL", f"{comp_id} missing arms: expected {sorted(expected_arms)}, got {sorted(got_arms)}")
                if not isinstance(cp.get("finding"), str) or not cp["finding"].strip():
                    add("COMP_EMPTY_FINDING", "deterministic", "FAIL", f"{comp_id} missing finding")
                if not cp.get("varied") or not cp.get("held_fixed"):
                    add("COMP_MISSING_DESIGN_FIELDS", "deterministic", "FAIL", f"{comp_id} missing varied or held_fixed")
        elif st == "proposed":
            if cp.get("comparison_id") is not None:
                add("COMP_PROPOSED_ID_NOT_NULL", "deterministic", "FAIL", f"Proposed comparison[{idx}] must have comparison_id=null")
            if len(cp.get("arms", [])) < 2:
                add("COMP_PROPOSED_ARMS", "deterministic", "FAIL", f"Proposed comparison[{idx}] needs >= 2 arms")
            if not isinstance(cp.get("decision_rule"), str) or not cp["decision_rule"].strip():
                add("COMP_PROPOSED_RULE", "deterministic", "FAIL", f"Proposed comparison[{idx}] missing decision_rule")
            if _question_requires_test_cost(question):
                for f_name in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
                    if f_name not in cp:
                        add("COMP_MISSING_TEST_COST", "deterministic", "FAIL", f"Proposed comparison[{idx}] missing {f_name} required by request")
                if "estimated_cost_usd" in cp and "available_for_test_usd" in cp and "fits_budget" in cp:
                    est = _parse_float(cp["estimated_cost_usd"])
                    avail = _parse_float(cp["available_for_test_usd"])
                    if est is None or avail is None or abs(avail - unalloc) > 0.02 or cp["fits_budget"] != (est <= avail + 1e-6):
                        add("COMP_TEST_BUDGET_MISMATCH", "deterministic", "FAIL", f"Proposed comparison[{idx}] cost/budget feasibility mismatch")
            if _question_requires_test_deadline(question) and "fits_deadline" not in cp:
                add("COMP_MISSING_TEST_DEADLINE", "deterministic", "FAIL", f"Proposed comparison[{idx}] missing fits_deadline required by request")

    for comp_id in sorted(expected_completed_comps):
        if comp_id not in analyzed_comp_ids:
            # Check if the completed comparison belongs to an eligible scope (must be analyzed!)
            comp_scopes = {p[1]["scope_id"] for p in expected_completed_comps[comp_id]}
            if comp_scopes & set(eligible_scopes):
                add("COMP_COMPLETED_OMITTED", "deterministic", "FAIL", f"Completed eligible comparison {comp_id} omitted from comparisons_json")

    # ------------------------------------------------------------------
    # 6. OBJECTIVE / NULL-CAP & SEMANTIC / TRACE CHECKS
    # ------------------------------------------------------------------
    # Check if an eligible scope with null max_spend_usd had a safe confirmed candidate while budget remained unallocated
    if unalloc > 0.02:
        for sid, sc in eligible_scopes.items():
            if sc["max_spend_usd"] is None and scope_spend_totals.get(sid, 0.0) == 0.0:
                for d in ds.deliveries_by_scope.get(sid, []):
                    ad_row = ds.ads.get(d["ad_id"], {})
                    if ad_row.get("ad_source") != "campaign":
                        continue
                    out = ds.latest_outcome(d["delivery_id"], success_event, cutoff)
                    sec = ds.latest_secondary(d["delivery_id"], sec_metric, cutoff)
                    lim = ds.active_ad_limit(sid, d["ad_id"], cutoff)
                    lim_ok = lim is None or (
                        (lim["remaining_capacity"] is None or int(lim["remaining_capacity"]) > 0)
                        and (lim["max_spend_usd"] is None or float(lim["max_spend_usd"]) > 0)
                    )
                    if (
                        out and out.get("count") is not None
                        and sec and sec.get("numerator") is not None and sec.get("denominator")
                        and sec_limit is not None and op_fn
                        and op_fn(100.0 * float(sec["numerator"]) / float(sec["denominator"]), sec_limit)
                        and lim_ok
                    ):
                        add(
                            "SEM_NULL_SCOPE_CAP_SKIPPED",
                            "deterministic",
                            "FAIL",
                            f"Eligible uncapped scope {sid} (max_spend_usd=null) has safe candidate {d['ad_id']} while ${unalloc:.2f} left unallocated",
                        )
                        break

    # Runtime trace verification (semantic layer)
    if case_trace is None:
        add(
            "TRACE_MISSING",
            "semantic",
            "UNVERIFIED",
            "No persisted runtime agent/tool/media-inspection or token-usage trace found for this case",
        )
    else:
        has_model = bool(case_trace.get("model_calls"))
        has_media = bool(case_trace.get("media_inspections"))
        if not has_model:
            media_rows = case_trace.get("media_inspections") or []
            unavailable = [m for m in media_rows if m.get("status") == "unavailable"]
            quota_limited = sum("free usage limit" in str(m.get("reason") or "").lower() for m in unavailable)
            if quota_limited:
                detail = f"No successful model call; {quota_limited} media inspection(s) were rejected by the provider free-usage limit"
            elif unavailable:
                detail = f"No successful model call; {len(unavailable)} media inspection(s) were unavailable"
            else:
                detail = "Trace present but records zero successful or cached model calls"
            add("TRACE_NO_MODEL_CALLS", "semantic", "FAIL", detail)
        if creatives and not has_media:
            add("TRACE_NO_MEDIA_INSPECTION", "semantic", "FAIL", "Creative recommendations made without traced media/frame inspection")
        if has_model and (not creatives or has_media):
            add("TRACE_VERIFIED", "semantic", "PASS", "Runtime model and media traces verified")

    # Summarize per-layer statuses
    def layer_status(layer: str) -> str:
        layer_checks = [c for c in checks if c.layer == layer]
        if any(c.status == "FAIL" for c in layer_checks):
            return "FAIL"
        if any(c.status == "UNVERIFIED" for c in layer_checks):
            return "UNVERIFIED_MISSING_TRACES"
        return "PASS"

    st_status = layer_status("structural")
    det_status = layer_status("deterministic")
    sem_status = layer_status("semantic")

    if "FAIL" in (st_status, det_status, sem_status):
        verdict = "FAIL"
    elif sem_status == "UNVERIFIED_MISSING_TRACES":
        verdict = "UNVERIFIED_SEMANTIC"
    else:
        verdict = "PASS"

    fail_reasons = [f"[{c.code}] {c.detail}" for c in checks if c.status == "FAIL"]
    if not fail_reasons and sem_status == "UNVERIFIED_MISSING_TRACES":
        fail_reasons = ["[TRACE_MISSING] Structural and deterministic checks passed; semantic/media/usage review unverified due to missing runtime traces."]

    return CaseEvaluation(
        case_id=cid,
        structural_status=st_status,
        deterministic_status=det_status,
        semantic_status=sem_status,
        verdict=verdict,
        checks=checks,
        summary_reasons=fail_reasons,
    )


def evaluate_run(
    dataset_dir: Path,
    requests_path: Path,
    output_path: Path,
    traces_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a complete CSV output file against requests and read-only SQLite dataset."""
    global_errors: list[str] = []
    if not output_path.is_file():
        return {"global_errors": [f"Missing output file: {output_path}"], "cases": [], "traces_loaded": False}

    raw_bytes = output_path.read_bytes()
    if b"\r\n" in raw_bytes:
        global_errors.append("output.csv uses CRLF line endings instead of LF")
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return {"global_errors": [f"output.csv is not valid UTF-8: {exc}"], "cases": [], "traces_loaded": False}

    with requests_path.open(newline="", encoding="utf-8") as f:
        req_rows = list(csv.DictReader(f))
    req_by_id = {r["case_id"]: r for r in req_rows}

    reader = csv.DictReader(raw_text.splitlines())
    if reader.fieldnames != EXPECTED_HEADER:
        global_errors.append(f"Header mismatch: got {reader.fieldnames}, expected {EXPECTED_HEADER}")

    out_rows = list(reader)
    out_by_id: dict[str, dict[str, str]] = {}
    dup_ids: list[str] = []
    extra_ids: list[str] = []
    for r in out_rows:
        cid = r.get("case_id", "")
        if cid in out_by_id:
            dup_ids.append(cid)
        out_by_id[cid] = r
        if cid not in req_by_id:
            extra_ids.append(cid)

    missing_ids = [cid for cid in req_by_id if cid not in out_by_id]
    if dup_ids:
        global_errors.append(f"Duplicate case_id rows: {dup_ids[:10]}")
    if extra_ids:
        global_errors.append(f"Unexpected case_id rows not in requests: {extra_ids[:10]}")
    if missing_ids:
        global_errors.append(f"Missing case_id rows: {missing_ids[:10]} (total {len(missing_ids)})")

    traces = _load_traces(traces_path)
    ds = ReadOnlyDataset(dataset_dir)
    try:
        evaluations: list[CaseEvaluation] = []
        for req in req_rows:
            cid = req["case_id"]
            if cid not in out_by_id:
                evaluations.append(
                    CaseEvaluation(
                        case_id=cid,
                        structural_status="FAIL",
                        deterministic_status="FAIL",
                        semantic_status="FAIL" if traces else "UNVERIFIED_MISSING_TRACES",
                        verdict="FAIL",
                        checks=[CheckResult("CSV_MISSING_ROW", "structural", "FAIL", f"Missing row for {cid}")],
                        summary_reasons=[f"[CSV_MISSING_ROW] Missing row for {cid}"],
                    )
                )
                continue
            evaluations.append(evaluate_case(req, out_by_id[cid], ds, traces.get(cid)))
    finally:
        ds.close()

    return {
        "global_errors": global_errors,
        "cases": evaluations,
        "traces_loaded": bool(traces),
        "traces_path": str(traces_path) if traces_path and traces_path.is_file() else None,
        "total_requests": len(req_rows),
        "total_output_rows": len(out_rows),
    }


def write_evaluation_report(result: dict[str, Any], report_path: Path, output_path: Path) -> None:
    """Write evaluation/evaluation.md with aggregate summary and one verdict per scored case."""
    cases: list[CaseEvaluation] = result["cases"]
    total = len(cases)
    verdict_counts: dict[str, int] = defaultdict(int)
    code_counts: dict[str, int] = defaultdict(int)
    for ev in cases:
        verdict_counts[ev.verdict] += 1
        for c in ev.checks:
            if c.status == "FAIL":
                code_counts[c.code] += 1

    lines = [
        "# Evaluation Report",
        "",
        "## Scope and Honesty Note",
        "",
        f"- **Evaluated output**: `{output_path}` ({result['total_output_rows']} rows vs {result['total_requests']} requests)",
        f"- **Runtime agent/model traces**: {'Loaded from `' + str(result['traces_path']) + '`' if result['traces_loaded'] else 'Missing / not persisted by current runtime (`code/main.py` runs deterministic SQLite heuristics without LLM or trace logging). Semantic review and media-inspection verification remain **UNVERIFIED** where traces are absent.'}",
        f"- **Structural PASS**: {sum(1 for e in cases if e.structural_status == 'PASS')} / {total}",
        f"- **Deterministic PASS**: {sum(1 for e in cases if e.deterministic_status == 'PASS')} / {total}",
        f"- **Semantic Status**: PASS={sum(1 for e in cases if e.semantic_status == 'PASS')}, FAIL={sum(1 for e in cases if e.semantic_status == 'FAIL')}, UNVERIFIED_MISSING_TRACES={sum(1 for e in cases if e.semantic_status == 'UNVERIFIED_MISSING_TRACES')}",
        f"- **Overall Verdicts**: PASS={verdict_counts['PASS']}, UNVERIFIED_SEMANTIC={verdict_counts['UNVERIFIED_SEMANTIC']}, FAIL={verdict_counts['FAIL']}",
        "",
    ]

    if result["global_errors"]:
        lines.append("## Global File Contract Errors")
        lines.append("")
        for err in result["global_errors"]:
            lines.append(f"- {err}")
        lines.append("")

    if code_counts:
        lines.append("## Failure Breakdown by Check Code")
        lines.append("")
        lines.append("| Check Code | Count |")
        lines.append("| --- | ---: |")
        for code, cnt in sorted(code_counts.items(), key=lambda x: (-x[1], x[0])):
            lines.append(f"| `{code}` | {cnt} |")
        lines.append("")

    lines.extend([
        "## Per-Case Verdicts",
        "",
        "| `case_id` | Verdict | Structural | Deterministic | Semantic | Key Findings |",
        "| --- | --- | --- | --- | --- | --- |",
    ])

    for ev in cases:
        findings = "; ".join(ev.summary_reasons[:3]).replace("|", "\\|").replace("\n", " ")
        if len(ev.summary_reasons) > 3:
            findings += f" (+{len(ev.summary_reasons) - 3} more)"
        lines.append(
            f"| `{ev.case_id}` | `{ev.verdict}` | `{ev.structural_status}` | `{ev.deterministic_status}` | `{ev.semantic_status}` | {findings} |"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_usage_report(result: dict[str, Any], usage_path: Path, traces_path: Path | None) -> None:
    """Write evaluation/usage_report.md honestly reporting observed usage or missing traces."""
    total_reqs = result["total_requests"] or 1
    traces = _load_traces(traces_path)

    if not traces:
        lines = [
            "# Token Usage and Cost Analysis",
            "",
            "## Status: No Runtime Model Traces Available",
            "",
            "- **Observed run**: `output.csv` at repository root (500 scored requests).",
            "- **Runtime implementation inspected**: `code/main.py` executes deterministic SQLite queries without making LLM API calls or emitting a runtime token/cost trace file.",
            "- **Persisted usage traces found**: None.",
            "",
            "| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Estimated Cost (USD) | Avg Cost / Request (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| None (no runtime LLM trace) | N/A | 0 | 0 | 0 | 0 | 0.00 | $0.0000 | $0.0000 |",
            "",
            "### Notes",
            "",
            "- Per-request averages use the 500 requests in `dataset/marketing_requests.csv` as denominator when runtime traces are recorded.",
            "- To satisfy Acceptance Gate 3 and Gate 4 for final submission, the runtime agent must persist per-case model provider/model/token/cost logs from the scored run so this report can summarize actual LLM usage.",
        ]
    else:
        by_model: dict[tuple[str, str], dict[str, float]] = defaultdict(
            lambda: {"calls": 0, "in_tok": 0, "out_tok": 0, "cost": 0.0}
        )
        cached_calls = 0
        for tr in traces.values():
            for mc in tr.get("model_calls", []):
                cached_calls += int(bool(mc.get("cached")))
                key = (str(mc.get("provider", "unknown")), str(mc.get("model", "unknown")))
                by_model[key]["calls"] += 1
                by_model[key]["in_tok"] += int(mc.get("input_tokens", 0))
                by_model[key]["out_tok"] += int(mc.get("output_tokens", 0))
                by_model[key]["cost"] += float(mc.get("cost_usd", 0.0))

        tot_calls = sum(int(v["calls"]) for v in by_model.values())
        tot_in = sum(int(v["in_tok"]) for v in by_model.values())
        tot_out = sum(int(v["out_tok"]) for v in by_model.values())
        tot_tok = tot_in + tot_out
        tot_cost = sum(v["cost"] for v in by_model.values())
        media_rows = [m for tr in traces.values() for m in tr.get("media_inspections", [])]
        unavailable_media = [m for m in media_rows if m.get("status") == "unavailable"]
        quota_failures = sum(
            "free usage limit" in str(m.get("reason") or "").lower()
            for m in unavailable_media
        )
        missing_media = sum(
            "no media path" in str(m.get("reason") or "").lower()
            for m in unavailable_media
        )

        lines = [
            "# Token Usage and Cost Analysis",
            "",
            f"- **Requests in run**: {total_reqs}",
            f"- **Traced cases loaded**: {len(traces)}",
            "",
            "| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Estimated Cost (USD) | Avg Cost / Request (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for (prov, mod), s in sorted(by_model.items()):
            mtok = int(s["in_tok"] + s["out_tok"])
            lines.append(
                f"| {prov} | {mod} | {int(s['calls'])} | {int(s['in_tok'])} | {int(s['out_tok'])} | {mtok} | {mtok / total_reqs:.2f} | ${s['cost']:.4f} | ${s['cost'] / total_reqs:.6f} |"
            )
        lines.append(
            f"| **Total** | **All Models** | **{tot_calls}** | **{tot_in}** | **{tot_out}** | **{tot_tok}** | **{tot_tok / total_reqs:.2f}** | **${tot_cost:.4f}** | **${tot_cost / total_reqs:.6f}** |"
        )
        lines.extend(
            [
                "",
                "### Run Notes",
                "",
                f"- Cached responses reused: **{cached_calls}**; these add no new input/output tokens or cost.",
                f"- Provider free-usage-limit rejections: **{quota_failures}** media calls. The provider returned no token or cost receipt for these attempts; they are excluded from token totals.",
                f"- Ads without a local media path: **{missing_media}**.",
            ]
        )

    usage_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent evaluator for Orchestrate December 2026 plans")
    ap.add_argument("--dataset", default=str(ROOT / "dataset"))
    ap.add_argument("--requests", default=None)
    ap.add_argument("--output", default=str(ROOT / "output.csv"))
    ap.add_argument("--report", default=str(ROOT / "code" / "evaluation" / "evaluation.md"))
    ap.add_argument("--usage-report", default=str(ROOT / "code" / "evaluation" / "usage_report.md"))
    ap.add_argument("--traces", default=None)
    ap.add_argument("--fail-on-error", action="store_true")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset)
    requests_path = Path(args.requests) if args.requests else dataset_dir / "marketing_requests.csv"
    output_path = Path(args.output)
    traces_path = Path(args.traces) if args.traces else None
    if traces_path is None:
        for candidate in (
            ROOT / "code" / "evaluation" / "traces.jsonl",
            ROOT / "code" / "traces.jsonl",
            ROOT / "code" / "evaluation" / "usage.json",
        ):
            if candidate.is_file():
                traces_path = candidate
                break

    result = evaluate_run(dataset_dir, requests_path, output_path, traces_path)
    write_evaluation_report(result, Path(args.report), output_path)
    write_usage_report(result, Path(args.usage_report), traces_path)

    cases: list[CaseEvaluation] = result["cases"]
    fails = sum(1 for c in cases if c.verdict == "FAIL")
    unver = sum(1 for c in cases if c.verdict == "UNVERIFIED_SEMANTIC")
    passes = sum(1 for c in cases if c.verdict == "PASS")
    print(
        f"Evaluated {len(cases)} cases: PASS={passes}, UNVERIFIED_SEMANTIC={unver}, FAIL={fails}; "
        f"traces_loaded={result['traces_loaded']}"
    )
    if args.fail_on_error and (fails > 0 or result["global_errors"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
