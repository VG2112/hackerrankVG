"""Database connection and query helpers."""
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
import json


DATA_DIR = Path(__file__).parent.parent.parent / "dataset"


@dataclass
class Scope:
    scope_id: str
    case_id: str
    country: str
    region: Optional[str]
    audience: str
    platform: str
    channel: str
    device: Optional[str]
    os: Optional[str]
    language: Optional[str]
    age_band: Optional[str]
    eligible: int
    max_spend_usd: float


@dataclass
class Delivery:
    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: Optional[int]
    video_starts: Optional[int]
    spend_usd: float
    ad_id: str


@dataclass
class OutcomeReport:
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: Optional[int]
    reported_on: str
    settles_on: Optional[str]
    measurement_definition: Optional[str]


@dataclass
class SecondaryReport:
    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int]
    denominator: Optional[int]
    window_days: int
    reported_on: str
    settles_on: Optional[str]


@dataclass
class ABTest:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


@dataclass
class VideoSegment:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: Optional[int]
    reported_on: str


@dataclass
class AdLimit:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Optional[float]
    remaining_capacity: Optional[int]
    effective_on: str
    reported_on: str
    reason: str


@dataclass
class Ad:
    ad_id: str
    campaign_id: str
    ad_copy: Optional[str]
    cta: Optional[str]
    media_path: str
    ad_source: str
    brand: str


def get_db_connection(db_name: str) -> sqlite3.Connection:
    """Get a database connection with row factory."""
    conn = sqlite3.connect(DATA_DIR / db_name)
    conn.row_factory = sqlite3.Row
    return conn


def get_scopes_for_case(case_id: str) -> List[Scope]:
    """Get all scopes for a given case_id."""
    conn = get_db_connection("case_scopes.sqlite")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM case_scopes WHERE case_id = ?",
        (case_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [Scope(**dict(row)) for row in rows]


def get_eligible_scopes_for_case(case_id: str) -> List[Scope]:
    """Get eligible scopes with spend capacity for a given case_id."""
    conn = get_db_connection("case_scopes.sqlite")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM case_scopes WHERE case_id = ? AND eligible = 1 AND max_spend_usd > 0",
        (case_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [Scope(**dict(row)) for row in rows]


def get_deliveries_for_scopes(scope_ids: List[str]) -> List[Delivery]:
    """Get all deliveries for given scope IDs."""
    if not scope_ids:
        return []
    conn = get_db_connection("delivery_report.sqlite")
    cursor = conn.cursor()
    placeholders = ",".join("?" * len(scope_ids))
    cursor.execute(
        f"SELECT * FROM delivery_report WHERE scope_id IN ({placeholders})",
        scope_ids
    )
    rows = cursor.fetchall()
    conn.close()
    return [Delivery(**dict(row)) for row in rows]


def get_deliveries_for_scope(scope_id: str) -> List[Delivery]:
    """Get all deliveries for a given scope ID."""
    conn = get_db_connection("delivery_report.sqlite")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM delivery_report WHERE scope_id = ?",
        (scope_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [Delivery(**dict(row)) for row in rows]


def get_outcome_reports_for_deliveries(delivery_ids: List[str], as_of: str) -> List[OutcomeReport]:
    """Get outcome reports for deliveries, filtered by as_of cutoff."""
    if not delivery_ids:
        return []
    conn = get_db_connection("outcome_reports.sqlite")
    cursor = conn.cursor()
    placeholders = ",".join("?" * len(delivery_ids))
    # Include reports where reported_on <= as_of (confirmed) or settles_on <= as_of (pending but will settle)
    cursor.execute(
        f"""
        SELECT * FROM outcome_reports
        WHERE delivery_id IN ({placeholders})
        AND (reported_on <= ? OR (settles_on IS NOT NULL AND settles_on <= ?))
        """,
        delivery_ids + [as_of, as_of]
    )
    rows = cursor.fetchall()
    conn.close()
    return [OutcomeReport(**dict(row)) for row in rows]


def get_secondary_reports_for_deliveries(delivery_ids: List[str], as_of: str) -> List[SecondaryReport]:
    """Get secondary reports for deliveries, filtered by as_of cutoff."""
    if not delivery_ids:
        return []
    conn = get_db_connection("secondary_reports.sqlite")
    cursor = conn.cursor()
    placeholders = ",".join("?" * len(delivery_ids))
    cursor.execute(
        f"""
        SELECT * FROM secondary_reports
        WHERE delivery_id IN ({placeholders})
        AND (reported_on <= ? OR (settles_on IS NOT NULL AND settles_on <= ?))
        """,
        delivery_ids + [as_of, as_of]
    )
    rows = cursor.fetchall()
    conn.close()
    return [SecondaryReport(**dict(row)) for row in rows]


def get_ab_tests_for_deliveries(delivery_ids: List[str], as_of: str) -> List[ABTest]:
    """Get A/B tests for deliveries, filtered by as_of cutoff (reported_on <= as_of)."""
    if not delivery_ids:
        return []
    conn = get_db_connection("ab_tests.sqlite")
    cursor = conn.cursor()
    placeholders = ",".join("?" * len(delivery_ids))
    cursor.execute(
        f"""
        SELECT * FROM ab_tests
        WHERE delivery_id IN ({placeholders})
        AND reported_on <= ?
        """,
        delivery_ids + [as_of]
    )
    rows = cursor.fetchall()
    conn.close()
    return [ABTest(**dict(row)) for row in rows]


def get_ab_tests_for_case(case_id: str, as_of: str) -> List[ABTest]:
    """Get all A/B tests relevant to a case via its scopes' deliveries."""
    scopes = get_scopes_for_case(case_id)
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_for_scopes(scope_ids)
    delivery_ids = [d.delivery_id for d in deliveries]
    return get_ab_tests_for_deliveries(delivery_ids, as_of)


def get_video_segments_for_deliveries(delivery_ids: List[str]) -> List[VideoSegment]:
    """Get video segment metrics for deliveries."""
    if not delivery_ids:
        return []
    conn = get_db_connection("video_segment_metrics.sqlite")
    cursor = conn.cursor()
    placeholders = ",".join("?" * len(delivery_ids))
    cursor.execute(
        f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders})",
        delivery_ids
    )
    rows = cursor.fetchall()
    conn.close()
    return [VideoSegment(**dict(row)) for row in rows]


def get_ad_limits_for_scope(scope_id: str, as_of: str) -> List[AdLimit]:
    """Get ad limits for a scope, filtered by effective_on <= as_of."""
    conn = get_db_connection("ad_limits.sqlite")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM ad_limits WHERE scope_id = ? AND effective_on <= ?",
        (scope_id, as_of)
    )
    rows = cursor.fetchall()
    conn.close()
    return [AdLimit(**dict(row)) for row in rows]


def get_ads_for_campaign(campaign_id: str) -> List[Ad]:
    """Get all ads for a campaign."""
    conn = get_db_connection("ads.sqlite")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads WHERE campaign_id = ?",
        (campaign_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [Ad(**dict(row)) for row in rows]


def get_ad_by_id(ad_id: str) -> Optional[Ad]:
    """Get a single ad by ID."""
    conn = get_db_connection("ads.sqlite")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads WHERE ad_id = ?",
        (ad_id,)
    )
    row = cursor.fetchone()
    conn.close()
    if row:
        return Ad(**dict(row))
    return None


def get_campaign_brief(campaign_id: str) -> str:
    """Read the campaign brief markdown file."""
    brief_path = DATA_DIR / "campaign_briefs" / f"{campaign_id}.md"
    if brief_path.exists():
        return brief_path.read_text(encoding="utf-8")
    return ""


def get_all_case_ids() -> List[str]:
    """Get all case IDs from marketing_requests.csv."""
    import csv
    requests_path = DATA_DIR / "marketing_requests.csv"
    case_ids = []
    with open(requests_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            case_ids.append(row["case_id"])
    return case_ids


def get_case_request(case_id: str) -> Optional[Dict[str, Any]]:
    """Get a single marketing request by case_id from either main or sample file.
    Prioritizes main file (500 cases) over sample file (37 cases).
    """
    import csv

    # Try main file first (the 500 scored cases)
    requests_path = DATA_DIR / "marketing_requests.csv"
    with open(requests_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["case_id"] == case_id:
                return dict(row)

    # Try sample file (the 37 sample cases with worked plans)
    sample_path = DATA_DIR / "sample_marketing_requests.csv"
    with open(sample_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["case_id"] == case_id:
                return dict(row)

    return None