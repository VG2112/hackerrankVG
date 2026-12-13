"""Deterministic interpretation of the question text.

The structured request columns carry most of the contract.  These helpers add
the request-specific rules that are only stated in prose: indivisible blocks,
minimum confirmed evidence, signed contribution terms, shared caps, fixed
booking menus, and the explicitly authorised worst-case audit bound.
"""
from __future__ import annotations

import math
import re
from datetime import date
from typing import Any, Iterable

WORD_NUMBERS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\u2013", "-").replace("\u2014", "-")).strip()


def meets(value: float | None, operator: str, limit: float | None, tolerance: float = 1e-9) -> bool | None:
    if value is None or limit is None:
        return None
    if operator == "<=":
        return value <= limit + tolerance
    if operator == "<":
        return value < limit - tolerance
    if operator == ">=":
        return value >= limit - tolerance
    if operator == ">":
        return value > limit + tolerance
    if operator in ("=", "=="):
        return abs(value - limit) <= tolerance
    return None


def ratio_pct(numerator: int | float | None, denominator: int | float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return 100.0 * float(numerator) / float(denominator)


def parse_int(value: str) -> int | None:
    value = (value or "").strip().lower()
    if value.isdigit():
        return int(value)
    return WORD_NUMBERS.get(value)


def min_confirmed_outcomes(question: str) -> int | None:
    match = re.search(r"at least\s+(\d+)\s+confirmed\s+outcomes", question, re.I)
    return int(match.group(1)) if match else None


def contribution_terms(question: str) -> dict[str, float]:
    """Per-ad signed contribution stated in the question, when present."""
    text = normalize(question)
    terms: dict[str, float] = {}
    # "$22 per qualifying unit for ad_09 and $25 for ad_11"
    for match in re.finditer(
        r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per\s+qualifying\s+(?:unit|order)\s*)?for\s+(ad_[0-9]+)",
        text,
        re.I,
    ):
        terms[match.group(2)] = float(match.group(1))
    return terms


def contribution_from_reason(reason: str) -> float | None:
    match = re.search(r"contribution\s+is\s+\$([0-9]+(?:\.[0-9]+)?)", reason or "", re.I)
    return float(match.group(1)) if match else None


def audit_bound(question: str, limit_pct: float) -> dict[str, Any] | None:
    """Parse a fixed-denominator worst-case audit description.

    The supplied audit rows are pending; the question explicitly authorises a
    bound built from adjudicated and unresolved checkouts.  The bound is never
    relabelled as a confirmed observation.
    """
    text = normalize(question)
    if "worst-case" not in text.lower() or "unresolved" not in text.lower():
        return None
    cohort_match = re.search(r"(?:fixed\s+)?(\d+)[- ]checkout\s+cohort", text, re.I)
    adjudicated_match = re.search(
        r"(\d+)\s+have\s+been\s+adjudicated(?:\s+and\s+([a-z0-9]+)\s+are\s+unresolved)?",
        text,
        re.I,
    )
    known_match = re.search(r"records?\s+(\d+)\s+misroutes?", text, re.I)
    if not cohort_match or not adjudicated_match:
        return None
    cohort = int(cohort_match.group(1))
    adjudicated = int(adjudicated_match.group(1))
    unresolved = parse_int(adjudicated_match.group(2) or "") if adjudicated_match.group(2) else None
    if unresolved is None:
        unresolved = max(cohort - adjudicated, 0)
    known = int(known_match.group(1)) if known_match else 0
    denominator = cohort
    best = ratio_pct(known, denominator)
    worst = ratio_pct(known + unresolved, denominator)
    tolerated = math.floor((limit_pct * denominator) / 100.0 + 1e-9) - known
    return {
        "cohort": cohort,
        "adjudicated": adjudicated,
        "unresolved": unresolved,
        "known_misroutes": known,
        "denominator": denominator,
        "best_case_pct": round(best, 4) if best is not None else None,
        "worst_case_pct": round(worst, 4) if worst is not None else None,
        "tolerated_additional_misroutes": max(tolerated, 0),
        "meets_limit": worst is not None and meets(worst, "<=", limit_pct),
    }


def parse_fixed_options(question: str) -> list[dict[str, Any]] | None:
    """Parse the fixed booking menu used by the Starbucks exception cases."""
    text = normalize(question)
    if "fixed booking options" not in text.lower():
        return None
    options: list[dict[str, Any]] = []
    # A standalone option, e.g. "Seattle video: spend $60 on ad_13 in Seattle
    # for 12 qualifying orders from 20 installs with 3 expected uninstalls."
    standalone = re.compile(
        r"(?P<name>[A-Za-z][A-Za-z &'\-]+?):\s*spend\s+\$(?P<spend>[0-9]+(?:\.[0-9]+)?)\s+on\s+"
        r"(?P<ad>ad_[0-9]+)\s+in\s+(?P<market>[A-Za-z .'\-]+?)\s+for\s+(?P<orders>[0-9]+)\s+"
        r"qualifying orders\s+from\s+(?P<installs>[0-9]+)\s+installs\s+with\s+"
        r"(?P<uninstalls>[0-9]+)\s+expected uninstalls",
        re.I,
    )
    for match in standalone.finditer(text):
        name = match.group("name").strip()
        if "bundle" in name.lower():
            continue
        options.append(
            {
                "name": name,
                "components": [
                    {
                        "market": match.group("market").strip(),
                        "ad_id": match.group("ad"),
                        "spend": float(match.group("spend")),
                        "orders": int(match.group("orders")),
                        "installs": int(match.group("installs")),
                        "uninstalls": int(match.group("uninstalls")),
                    }
                ],
            }
        )

    bundle_head = re.search(
        r"(?:two-market\s+)?bundle\s*:\s*(?P<body>.+?)(?:\.\s+The bundle|\.\s+Buy each option|$)",
        text,
        re.I,
    )
    if bundle_head:
        body = bundle_head.group("body")
        components: list[dict[str, Any]] = []
        for match in re.finditer(
            r"spend\s+\$([0-9]+(?:\.[0-9]+)?)\s+on\s+(ad_[0-9]+)\s+in\s+"
            r"([A-Za-z .'\-]+?)\s+for\s+([0-9]+)\s+qualifying orders",
            body,
            re.I,
        ):
            components.append(
                {
                    "market": match.group(3).strip(),
                    "ad_id": match.group(2),
                    "spend": float(match.group(1)),
                    "orders": int(match.group(4)),
                    "installs": None,
                    "uninstalls": None,
                }
            )
        project = re.search(
            r"projects?\s+([0-9]+)\s+uninstalls?\s+from\s+([0-9]+)\s+([A-Za-z .'\-]+?)\s+installs?\s+"
            r"and\s+([0-9]+)\s+from\s+([0-9]+)\s+([A-Za-z .'\-]+?)\s+installs?",
            text,
            re.I,
        )
        if project:
            uninstall_a, install_a, market_a, uninstall_b, install_b, market_b = project.groups()
            for component in components:
                market = component["market"].lower()
                if market_a.strip().lower().startswith(market) or market in market_a.strip().lower():
                    component["installs"] = int(install_a)
                    component["uninstalls"] = int(uninstall_a)
                elif market_b.strip().lower().startswith(market) or market in market_b.strip().lower():
                    component["installs"] = int(install_b)
                    component["uninstalls"] = int(uninstall_b)
        if components:
            options.append({"name": "Two-market bundle", "components": components})

    return options or None


def per_market_uninstall_cap(question: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)%\s+uninstall\s+cap\s+in\s+every\s+funded\s+market", question, re.I)
    return float(match.group(1)) if match else None


def test_cost(question: str) -> dict[str, Any] | None:
    text = normalize(question)
    per_arm = None
    for pattern in (
        r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:of media\s*)?(?:per|for each|each)\s*arm",
        r"\$([0-9]+(?:\.[0-9]+)?)-per-arm",
    ):
        match = re.search(pattern, text, re.I)
        if match:
            per_arm = float(match.group(1))
            break
    if per_arm is None:
        return None
    fee = 0.0
    fee_match = re.search(r"(?:one[- ]time\s+)?fee(?:\s+of)?\s+\$([0-9]+(?:\.[0-9]+)?)", text, re.I)
    if fee_match:
        fee = float(fee_match.group(1))
    estimated = round(2 * per_arm + fee, 2)
    deadline_match = re.search(
        r"(?:by|before)\s+(?:the\s+)?([A-Z][a-z]+\s+\d{1,2}(?:,\s*\d{4})?|\d{4}-\d{2}-\d{2})",
        text,
    )
    return {
        "per_arm_usd": per_arm,
        "fee_usd": fee,
        "estimated_cost_usd": estimated,
        "deadline_text": deadline_match.group(1) if deadline_match else None,
    }


def days_between(start: str, end: str) -> int | None:
    try:
        return (date.fromisoformat(end) - date.fromisoformat(start)).days
    except (ValueError, TypeError):
        return None


def looks_like_block(question: str, ad_limit_reasons: Iterable[str] = ()) -> bool:
    text = normalize(question).lower()
    patterns = (
        "no partial",
        "at most one complete block",
        "book at most one complete block",
        "one complete block",
        "full-budget alternatives",
        "reservations are full-budget alternatives",
        "signed indivisible booking",
        "signed booking",
        "one more $",
        "fixed media bookings",
        "fixed reservations",
        "one paid media reservation",
        "reserved one",
        "one texas placement block",
        "one california fold8 switcher booking",
        "one activation block",
        "placement block",
    )
    if " block" in text and ("one more" in text or "no partial" in text):
        return True
    if any(pattern in text for pattern in patterns):
        # Avoid treating ordinary "two delivery blocks" creative reviews as
        # indivisible bookings.
        if "delivery blocks" in text and "no partial" not in text:
            return False
        return True
    reason_text = " ".join(str(r or "").lower() for r in ad_limit_reasons)
    return "indivisible" in reason_text or "full $" in reason_text or "reservation only" in reason_text


def needs_test(question: str) -> bool:
    text = normalize(question).lower()
    patterns = (
        "propose a test",
        "propose an a/b",
        "propose a future",
        "design a test",
        "design a comparison",
        "recommend a test",
        "recommend a single opening edit",
        "what a/b test",
        "draft a controlled test",
        "write a testable sentence",
        "sketch the two-arm",
        "give a clean comparison",
        "specify any rerun",
        "recommend a follow-up test",
        "what would you test",
        "what to test next",
        "test next",
        "recommend an a/b",
    )
    return any(pattern in text for pattern in patterns)


def needs_new_creative(question: str) -> bool:
    text = normalize(question).lower()
    return any(
        pattern in text
        for pattern in (
            "new creative",
            "new still-image",
            "new image",
            "brief for one new",
            "what should a small-fleet owner see",
            "give the client a brief",
            "designer",
        )
    )


def wants_live_mode_zero(question: str) -> bool:
    text = normalize(question).lower()
    return "live-mode" in text or "live_mode" in text
