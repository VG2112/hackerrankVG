"""Read the explicit financial and scheduling terms used by the planner."""

from datetime import date, timedelta
from decimal import Decimal
import re


MONEY = r"\$([0-9]+(?:\.[0-9]{1,2})?)"
MONTHS = (
    "January February March April May June July August September October November December"
).split()
MONTH_DAY = rf"({'|'.join(MONTHS)}) (\d{{1,2}})"


def decimal(value):
    return Decimal(str(value))


def cents(value):
    """Floor available funds and ceilings to whole cents."""
    return int(decimal(value) * 100)


def usd(amount):
    return amount / 100


def request_terms(question, as_of):
    minimum = re.search(r"Require at least (\d+) confirmed outcomes", question, re.I)
    members = re.search(r"The shared cap covers (ad_\d+) and (ad_\d+) together", question, re.I)
    dates = re.findall(r"shared cap published and effective on (\d{4}-\d\d-\d\d) (?:is|was) "
                       + MONEY, question, re.I)
    cap = max(((day, cents(value)) for day, value in dates if day <= as_of), default=None)
    finance = re.search(r"contribution terms published and effective on (\d{4}-\d\d-\d\d) are "
                        r"(.+?)(?=\.\s|$)",
                        question, re.I)
    unit_values = {}
    if finance and finance[1] <= as_of:
        unit_values = {ad: decimal(value) for value, ad in re.findall(
            MONEY + r" per qualifying unit for (ad_\d+)", finance[2], re.I
        )}
    fixed_count = bool(re.search(r"Book at most one complete block", question, re.I))
    fixed_net = "reservations are full-budget alternatives" in question.casefold()
    stated_block = re.search(r"one more " + MONEY + r" block", question, re.I)
    return {
        "minimum": int(minimum[1]) if minimum else None,
        "members": set(members.groups()) if members else set(),
        "shared_cap": cap,
        "unit_values": unit_values,
        "finance_terms_date": finance[1] if finance and unit_values else None,
        "fixed_count": fixed_count,
        "fixed_net": fixed_net,
        "stated_block": cents(stated_block[1]) if stated_block else None,
    }


def audit_bounds(question):
    cohort = re.search(r"fixed (\d+)-checkout cohort: (\d+) have been adjudicated", question, re.I)
    counted = re.search(r"handoff records (\d+) misroutes? among the (\d+) adjudicated", question, re.I)
    if not (cohort and counted and "can add at most one misroute" in question
            and "denominator stays" in question and "worst-case rate" in question):
        return None
    total, reviewed = map(int, cohort.groups())
    count, recorded_reviewed = map(int, counted.groups())
    if 0 <= count <= reviewed <= total and total > 0 and reviewed == recorded_reviewed:
        return total, reviewed, count
    return None


def _month_day(match, year):
    return date(year, [m.lower() for m in MONTHS].index(match[1].lower()) + 1, int(match[2]))


def _slot_options(quote, source_id, question, balance, as_of):
    year = date.fromisoformat(as_of).year
    deadline_match = re.search(MONTH_DAY, question, re.I)
    start_match = re.search(r"Start " + MONTH_DAY, quote, re.I)
    lag = re.search(r"allow (one|two|three|\d+) (?:more )?days after delivery", quote, re.I)
    sources = [source_id]
    if not all((deadline_match, start_match, lag)):
        return {"status": "unavailable", "reason": "The approved slot dates are incomplete.", "source_ids": sources}
    start, deadline = _month_day(start_match, year), _month_day(deadline_match, year)
    lag_days = {"one": 1, "two": 2, "three": 3}.get(lag[1].lower())
    lag_days = int(lag[1]) if lag_days is None else lag_days
    options = []
    for label, cost, clause in re.findall(
        r"([A-Z][a-z]+) costs " + MONEY + r" total, ([^.]+)", quote
    ):
        required = re.search(r"needs (\d+)(?: assigned users)? per arm", clause)
        daily = re.search(r"(?:delivers|can deliver) (\d+) per arm per day", clause)
        capacity = re.search(r"has (\d+) (?:available per arm|approved unique users per arm)", clause)
        if not all((required, daily, capacity)) or int(daily[1]) <= 0:
            continue
        minimum, per_day, available = int(required[1]), int(daily[1]), int(capacity[1])
        days = -(-minimum // per_day)
        result = start + timedelta(days=days + lag_days)
        options.append({
            "slot": label, "estimated_cost_usd": usd(cents(cost)), "fits_budget": cents(cost) <= balance,
            "recipients_per_arm": minimum, "available_recipients_per_arm": available,
            "fits_audience": minimum <= available, "delivery_days": days, "reporting_days": lag_days,
            "result_deadline": deadline.isoformat(), "earliest_result_if_enrolled": result.isoformat(),
            "result_on": result.isoformat() if minimum <= available else None,
            "fits_deadline": minimum <= available and result <= deadline,
        })
    if len(options) < 2:
        return {"status": "unavailable", "reason": "The mutually exclusive quotes could not all be parsed.",
                "source_ids": sources}
    feasible = [o for o in options if o["fits_budget"] and o["fits_deadline"] and o["fits_audience"]]
    selected = max(feasible, key=lambda o: o["recipients_per_arm"], default=None)
    common = {"source_ids": sources, "available_for_test_usd": usd(balance), "slot_options": options,
              "selected_slot": selected["slot"] if selected else None, "start": start.isoformat()}
    if selected:
        return common | selected | {"status": "priced"}
    return common | {"status": "unavailable", "reason": "No quoted slot meets both enrollment and deadline."}


def test_feasibility(question, options, balance, as_of):
    # A quote explicitly for a test is separate from the ad limit that carried it.
    quotes = {o["caps"]["ad_limit"]["reason"]: o["caps"]["ad_limit"]["limit_id"]
              for o in options if o["caps"]["ad_limit"]
              and re.search(r"per arm|each arm", o["caps"]["ad_limit"]["reason"], re.I)}
    if len(quotes) > 1:
        return {"status": "unavailable", "reason": "Multiple current test quotes require selection.",
                "source_ids": sorted(quotes.values())}
    quote, source_id = next(iter(quotes.items()), ("", None))
    if "slots are mutually exclusive" in quote.lower():
        return _slot_options(quote, source_id, question, balance, as_of)
    terms = quote or question
    price = re.search(MONEY + r"(?: of media)?(?: for each arm| per arm|-per-arm)", terms, re.I)
    if not price:
        return None
    fee = re.search(r"(?:setup is |one-time )" + MONEY, terms, re.I)
    arm_cents, fee_cents = cents(price[1]), cents(fee[1]) if fee else 0
    cost = 2 * arm_cents + fee_cents
    result = {
        "status": "priced",
        "media_per_arm_usd": usd(arm_cents),
        "arm_count": 2,
        "setup_fee_usd": usd(fee_cents),
        "estimated_cost_usd": usd(cost),
        "available_for_test_usd": usd(balance),
        "fits_budget": cost <= balance,
        "shortfall_usd": usd(max(0, cost - balance)),
        "headroom_usd": usd(max(0, balance - cost)),
        "affordable_media_per_arm_usd": usd(max(0, balance - fee_cents) // 2),
        "source_ids": [source_id] if source_id else [],
    }
    cutoff = date.fromisoformat(as_of)
    deadlines = list(re.finditer(MONTH_DAY, question, re.I))
    starts = re.search(r"(?:test slot is |clearance for the new overlay begins )"
                       rf"(?:{MONTH_DAY}|(\d{{4}}-\d\d-\d\d))", quote, re.I)
    required = re.search(r"(?:book|takes) (\d+) (?:distinct|unique) eligible", quote, re.I)
    available = re.search(r"(\d+) available per arm", quote, re.I)
    per_day = re.search(r"(\d+) (?:assigned per arm per day|per arm each day)", quote, re.I)
    lag = re.search(r"Allow (two|three|one|\d+) days? after delivery", quote, re.I)
    if deadlines:
        deadline = _month_day(deadlines[-1], cutoff.year)
        result.update({"result_deadline": deadline.isoformat(), "fits_deadline": None})
        if all((starts, required, available, per_day, lag)):
            start = date.fromisoformat(starts[3]) if starts[3] else _month_day(starts, cutoff.year)
            required_count, capacity, daily = int(required[1]), int(available[1]), int(per_day[1])
            lag_days = {"one": 1, "two": 2, "three": 3}.get(lag[1].lower())
            lag_days = int(lag[1]) if lag_days is None else lag_days
            flight = (required_count + daily - 1) // daily
            result_date = start + timedelta(days=flight + lag_days)
            fits_audience = required_count <= capacity
            result.update({
                "start": start.isoformat(), "delivery_days": flight, "reporting_days": lag_days,
                "recipients_per_arm": required_count, "available_recipients_per_arm": capacity,
                "result_on": result_date.isoformat() if fits_audience else None,
                "fits_audience": fits_audience, "fits_deadline": fits_audience and result_date <= deadline,
            })
    return result
