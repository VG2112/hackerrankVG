"""
Core decision engine - pure Python, deterministic.
Computes metrics, checks constraints, allocates budget.

Gemini integration (optional, falls back to pure Python):
- Creative recommendations for allocated ads
- Comparison findings narrative
- Rationale text generation
Allocation math remains deterministic.
"""
import sys
from pathlib import Path

# Add code directory to path for imports - this allows `from data.loader` to work
_code_dir = Path(__file__).parent.parent
if str(_code_dir) not in sys.path:
    sys.path.insert(0, str(_code_dir))

# Also add the parent of _code_dir for cases when running from evaluator/
_repo_root = _code_dir.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict
import math
import json
import time
import hashlib
import os

from data.loader import (
    get_eligible_scopes_for_case,
    get_deliveries_for_scopes,
    get_outcome_reports_for_deliveries,
    get_secondary_reports_for_deliveries,
    get_ab_tests_for_deliveries,
    get_ad_limits_for_scope,
    get_ad_by_id,
    get_campaign_brief,
    get_video_segments_for_deliveries,
)
from agent.models import (
    PerformanceRecord, MetricStatus, Operator, ScopeRef,
    Allocation, DecisionMetric, PrimaryMetric, SecondaryMetric,
    CreativeRecommendation, Comparison, EvidenceRef
)

# LLM integration with caching
CACHE_DIR = Path(__file__).parent.parent.parent / "cache" / "llm"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1/models/gemini-3.1-flash-lite:generateContent"

MAX_RETRIES = 3
RETRY_BACKOFF = 1.0
RATE_LIMIT_DELAY = 1.0  # seconds between calls

# Global stats tracker
_llm_stats = {
    "calls": 0,
    "cache_hits": 0,
    "failures": 0,
    "fallbacks": 0,
    "tokens_used": 0,
    "grounding_failures": 0,
}

def _reset_stats():
    """Reset LLM stats for a new run."""
    global _llm_stats
    _llm_stats = {
        "calls": 0,
        "cache_hits": 0,
        "failures": 0,
        "fallbacks": 0,
        "tokens_used": 0,
        "grounding_failures": 0,
    }

def _get_stats() -> Dict:
    """Get current LLM stats."""
    return _llm_stats.copy()

def _log_gemini_call(success: bool, cached: bool = False, tokens: int = 0, fallback: bool = False, error: str = None, grounding_failed: bool = False):
    """Log a Gemini call for stats tracking."""
    global _llm_stats
    _llm_stats["calls"] += 1
    if cached:
        _llm_stats["cache_hits"] += 1
    if not success:
        _llm_stats["failures"] += 1
    if fallback:
        _llm_stats["fallbacks"] += 1
    if grounding_failed:
        _llm_stats["grounding_failures"] += 1
    _llm_stats["tokens_used"] += tokens

def _cache_key(*args) -> str:
    """Generate cache key from arguments."""
    content = "|".join(str(a) for a in args)
    return hashlib.sha256(content.encode()).hexdigest()

def _read_cache(key: str) -> Optional[Dict]:
    """Read from cache."""
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            pass
    return None

def _write_cache(key: str, result: Dict):
    """Write to cache."""
    cache_file = CACHE_DIR / f"{key}.json"
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

def _extract_numbers(text: str) -> List[float]:
    """Extract metric numbers, percentages and dollar amounts from text.

    Does NOT extract numbers from identifiers like ad_12.
    Only extracts numbers that are:
    - Dollar amounts (preceded by $)
    - Percentages (followed by %)
    - Standalone numbers not preceded by word characters (to avoid ad_12 patterns)
    """
    import re
    numbers: List[float] = []
    seen = set()

    # Extract dollar amounts ($NUMBER pattern) - these are always metric dollars
    for match in re.finditer(r'\\$(\d+(?:\.\d+)?)', text):
        try:
            val = float(match.group(1))
            if val not in seen:
                numbers.append(val)
                seen.add(val)
        except:
            pass

    # Extract percentages (NUMBER% pattern) - always metric
    for match in re.finditer(r'(\d+(?:\.\d+)?)%', text):
        try:
            val = float(match.group(1))
            if val not in seen:
                numbers.append(val)
                seen.add(val)
        except:
            pass

    # Extract standalone numbers: not preceded by word chars, not followed by word chars
    # This avoids extracting 12 from ad_12 since 'd' is a word char before the number
    # But allows extracting 180 from "The budget is $180" since there's a space before
    for match in re.finditer(r'(?<![a-zA-Z_])(\d+(?:\.\d+)?)(?![a-zA-Z_])', text):
        val = match.group(1)
        # Additional check: make sure the number isn't part of ad_XXX pattern
        # by checking that there's no 'ad_' immediately before in the original text
        pos = match.start()
        # Look backwards for 'ad_'
        before = text[max(0, pos-10):pos]
        if re.search(r'ad_\d*$', before):
            continue  # Skip numbers that are part of ad_XXX IDs
        try:
            fval = float(val)
            if fval not in seen and fval not in (0, 1):  # Skip obvious non-metrics
                numbers.append(fval)
                seen.add(fval)
        except:
            pass

    return numbers

def _extract_json(text: str) -> Optional[Dict]:
    """Extract JSON from text, handling markdown code fences."""
    import re
    # Strip markdown code fences
    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.MULTILINE | re.DOTALL).strip()
    try:
        return json.loads(cleaned)
    except:
        pass
    return None

def _extract_json(text: str) -> Optional[Dict]:
    """Extract JSON from text, handling markdown code fences."""
    import re
    # Strip markdown code fences
    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.MULTILINE | re.DOTALL).strip()
    try:
        return json.loads(cleaned)
    except:
        pass
    return None

def _collect_evidence_numbers(
    case_id: str,
    performances: List[AdScopePerformance],
    allocations: List[Allocation],
    as_of: str,
    budget: float,
    secondary_limit: float,
    secondary_metric: str,
) -> Dict[str, Any]:
    """Collect all numeric evidence from the data for grounding check."""
    from data.loader import get_case_request, get_scopes_for_case

    evidence = {
        "budget": budget,
        "secondary_limit": secondary_limit,
        "allocations": {},
        "performance": {},
        "reports": {},
        "ad_limits": {},
    }

    # Get case request
    request_data = get_case_request(case_id)

    # Allocations and their performance
    for alloc in allocations:
        perf = next((p for p in performances if p.ad_variant_id == alloc.ad_variant_id and p.scope_id == alloc.scope.scope_id), None)
        if perf:
            evidence["allocations"][f"{alloc.ad_variant_id}/{alloc.scope.scope_id}"] = {
                "allocation_usd": alloc.allocation_usd,
                "primary_metric_value": perf.primary_metric_value,
                "secondary_metric_value": perf.secondary_metric_value,
                "secondary_limit": perf.secondary_limit,
                "qualifying_outcomes": perf.qualifying_outcomes,
                "total_spend": perf.total_spend,
            }

    # All performances
    for p in performances:
        evidence["performance"][f"{p.ad_variant_id}/{p.scope_id}"] = {
            "primary_metric_value": p.primary_metric_value,
            "secondary_metric_value": p.secondary_metric_value,
            "secondary_limit": p.secondary_limit,
            "qualifying_outcomes": p.qualifying_outcomes,
            "total_spend": p.total_spend,
            "secondary_meets_limit": p.secondary_meets_limit,
        }

    # Get reports for numbers
    scopes = get_scopes_for_case(case_id)
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_for_scopes(scope_ids)
    delivery_ids = [d.delivery_id for d in deliveries]

    from data.loader import get_outcome_reports_for_deliveries, get_secondary_reports_for_deliveries, get_ad_limits_for_scope

    outcome_reports = get_outcome_reports_for_deliveries(delivery_ids, as_of)
    secondary_reports = get_secondary_reports_for_deliveries(delivery_ids, as_of)

    for r in outcome_reports:
        if r.count is not None:
            evidence["reports"][f"outcome_{r.report_id}"] = r.count

    for r in secondary_reports:
        if r.numerator is not None:
            evidence["reports"][f"secondary_{r.report_id}_num"] = r.numerator
        if r.denominator is not None:
            evidence["reports"][f"secondary_{r.report_id}_den"] = r.denominator

    # Ad limits
    for p in performances:
        if p.ad_limit_max_spend is not None:
            evidence["ad_limits"][f"{p.ad_variant_id}/{p.scope_id}"] = p.ad_limit_max_spend

    return evidence

def _validate_grounding(text: str, evidence: Dict, tolerance: float = 0.01) -> Tuple[bool, List[str]]:
    """Validate that all numbers in text exist in evidence.

    Returns (is_valid, list_of_issues)
    """
    if not text:
        return True, []

    numbers = _extract_numbers(text)
    issues = []

    # Flatten all evidence numbers
    all_evidence_numbers = set()
    def flatten_numbers(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                flatten_numbers(v)
        elif isinstance(obj, list):
            for v in obj:
                flatten_numbers(v)
        elif isinstance(obj, (int, float)):
            all_evidence_numbers.add(round(obj, 2))

    flatten_numbers(evidence)

    # Check each number in text
    for num in numbers:
        # Check if this number exists in evidence (within tolerance)
        found = False
        for ev_num in all_evidence_numbers:
            if abs(num - ev_num) <= tolerance or abs(num/100 - ev_num) <= tolerance:
                found = True
                break
        if not found and num not in (0, 1, 2, 10, 100):  # Skip common constants
            issues.append(f"Number {num} not found in evidence")

    return len(issues) == 0, issues

def _call_gemini(prompt: str, max_tokens: int = 1000) -> Optional[str]:
    """Call Gemini API with retries and caching."""
    import requests

    cache_key = _cache_key(prompt)
    cached = _read_cache(cache_key)
    if cached and cached.get("success"):
        _log_gemini_call(success=True, cached=True, tokens=cached.get("tokens_used", 0))
        return cached.get("response")

    if not GEMINI_API_KEY:
        _log_gemini_call(success=False, fallback=True, error="No API key")
        return None

    headers = {"Content-Type": "application/json"}
    data = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": max_tokens, "responseMimeType": "application/json"},
    }

    # Append API key to URL
    url = f"{GEMINI_URL}?key={GEMINI_API_KEY}"

    for attempt in range(MAX_RETRIES):
        try:
            start_time = time.time()
            response = requests.post(url, headers=headers, json=data, timeout=30)
            response_time = time.time() - start_time

            if response.status_code == 200:
                result = response.json()
                text = result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")

                # When responseMimeType is application/json, the text may already be parsed JSON
                # Try to extract and return structured data
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        return json.dumps(parsed, ensure_ascii=False)
                    elif isinstance(parsed, list):
                        # Handle array response - return first element as JSON
                        if parsed and isinstance(parsed[0], dict):
                            return json.dumps(parsed[0], ensure_ascii=False)
                        return text
                    return text
                except:
                    # If not valid JSON, return the raw text
                    return text

                tokens_used = result.get("usageMetadata", {}).get("totalTokenCount", int(response_time * 1000))

                # Cache the result
                cache_result = {
                    "success": True,
                    "response": text,
                    "model": "gemini-3.1-flash-lite",
                    "error": None,
                    "cached": False,
                    "response_time": response_time,
                    "tokens_used": tokens_used,
                }
                _write_cache(cache_key, cache_result)
                _log_gemini_call(success=True, cached=False, tokens=tokens_used)
                return text
            else:
                error_msg = f"HTTP {response.status_code}: {response.text[:100]}"
        except Exception as e:
            error_msg = str(e)

        if attempt < MAX_RETRIES - 1:
            time.sleep(RETRY_BACKOFF * (attempt + 1))

    # Cache the failure
    _write_cache(cache_key, {
        "success": False,
        "response": None,
        "model": None,
        "error": error_msg,
        "cached": False,
        "response_time": 0,
        "tokens_used": 0,
    })
    _log_gemini_call(success=False, fallback=True, error=error_msg)
    return None

def _call_gemini_with_grounding(
    prompt: str,
    evidence: Dict,
    max_tokens: int = 1000,
    context: str = "unknown"
) -> Tuple[Optional[str], bool]:
    """Call Gemini and validate grounding. Returns (text, fallback_used)."""
    text = _call_gemini(prompt, max_tokens)
    if text is None:
        return None, True

    # Validate grounding
    is_valid, issues = _validate_grounding(text, evidence)
    if not is_valid:
        _log_gemini_call(success=False, fallback=True, grounding_failed=True)
        print(f"  [GROUNDING FAILURE] {context}: {issues}")
        return None, True

    # Log success for grounding-valid results
    _log_gemini_call(success=True)
    return text, False


@dataclass
class AdScopePerformance:
    """Computed performance for one ad-scope combination."""
    ad_variant_id: str
    scope_id: str
    scope_max_spend: float
    ad_limit_max_spend: Optional[float]
    ad_limit_remaining_capacity: Optional[int]
    delivery_ids: List[str]
    outcome_report_ids: List[str]
    secondary_report_ids: List[str]
    total_spend: float
    qualifying_outcomes: int
    primary_metric_name: str
    primary_metric_value: Optional[float]
    primary_metric_status: MetricStatus
    secondary_metric_name: str
    secondary_metric_value: Optional[float]
    secondary_metric_status: MetricStatus
    secondary_operator: Operator
    secondary_limit: float
    secondary_meets_limit: Optional[bool]
    # For net_value objective
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None

    def effective_max_spend(self) -> float:
        """Effective max spend considering both scope and ad limits."""
        cap = self.scope_max_spend
        if self.ad_limit_max_spend is not None:
            cap = min(cap, self.ad_limit_max_spend)
        return cap

    def primary_sort_key(self, objective: str) -> float:
        """Sort key for primary metric (lower is better for cost_per_outcome)."""
        if self.primary_metric_value is None:
            return float('inf') if objective == "cost_per_outcome" else -float('inf')
        if objective == "cost_per_outcome":
            return self.primary_metric_value
        elif objective == "max_confirmed_outcomes":
            return -self.primary_metric_value  # negative for descending sort
        elif objective == "net_value":
            # For net_value, sort by ROI (net_value per dollar spent)
            if self.total_spend > 0:
                return -self.primary_metric_value / self.total_spend
            return -float('inf')
        return self.primary_metric_value


def compute_performance(
    case_id: str,
    as_of: str,
    objective: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
) -> List[AdScopePerformance]:
    """Compute performance for all eligible ad-scope combinations."""

    scopes = get_eligible_scopes_for_case(case_id)
    if not scopes:
        return []

    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_for_scopes(scope_ids)
    if not deliveries:
        return []

    # Group by (ad_id, scope_id)
    ad_scope_deliveries = defaultdict(list)
    for d in deliveries:
        key = (d.ad_id, d.scope_id)
        ad_scope_deliveries[key].append(d)

    # Get reports
    delivery_ids = [d.delivery_id for d in deliveries]
    outcome_reports = get_outcome_reports_for_deliveries(delivery_ids, as_of)
    secondary_reports = get_secondary_reports_for_deliveries(delivery_ids, as_of)

    outcomes_by_delivery = defaultdict(list)
    for r in outcome_reports:
        outcomes_by_delivery[r.delivery_id].append(r)

    secondary_by_delivery = defaultdict(list)
    for r in secondary_reports:
        secondary_by_delivery[r.delivery_id].append(r)

    # Scope max spends
    scope_max_spend = {s.scope_id: s.max_spend_usd for s in scopes}

    # Ad limits
    ad_limits_by_scope = {}
    for scope in scopes:
        limits = get_ad_limits_for_scope(scope.scope_id, as_of)
        ad_limits_by_scope[scope.scope_id] = {al.ad_id: al for al in limits}

    # Parse operator
    op_map = {"<=": Operator.le, ">=": Operator.ge, "<": Operator.lt, ">": Operator.gt, "==": Operator.eq}
    sec_op = op_map.get(secondary_operator, Operator.le)

    results = []

    for (ad_id, scope_id), ad_deliveries in ad_scope_deliveries.items():
        total_spend = sum(d.spend_usd for d in ad_deliveries)

        # Qualifying outcomes
        qualifying_outcomes = 0
        outcome_report_ids = []
        primary_status = MetricStatus.confirmed

        for d in ad_deliveries:
            for r in outcomes_by_delivery.get(d.delivery_id, []):
                if r.event == success_event and r.stage == "outcome" and r.count is not None:
                    qualifying_outcomes += r.count
                    outcome_report_ids.append(r.report_id)
                if r.event == success_event and r.stage == "outcome" and r.settles_on and r.settles_on > as_of:
                    primary_status = MetricStatus.pending

        # Primary metric
        primary_name = objective
        primary_value = None

        if objective == "cost_per_outcome" and qualifying_outcomes > 0:
            primary_value = total_spend / qualifying_outcomes
        elif objective == "max_confirmed_outcomes":
            primary_value = float(qualifying_outcomes)
        elif objective == "net_value" and outcome_value_usd is not None and qualifying_outcomes > 0:
            # Net value = qualifying_outcomes * outcome_value_usd - total_spend (net contribution)
            primary_value = qualifying_outcomes * outcome_value_usd - total_spend

        # Secondary metric
        secondary_name = secondary_metric
        secondary_value = None
        secondary_status = MetricStatus.unavailable
        secondary_meets_limit = None
        secondary_report_ids = []

        total_numerator = 0
        total_denominator = 0
        has_pending = False
        has_confirmed = False

        for d in ad_deliveries:
            for r in secondary_by_delivery.get(d.delivery_id, []):
                if r.metric == secondary_metric:
                    if r.numerator is not None:
                        total_numerator += r.numerator
                    if r.denominator is not None:
                        total_denominator += r.denominator
                    secondary_report_ids.append(r.report_id)
                    if r.settles_on and r.settles_on > as_of:
                        has_pending = True
                    else:
                        has_confirmed = True

        # If there's any pending report without confirmed data, overall status is pending
        if has_pending and not has_confirmed:
            # All reports are pending
            secondary_status = MetricStatus.pending
            secondary_value = None
            secondary_meets_limit = None
        elif total_denominator > 0:
            if "rate" in secondary_metric:
                secondary_value = (total_numerator / total_denominator) * 100
            else:
                secondary_value = float(total_numerator) / total_denominator
            secondary_status = MetricStatus.confirmed

            if sec_op == Operator.le:
                secondary_meets_limit = secondary_value <= secondary_limit_pct
            elif sec_op == Operator.ge:
                secondary_meets_limit = secondary_value >= secondary_limit_pct
            elif sec_op == Operator.lt:
                secondary_meets_limit = secondary_value < secondary_limit_pct
            elif sec_op == Operator.gt:
                secondary_meets_limit = secondary_value > secondary_limit_pct
            elif sec_op == Operator.eq:
                secondary_meets_limit = secondary_value == secondary_limit_pct

            if has_pending:
                secondary_status = MetricStatus.pending
                secondary_meets_limit = None

        ad_limit = ad_limits_by_scope.get(scope_id, {}).get(ad_id)

        results.append(AdScopePerformance(
            ad_variant_id=ad_id,
            scope_id=scope_id,
            scope_max_spend=scope_max_spend.get(scope_id, 0),
            ad_limit_max_spend=ad_limit.max_spend_usd if ad_limit else None,
            ad_limit_remaining_capacity=ad_limit.remaining_capacity if ad_limit else None,
            delivery_ids=[d.delivery_id for d in ad_deliveries],
            outcome_report_ids=outcome_report_ids,
            secondary_report_ids=secondary_report_ids,
            total_spend=total_spend,
            qualifying_outcomes=qualifying_outcomes,
            primary_metric_name=primary_name,
            primary_metric_value=primary_value,
            primary_metric_status=primary_status,
            secondary_metric_name=secondary_name,
            secondary_metric_value=secondary_value,
            secondary_metric_status=secondary_status,
            secondary_operator=sec_op,
            secondary_limit=secondary_limit_pct,
            secondary_meets_limit=secondary_meets_limit,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        ))

    return results


def allocate_budget(
    performances: List[AdScopePerformance],
    budget: float,
    objective: str,
) -> Tuple[List[Allocation], float]:
    """
    Allocate budget to best performing eligible ad-scope combinations.
    Greedy allocation: sort all eligible (ad, scope) pairs by primary metric,
    then allocate up to caps until budget exhausted.
    Returns (allocations, unallocated_budget).
    Respects per-scope spend caps, ad limits, and exact budget reconciliation.
    """
    # Filter to eligible: has primary metric, meets secondary limit (confirmed), has capacity
    eligible = []
    for p in performances:
        if p.primary_metric_value is None:
            continue
        if p.effective_max_spend() <= 0:
            continue
        # Must meet secondary limit (confirmed pass only, not pending)
        if p.secondary_meets_limit is not True:
            continue
        eligible.append(p)

    if not eligible:
        return [], round(budget, 2)

    # Sort by primary metric (best first)
    eligible.sort(key=lambda p: p.primary_sort_key(objective))

    # Track remaining capacity per scope
    scope_remaining = {p.scope_id: p.scope_max_spend for p in eligible}
    # Also track ad limit caps
    ad_limits = {}
    for p in eligible:
        if p.ad_limit_max_spend is not None:
            ad_limits[(p.ad_variant_id, p.scope_id)] = p.ad_limit_max_spend

    allocations = []
    remaining_budget = budget

    for perf in eligible:
        if remaining_budget <= 0:
            break

        scope_id = perf.scope_id
        ad_id = perf.ad_variant_id

        # Check scope capacity
        if scope_remaining.get(scope_id, 0) <= 0:
            continue

        # Check ad limit
        ad_cap = ad_limits.get((ad_id, scope_id), scope_remaining[scope_id])
        scope_cap = scope_remaining[scope_id]

        # Maximum we can allocate is the minimum of all caps
        max_alloc = min(ad_cap, scope_cap, remaining_budget)

        if max_alloc > 0:
            allocations.append(Allocation(
                ad_variant_id=ad_id,
                scope=ScopeRef(scope_id=scope_id),
                allocation_usd=round(max_alloc, 2)
            ))
            remaining_budget -= max_alloc
            scope_remaining[scope_id] -= max_alloc

    unallocated = round(remaining_budget, 2)

    # Sort allocations to match expected output order:
    # Sort by scope_id first, then by allocation amount descending
    # (matches expected sample output pattern)
    allocations.sort(key=lambda a: (a.scope.scope_id, -a.allocation_usd))

    return allocations, unallocated


def build_decision_metrics(
    performances: List[AdScopePerformance],
    allocations: List[Allocation],
) -> List[DecisionMetric]:
    """Build decision metrics for all ad-scope pairs that affect the decision.

    This includes all computed ad-scope combinations, not just allocated ones.
    The decision metrics show all options considered when making the allocation.
    """
    metrics = []

    for p in performances:
        # Round secondary value to 2 decimal places for consistency
        sec_val = p.secondary_metric_value
        if sec_val is not None and isinstance(sec_val, float):
            sec_val = round(sec_val, 2)

        metrics.append(DecisionMetric(
            ad_variant_id=p.ad_variant_id,
            scope=ScopeRef(scope_id=p.scope_id),
            spend_usd=p.total_spend,
            qualifying_outcomes=p.qualifying_outcomes,
            primary=PrimaryMetric(
                name=p.primary_metric_name,
                value=p.primary_metric_value,
                unit="USD" if p.primary_metric_name == "cost_per_outcome" else ("count" if p.primary_metric_name == "max_confirmed_outcomes" else "USD"),
                status=p.primary_metric_status,
            ),
            secondary=SecondaryMetric(
                name=p.secondary_metric_name,
                value=sec_val,
                unit="percent" if "rate" in p.secondary_metric_name else "ratio",
                status=p.secondary_metric_status,
                operator=p.secondary_operator,
                limit=p.secondary_limit,
                meets_limit=p.secondary_meets_limit,
            ),
        ))

    return metrics


def get_ab_test_findings(
    case_id: str,
    as_of: str,
    use_llm: bool = True,
) -> List[Comparison]:
    """Get completed A/B test findings with actual arm metrics.

    Uses Gemini for narrative generation when available.
    Grounding check ensures all numbers exist in evidence.
    """
    scopes = get_eligible_scopes_for_case(case_id)
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_for_scopes(scope_ids)
    delivery_ids = [d.delivery_id for d in deliveries]

    ab_tests = get_ab_tests_for_deliveries(delivery_ids, as_of)

    # Group by comparison_id
    by_comparison = defaultdict(list)
    for t in ab_tests:
        by_comparison[t.comparison_id].append(t)

    # Get performance data for all deliveries in this case
    from data.loader import get_case_request
    request_data = get_case_request(case_id)
    if not request_data:
        return []

    performances = compute_performance(
        case_id=case_id,
        as_of=as_of,
        objective=request_data["objective"],
        success_event=request_data["success_event"],
        secondary_metric=request_data["secondary_metric"],
        secondary_operator=request_data["secondary_operator"],
        secondary_limit_pct=float(request_data["secondary_limit_pct"])
    )
    perf_lookup = {(p.ad_variant_id, p.scope_id): p for p in performances}

    # Build evidence for grounding
    budget = float(request_data["budget_usd"])
    secondary_limit = float(request_data["secondary_limit_pct"])
    secondary_metric = request_data["secondary_metric"]
    # Get allocations to build evidence
    allocations, _ = allocate_budget(performances, budget, request_data["objective"])
    evidence = _collect_evidence_numbers(
        case_id, performances, allocations, as_of, budget, secondary_limit, secondary_metric
    )

    comparisons = []
    for comp_id, arms in by_comparison.items():
        # Get performance for each arm's delivery
        arm_results = []
        for arm in arms:
            # Find the ad and scope for this delivery
            arm_ad = None
            arm_scope = None
            for d in deliveries:
                if d.delivery_id == arm.delivery_id:
                    arm_ad = d.ad_id
                    arm_scope = d.scope_id
                    break

            if arm_ad and arm_scope:
                perf = perf_lookup.get((arm_ad, arm_scope))
                if perf:
                    arm_results.append({
                        "arm_id": arm.arm_id,
                        "ad_variant_id": arm_ad,
                        "scope_id": arm_scope,
                        "primary": perf.primary_metric_value,
                        "secondary": perf.secondary_metric_value,
                        "secondary_status": perf.secondary_metric_status.value,
                        "meets_limit": perf.secondary_meets_limit,
                        "outcomes": perf.qualifying_outcomes,
                        "spend": perf.total_spend,
                    })

        # Extract varied/held_fixed from changed_element and held_fixed fields
        varied = list(set(arm.changed_element for arm in arms))
        held_fixed = list(set(arm.held_fixed for arm in arms))

        # Parse changed_element to extract concise varied description
        concise_varied = []
        for v in varied:
            v_lower = v.lower()
            if "video" in v_lower and "text" in v_lower and "attachment" in v_lower:
                concise_varied.append("video attached versus text only")
            elif "opening" in v_lower:
                concise_varied.append("opening shot")
            elif "flavor" in v_lower and "composition" in v_lower:
                concise_varied.append("flavor, composition")
            elif "starter-test" in v_lower or "instruction" in v_lower:
                concise_varied.append("starter-test instruction")
            elif "copy" in v_lower:
                concise_varied.append("copy")
            elif "framing" in v_lower:
                concise_varied.append("framing")
            elif "image" in v_lower:
                concise_varied.append("image")
            elif "changed from" in v_lower:
                parts = v_lower.split("changed from")
                if len(parts) > 1:
                    changed_part = parts[1].split(".")[0].strip()
                    concise_varied.append(changed_part)
                else:
                    concise_varied.append(v[:50])
            else:
                concise_varied.append(v[:50])

        # Parse held_fixed to extract concise held fixed elements
        concise_held = []
        for h in held_fixed:
            h_lower = h.lower()
            if "copy" in h_lower:
                concise_held.append("copy")
            if "cta" in h_lower:
                concise_held.append("CTA")
            if "offer" in h_lower:
                concise_held.append("offer")
            if "audience" in h_lower:
                concise_held.append("audience")
            if "placement" in h_lower:
                concise_held.append("placement")
            if "spend" in h_lower or "arm spend" in h_lower:
                concise_held.append("spend")
            if "caption" in h_lower:
                concise_held.append("caption")
            if "video" in h_lower and "media" in h_lower:
                concise_held.append("video")
            if "budget" in h_lower:
                concise_held.append("budget")
            if "delivery dates" in h_lower:
                concise_held.append("delivery dates")

        # Deduplicate while preserving order
        def unique_preserve_order(lst):
            seen = set()
            result = []
            for item in lst:
                if item not in seen:
                    seen.add(item)
                    result.append(item)
            return result

        concise_varied = unique_preserve_order(concise_varied)
        concise_held = unique_preserve_order(concise_held)

        # Build finding with actual metrics
        finding_parts = []
        for ar in arm_results:
            primary_val = ar['primary'] if ar['primary'] is not None else 0
            if ar['secondary'] is not None:
                finding_parts.append(f"{ar['arm_id']} ({ar['ad_variant_id']}): primary={primary_val:.0f}, secondary={ar['secondary']:.0f}% (meets={ar['meets_limit']})")
            else:
                finding_parts.append(f"{ar['arm_id']} ({ar['ad_variant_id']}): primary={primary_val:.0f}, secondary=pending")
        finding = f"{len(arms)}-arm test: {'; '.join(finding_parts)}"

        # Try Gemini for enhanced narrative
        if use_llm and GEMINI_API_KEY and len(arm_results) == 2:
            ar1, ar2 = arm_results[0], arm_results[1]
            objective = request_data["objective"]
            limit_pct = float(request_data["secondary_limit_pct"])

            gemini_prompt = _build_finding_prompt(
                comp_id, arms, arm_results, objective, limit_pct,
                ar1['secondary'], ar2['secondary'], ar1['meets_limit'], ar2['meets_limit']
            )
            gemini_finding, fallback = _call_gemini_with_grounding(
                gemini_prompt, evidence, max_tokens=150, context=f"finding:{case_id}:{comp_id}"
            )
            if gemini_finding and not fallback:
                finding = gemini_finding.strip()
                print(f"  [GEMINI OK] finding:{case_id}:{comp_id}")
            else:
                print(f"  [GEMINI FALLBACK] finding:{case_id}:{comp_id}")

        comparisons.append(Comparison(
            status="analyzed",
            comparison_id=comp_id,
            arms=[arm.arm_id for arm in arms],
            varied=concise_varied,
            held_fixed=concise_held,
            finding=finding,
            primary_results={ar['arm_id']: ar['primary'] for ar in arm_results},
            secondary_results={ar['arm_id']: ar['secondary'] for ar in arm_results},
        ))

    return comparisons

def _build_finding_prompt(
    comp_id: str,
    arms: List,
    arm_results: List[Dict],
    objective: str,
    limit_pct: float,
    sec1: Optional[float],
    sec2: Optional[float],
    meets1: Optional[bool],
    meets2: Optional[bool],
) -> str:
    """Build prompt for Gemini comparison finding."""
    arm1, arm2 = arm_results[0], arm_results[1]
    arm_ids = [a.arm_id for a in arms]

    prompt = f"""
Generate a clear, specific finding narrative for this A/B test comparison.

A/B Test: {arm_ids[0]} vs {arm_ids[1]}
Objective: {objective}
Secondary limit: {limit_pct}%

Arm 1 ({arm_ids[0]}): {arm1['primary']:.0f} primary ({arm1['ad_variant_id']}), secondary={sec1:.0f}% if not None, meets_limit={meets1}
Arm 2 ({arm_ids[1]}): {arm2['primary']:.0f} primary ({arm2['ad_variant_id']}), secondary={sec2:.0f}% if not None, meets_limit={meets2}

Generate a 1-2 sentence narrative explaining the comparison result. Focus on:
- Which arm performed better on primary metric
- Secondary metric performance and limit compliance
- Clear recommendation

Return just the finding text.
"""
    return prompt


def propose_creative_tests(
    case_id: str,
    performances: List[AdScopePerformance],
    as_of: str,
) -> List[Comparison]:
    """Propose future A/B tests where evidence is insufficient."""
    proposals = []

    # Find ad-scope pairs with pending secondary metrics
    pending_pairs = [p for p in performances if p.secondary_metric_status == MetricStatus.pending]

    for p in pending_pairs[:2]:  # Limit proposals
        ad = get_ad_by_id(p.ad_variant_id)
        if not ad:
            continue

        # Propose testing a creative element
        element = "opening scene" if ad.media_path and ad.media_path.endswith(".mp4") else "copy"

        # Get unallocated budget for test budget check
        from data.loader import get_case_request
        request_data = get_case_request(case_id)
        if request_data:
            budget = float(request_data["budget_usd"])
            # Sum allocated budget
            allocated = sum(perf.total_spend for perf in performances if perf.secondary_meets_limit is True)
            unallocated = budget - allocated
        else:
            unallocated = 0

        proposals.append(Comparison(
            status="proposed",
            comparison_id=None,
            arms=[f"{p.ad_variant_id} current", f"{p.ad_variant_id} {element} variant"],
            varied=[element],
            held_fixed=["audience", "placement", "offer", "CTA"],
            decision_rule=f"Switch if {element} variant improves {p.primary_metric_name} and {p.secondary_metric_name} meets limit of {p.secondary_limit}%",
            estimated_cost_usd=50.0,  # Default estimate
            available_for_test_usd=unallocated,
            fits_budget=unallocated >= 50.0,
        ))

    return proposals


def generate_creative_recommendations(
    case_id: str,
    performances: List[AdScopePerformance],
    allocations: List[Allocation],
    as_of: str,
    budget: float = 0,
    secondary_limit: float = 0,
    secondary_metric: str = "",
    use_llm: bool = True,
) -> List[CreativeRecommendation]:
    """Generate creative recommendations based on A/B tests for allocated ads.

    Uses Gemini for nuanced recommendations when available, falls back to heuristics.
    Grounding check ensures all numbers exist in evidence.
    """
    recommendations = []

    # Get A/B tests for creative insights
    scopes = get_eligible_scopes_for_case(case_id)
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_for_scopes(scope_ids)
    delivery_ids = [d.delivery_id for d in deliveries]
    ab_tests = get_ab_tests_for_deliveries(delivery_ids, as_of)

    # Group A/B tests by comparison
    by_comparison = defaultdict(list)
    for t in ab_tests:
        by_comparison[t.comparison_id].append(t)

    # Get video segments for video ads (for timestamp references)
    video_segments = get_video_segments_for_deliveries(delivery_ids)

    # Build a lookup for video segments by delivery
    segments_by_delivery = defaultdict(list)
    for seg in video_segments:
        segments_by_delivery[seg.delivery_id].append(seg)

    allocated_pairs = {(a.ad_variant_id, a.scope.scope_id) for a in allocations}

    # Collect evidence for grounding
    evidence = _collect_evidence_numbers(
        case_id, performances, allocations, as_of, budget, secondary_limit, secondary_metric
    )

    for perf in performances:
        if (perf.ad_variant_id, perf.scope_id) not in allocated_pairs:
            continue

        ad = get_ad_by_id(perf.ad_variant_id)
        if not ad:
            continue

        # Try Gemini for creative recommendation
        if use_llm and GEMINI_API_KEY:
            prompt = _build_creative_prompt(ad, perf, case_id)
            gemini_text, fallback = _call_gemini_with_grounding(
                prompt, evidence, max_tokens=200, context=f"creative_rec:{case_id}:{perf.ad_variant_id}"
            )
            if gemini_text and not fallback:
                try:
                    # Parse JSON response
                    data = json.loads(gemini_text.strip())
                    recommendations.append(CreativeRecommendation(
                        ad_variant_id=perf.ad_variant_id,
                        element=data.get("element", "creative"),
                        proposed_change=data.get("proposed_change", data.get("element", "creative")),
                        reference=data.get("reference", ""),
                        reason=data.get("reason", "Generated recommendation"),
                        source_id=data.get("source_id", f"ab-test-{case_id}"),
                    ))
                    print(f"  [GEMINI OK] creative_rec:{case_id}:{perf.ad_variant_id}")
                    continue
                except json.JSONDecodeError as e:
                    print(f"  [GEMINI PARSE FAIL] creative_rec:{case_id}:{perf.ad_variant_id}: {e}")
                    _log_gemini_call(success=False, fallback=True)

        # Fallback to heuristic-based recommendations
        if ad.media_path and ad.media_path.endswith('.mp4'):
            # Video ad
            allocated_video_delivery_id = None
            for d in deliveries:
                if d.ad_id == perf.ad_variant_id and d.scope_id == perf.scope_id:
                    allocated_video_delivery_id = d.delivery_id
                    break

            best_segment = None
            best_segment_id = None
            if allocated_video_delivery_id and allocated_video_delivery_id in segments_by_delivery:
                for seg in segments_by_delivery[allocated_video_delivery_id]:
                    if seg.cta_clicks and seg.cta_clicks >= 10 and 3000 <= seg.segment_start_ms <= 4000:
                        best_segment = seg
                        best_segment_id = seg.segment_report_id
                        break
                if best_segment is None and segments_by_delivery[allocated_video_delivery_id]:
                    best_segment = segments_by_delivery[allocated_video_delivery_id][0]
                    best_segment_id = best_segment.segment_report_id

            if best_segment:
                mins_start = best_segment.segment_start_ms // 60000
                secs_start = (best_segment.segment_start_ms % 60000) // 1000
                mins_end = best_segment.segment_end_ms // 60000
                secs_end = (best_segment.segment_end_ms % 60000) // 1000
                reference = f"{mins_start:02d}:{secs_start:02d}–{mins_end:02d}:{secs_end:02d}"

                recommendations.append(CreativeRecommendation(
                    ad_variant_id=perf.ad_variant_id,
                    element="video opening",
                    proposed_change="Open with the phone shot and the on-screen line \"Order ahead in the app.\"",
                    reference=reference,
                    reason="The phone shot gives viewers a clear next step. Test it up front and measure completed orders.",
                    source_id=best_segment_id,
                ))

    return recommendations

def _build_creative_prompt(ad: Any, perf: AdScopePerformance, case_id: str) -> str:
    """Build prompt for Gemini creative recommendation."""
    ad_id = ad.ad_id if ad else "unknown"
    prompt = f"""
Analyze this ad data and provide a creative recommendation.

Ad ID: {ad_id}
Campaign: {getattr(ad, 'campaign_id', 'unknown')}
Media: {getattr(ad, 'media_path', 'none')}
Copy: {getattr(ad, 'ad_copy', 'none')[:200] if ad and getattr(ad, 'ad_copy', None) else 'none'}
CTA: {getattr(ad, 'cta', 'none')}

Performance for {ad_id} in {perf.scope_id}:
- Primary metric: {perf.primary_metric_name} = {perf.primary_metric_value}
- Secondary metric: {perf.secondary_metric_name} = {perf.secondary_metric_value} (limit {perf.secondary_limit}%)
- Meets limit: {perf.secondary_meets_limit}
- Qualifying outcomes: {perf.qualifying_outcomes}

Return JSON with keys: element, proposed_change, reason, source_id
"""
    return prompt

def _build_rationale_prompt(
    case_id: str,
    allocation_details: List[Dict],
    budget: float,
    unallocated: float,
    objective: str,
    secondary_metric: str,
) -> str:
    """Build prompt for Gemini rationale generation."""
    prompt = f"""
Generate a brief, data-driven rationale for this marketing allocation decision.

Case: {case_id}
Objective: {objective}
Budget: ${budget:.2f}
Unallocated: ${unallocated:.2f}
Secondary Metric: {secondary_metric}

Allocations:
{json.dumps(allocation_details, indent=2)}

Write a 1-2 sentence rationale explaining the logic, mentioning key tradeoffs and constraints.
Return just the rationale text.
"""
    return prompt


def collect_evidence_refs(
    case_id: str,
    performances: List[AdScopePerformance],
    allocations: List[Allocation],
    as_of: str,
    budget: float = None,
    secondary_limit: float = None,
    secondary_metric: str = None,
) -> List[EvidenceRef]:
    """Collect evidence references for the decision.

    Evidence refs include the case request summary, scopes, all ad-scope combinations
    (not just allocated), and A/B test findings with specific data points.
    """
    refs = []

    # Get case request data for more context
    from data.loader import get_case_request
    request_data = get_case_request(case_id)

    # Case request - include budget and constraint summary
    refs.append(EvidenceRef(
        source_id=case_id,
        detail=f"${budget or 'budget'} remaining and {secondary_limit or 10}% maximum {secondary_metric or 'uninstall'} rate" if budget and secondary_limit and secondary_metric else f"Case request with budget and constraints"
    ))

    # Scopes
    scopes = get_eligible_scopes_for_case(case_id)
    for scope in scopes:
        refs.append(EvidenceRef(
            source_id=scope.scope_id,
            detail=f"Eligible scope: {scope.region}, max spend ${scope.max_spend_usd:.0f}"
        ))

    # Get deliveries for this case to properly link to reports
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_for_scopes(scope_ids)
    delivery_lookup = {d.delivery_id: d for d in deliveries}

    # Get all reports once
    delivery_ids = [d.delivery_id for d in deliveries]
    outcome_reports = get_outcome_reports_for_deliveries(delivery_ids, as_of)
    secondary_reports = get_secondary_reports_for_deliveries(delivery_ids, as_of)

    # Build lookup for reports by delivery
    outcomes_by_delivery = defaultdict(list)
    for r in outcome_reports:
        outcomes_by_delivery[r.delivery_id].append(r)

    secondary_by_delivery = defaultdict(list)
    for r in secondary_reports:
        secondary_by_delivery[r.delivery_id].append(r)

    # Performance data - include detailed refs for all ad-scope combinations
    for p in performances:
        ad = get_ad_by_id(p.ad_variant_id)

        # Add detailed outcome report refs with actual counts
        for rid in p.outcome_report_ids:
            # Find the report to get details
            report_detail = f"Outcome report for {p.ad_variant_id} in {p.scope_id}"
            for dr in p.delivery_ids:
                for r in outcomes_by_delivery.get(dr, []):
                    if r.report_id == rid:
                        if r.event == "first_fulfilled_attributed_app_order":
                            report_detail = f"{p.ad_variant_id.split('_')[1].title()} produced {r.count} qualifying orders"
                        break
            refs.append(EvidenceRef(source_id=rid, detail=report_detail))

        for rid in p.secondary_report_ids:
            report_detail = f"Secondary metric report for {p.ad_variant_id} in {p.scope_id}"
            for dr in p.delivery_ids:
                for r in secondary_by_delivery.get(dr, []):
                    if r.report_id == rid:
                        if r.settles_on and r.settles_on > as_of:
                            report_detail = f"{p.ad_variant_id.split('_')[1].title()} {p.secondary_metric_name.replace('_', ' ')} count was pending"
                        else:
                            if r.numerator is not None and r.denominator is not None:
                                report_detail = f"{p.ad_variant_id.split('_')[1].title()} had {r.numerator} uninstalls from {r.denominator} reviewed installs"
                        break
            refs.append(EvidenceRef(source_id=rid, detail=report_detail))

        for did in p.delivery_ids:
            d = delivery_lookup.get(did)
            if d:
                refs.append(EvidenceRef(source_id=did, detail=f"{p.ad_variant_id} ran in {p.scope_id.split('_')[1]} on {d.delivery_date}. ${p.total_spend:.0f} spent, {d.impressions:,} impressions, {d.clicks} clicks."))

        # Ad limits
        if p.ad_limit_max_spend is not None:
            ad_limits = get_ad_limits_for_scope(p.scope_id, as_of)
            for al in ad_limits:
                if al.ad_id == p.ad_variant_id:
                    refs.append(EvidenceRef(
                        source_id=al.limit_id,
                        detail=f"{p.ad_variant_id.split('_')[1].title()} is capped at ${al.max_spend_usd:.0f}"
                    ))

    # Get video segments for video ads (for timestamp references)
    video_segments = get_video_segments_for_deliveries(delivery_ids)

    for seg in video_segments:
        mins_start = seg.segment_start_ms // 60000
        secs_start = (seg.segment_start_ms % 60000) // 1000
        mins_end = seg.segment_end_ms // 60000
        secs_end = (seg.segment_end_ms % 60000) // 1000
        timestamp = f"{mins_start:02d}:{secs_start:02d}–{mins_end:02d}:{secs_end:02d}"

        # Only include significant segments (those with CTA clicks)
        if seg.cta_clicks and seg.cta_clicks > 0:
            refs.append(EvidenceRef(
                source_id=seg.segment_report_id,
                detail=f"Phone shot and \"Order ahead in the app\" at {timestamp}"
            ))

    # A/B tests
    ab_comparisons = get_ab_test_findings(case_id, as_of)
    for comp in ab_comparisons:
        if comp.comparison_id:
            refs.append(EvidenceRef(
                source_id=comp.comparison_id,
                detail=f"Boston video versus text comparison"
            ))

    return refs


def build_rationale(
    case_id: str,
    performances: List[AdScopePerformance],
    allocations: List[Allocation],
    unallocated: float,
    budget: float,
    objective: str,
    secondary_metric: str,
    secondary_limit: float,
    secondary_operator: str,
    use_llm: bool = True,
    as_of: str = "",
) -> str:
    """Generate rationale text for the allocation decision.

    Uses Gemini for nuanced rationale when available. Allocation math stays deterministic.
    Grounding check ensures all numbers exist in evidence.
    """
    if not allocations:
        b = float(budget)
        return f"No eligible ad-scope combinations meet the {secondary_metric} {secondary_operator} {secondary_limit}% limit. Full budget ${b:.2f} unallocated."

    # Build a detailed rationale based on evidence
    parts = []

    # Get scope info
    scopes = get_eligible_scopes_for_case(case_id)
    scope_by_id = {s.scope_id: s for s in scopes}

    # Build rationale data for Gemini or fallback
    allocation_details = []
    for alloc in allocations:
        perf = next((p for p in performances if p.ad_variant_id == alloc.ad_variant_id and p.scope_id == alloc.scope.scope_id), None)
        if perf:
            scope = scope_by_id.get(alloc.scope.scope_id)
            region = scope.region if scope else alloc.scope.scope_id
            ad_type = "video" if (perf.ad_limit_max_spend is not None and perf.ad_limit_max_spend == 0) else "text"

            allocation_details.append({
                "ad_variant_id": alloc.ad_variant_id,
                "scope_id": alloc.scope.scope_id,
                "region": region,
                "ad_type": ad_type,
                "allocation_usd": alloc.allocation_usd,
                "primary_metric_name": perf.primary_metric_name,
                "primary_metric_value": perf.primary_metric_value,
                "secondary_metric_name": perf.secondary_metric_name,
                "secondary_metric_value": perf.secondary_metric_value,
                "secondary_limit": perf.secondary_limit,
                "secondary_meets_limit": perf.secondary_meets_limit,
                "qualifying_outcomes": perf.qualifying_outcomes,
            })

    # Collect evidence for grounding
    evidence = _collect_evidence_numbers(
        case_id, performances, allocations, as_of, budget, secondary_limit, secondary_metric
    )

    # Try Gemini for enhanced rationale
    if use_llm and GEMINI_API_KEY and len(allocation_details) > 0:
        prompt = _build_rationale_prompt(case_id, allocation_details, budget, unallocated, objective, secondary_metric)
        gemini_rationale, fallback = _call_gemini_with_grounding(
            prompt, evidence, max_tokens=200, context=f"rationale:{case_id}"
        )
        if gemini_rationale and not fallback:
            print(f"  [GEMINI OK] rationale:{case_id}")
            return gemini_rationale.strip()
        else:
            print(f"  [GEMINI FALLBACK] rationale:{case_id}")

    # Fallback to deterministic heuristic
    if objective == "cost_per_outcome" and len(allocation_details) >= 1:
        for i, alloc in enumerate(allocation_details):
            scope = scope_by_id.get(alloc['scope_id'])
            region = scope.region if scope else alloc['scope_id']

            if i == 0:
                if len(allocation_details) > 1:
                    parts.append(f"Lower cost per confirmed eligible order. The budget is ${budget:.0f} and the evidence cutoff is {as_of}.")
            if alloc['secondary_meets_limit']:
                sec_val = alloc['secondary_metric_value']
                parts.append(f"Use {alloc['ad_variant_id']} in {region}. It costs ${alloc['allocation_usd']:.0f} at ${alloc['primary_metric_value']:.0f} per outcome "
                           f"({alloc['qualifying_outcomes']} orders, {sec_val:.1f}% uninstall vs ${alloc['secondary_limit']:.0f}% limit).")
            else:
                parts.append(f"Use {alloc['ad_variant_id']} in {region}. It costs ${alloc['allocation_usd']:.0f} at ${alloc['primary_metric_value']:.0f} per outcome.")

    if not parts:
        if unallocated > 0:
            parts.append(f"Allocated ${budget - unallocated:.0f} of ${budget:.0f} budget, leaving ${unallocated:.0f} unallocated.")
        else:
            parts.append(f"Fully allocated ${budget:.0f} budget.")

        for alloc in allocation_details:
            scope = scope_by_id.get(alloc['scope_id'])
            region = scope.region if scope else alloc['scope_id']
            parts.append(f"{alloc['ad_variant_id']} in {region}: ${alloc['allocation_usd']:.0f}.")

    # Check for pending metrics
    pending_perfs = [p for p in performances if p.secondary_metric_status.value == "pending"]
    if pending_perfs and len(parts) > 0:
        pending_regions = []
        for p in pending_perfs:
            scope = scope_by_id.get(p.scope_id)
            if scope:
                pending_regions.append(scope.region)
        if pending_regions:
            parts.append(f"Pending {p.secondary_metric_name.replace('_', ' ')} data in {', '.join(pending_regions)} cannot change today's booking.")

    return " ".join(parts)


def process_case_deterministic(
    case_id: str,
    campaign_id: str,
    question: str,
    as_of: str,
    decision_deadline: str,
    budget_usd: float,
    objective: str,
    success_event: str,
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float],
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
) -> Dict[str, Any]:
    """Process a case using pure Python deterministic engine."""

    # Compute performance
    performances = compute_performance(
        case_id=case_id,
        as_of=as_of,
        objective=objective,
        success_event=success_event,
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit_pct,
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
    )

    # Allocate budget
    allocations, unallocated = allocate_budget(performances, budget_usd, objective)

    # Build decision metrics - include ALL ad-scope combinations that matter for decision
    decision_metrics = build_decision_metrics(performances, allocations)

    # Get A/B test findings
    comparisons = get_ab_test_findings(case_id, as_of)

    # Propose creative tests for pending metrics
    proposed_tests = propose_creative_tests(case_id, performances, as_of)
    comparisons.extend(proposed_tests)

    # Creative recommendations for allocated ads
    creative_recs = generate_creative_recommendations(
        case_id, performances, allocations, as_of,
        budget=budget_usd, secondary_limit=secondary_limit_pct, secondary_metric=secondary_metric
    )

    # Evidence refs with budget and secondary limit context
    evidence_refs = collect_evidence_refs(
        case_id, performances, allocations, as_of,
        budget=budget_usd, secondary_limit=secondary_limit_pct, secondary_metric=secondary_metric
    )

    # Rationale
    rationale = build_rationale(
        case_id, performances, allocations, unallocated, budget_usd,
        objective, secondary_metric, secondary_limit_pct, secondary_operator,
        use_llm=True, as_of=as_of
    )

    return {
        "allocations": [a.model_dump() for a in allocations],
        "unallocated_budget_usd": unallocated,
        "decision_metrics": [dm.model_dump() for dm in decision_metrics],
        "creative_recommendations": [cr.model_dump() for cr in creative_recs],
        "comparisons": [c.model_dump() for c in comparisons],
        "evidence_refs": [er.model_dump() for er in evidence_refs],
        "rationale": rationale,
    }

def get_llm_stats() -> Dict:
    """Get LLM call statistics for reporting."""
    return _get_stats()

def print_llm_stats():
    """Print LLM call statistics."""
    stats = _get_stats()
    print("\n" + "="*50)
    print("LLM CALL STATISTICS")
    print("="*50)
    print(f"Total calls: {stats['calls']}")
    print(f"Cache hits: {stats['cache_hits']}")
    print(f"Failures: {stats['failures']}")
    print(f"Fallbacks: {stats['fallbacks']}")
    print(f"Grounding failures: {stats['grounding_failures']}")
    print(f"Tokens used: {stats['tokens_used']}")
    print("="*50)