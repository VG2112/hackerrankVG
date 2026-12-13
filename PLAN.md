# Implementation Plan: HackerRank Orchestrate December 2026

## Architecture Overview

```
code/
├── main.py                    # Entry point - runs all cases, writes output.csv
├── agent/
│   ├── __init__.py
│   ├── tools.py               # Tool implementations (get_brief, query_performance, etc.)
│   ├── agent.py               # Main agent class with LLM loop
│   ├── models.py              # Pydantic models for structured output
│   └── prompts.py             # System prompts and tool schemas
├── data/
│   ├── __init__.py
│   ├── loader.py              # Database connection and query helpers
│   └── queries.py             # SQL queries for each data type
├── evaluator/
│   ├── __init__.py
│   ├── evaluator.py           # Evaluates agent decisions
│   └── checks.py              # Individual validation checks
└── utils/
    ├── __init__.py
    ├── cache.py               # Caching for API calls and DB queries
    └── cost_tracker.py        # Token usage tracking
```

## Tool Design (5 Tools)

### 1. get_brief(campaign_id, as_of)
Returns campaign brief from campaign_briefs/{campaign_id}.md

### 2. query_performance(case_id, as_of, metrics=None, scopes=None)
Returns performance data for eligible scopes in a case:
- Joins delivery_report -> outcome_reports -> secondary_reports
- Filters by as_of (reported_on <= as_of for confirmed, settles_on <= as_of for pending)
- Computes primary metric (cost_per_outcome, max_confirmed_outcomes, net_value)
- Computes secondary metric with limit check
- Returns structured data per (ad_variant_id, scope_id)

### 3. get_scopes_and_limits(case_id, as_of)
Returns eligible scopes with max_spend_usd from case_scopes and ad_limits

### 4. get_ab_tests(case_id, as_of)
Returns completed A/B tests (reported_on <= as_of) relevant to the case

### 5. inspect_creative(ad_variant_id, element=None)
Returns creative details (copy, CTA, media_path). For video, returns video_segment_metrics if available.

## Agent Logic

1. Parse request: case_id, campaign_id, question, as_of, budget, objective, secondary metric/limit
2. Get brief, scopes & limits, performance data, A/B tests
3. Filter to eligible scopes (eligible=1, max_spend_usd > 0)
4. For each (ad, scope): compute primary metric, check secondary limit
5. Rank by primary metric (minimize cost_per_outcome, maximize outcomes/value)
6. Allocate budget respecting:
   - Scope max_spend_usd
   - Ad limits (max_spend_usd, remaining_capacity)
   - Secondary metric limit (meets_limit must be true or null with pending)
   - Total budget
7. Generate creative recommendations from A/B findings or video segment analysis
8. Propose future A/B tests where evidence is insufficient
9. Output structured JSON for all required fields

## Evaluation Logic

For each case_id in sample_output.csv:
1. Run agent to get output
2. Compare against sample_output.csv (ground truth)
3. Check:
   - Evidence retrieval: correct brief, scopes, deliveries, reports by as_of
   - Reasoning: metrics calculated correctly, creative claims supported
   - Decision: respects eligibility, budget, secondary limit, allocations reconcile
4. Write verdict to evaluation/evaluation.md

## Token Tracking

- Wrap all LLM calls to count input/output tokens
- Track per-model usage
- Write evaluation/usage_report.md

## Implementation Order

1. Data layer (loader.py, queries.py)
2. Tool implementations (tools.py)
3. Agent core (agent.py, models.py, prompts.py)
4. Main loop (main.py)
5. Evaluator (evaluator.py, checks.py)
6. Cost tracking (cost_tracker.py)
7. Testing against sample_output.csv
8. Full 500-case run
9. Generate code.zip, output.csv