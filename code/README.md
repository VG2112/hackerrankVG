# Marketing Allocation Agent

A deterministic Python agent for marketing budget allocation decisions.

## Architecture

### Core Engine (`code/agent/engine.py`)
Pure Python, deterministic decision engine that:
- Computes per-ad performance metrics from delivery, outcome, and secondary reports
- Filters by `as_of` date cutoff (no data leakage)
- Checks secondary metric limits against specified constraints
- Allocates budget respecting scope caps and ad-specific limits
- Produces exact budget reconciliation (allocated + unallocated = budget)

### Data Layer (`code/data/loader.py`)
Database access layer for all SQLite databases:
- `case_scopes.sqlite` - Scope definitions, eligibility, max spend
- `delivery_report.sqlite` - Ad delivery data (impressions, spend, clicks)
- `outcome_reports.sqlite` - Qualifying outcomes (success events)
- `secondary_reports.sqlite` - Secondary metrics (rates, limits)
- `ab_tests.sqlite` - Completed A/B tests
- `ad_limits.sqlite` - Ad-specific spend limits

### Evaluation (`code/evaluator/`)
- `checks.py` - Individual validation checks
- `main.py` - Evaluation runner

## Deterministic vs LLM Components

### Pure Python (Deterministic)
- Metric computation (cost_per_outcome, max_confirmed_outcomes, net_value)
- Secondary metric limit checking
- Scope eligibility filtering
- Budget allocation with constraint satisfaction
- Evidence reference collection

### No External API Calls Required
This agent uses pure Python/SQLite for all decision-making. No LLM calls are required for the core functionality. This design:
- Eliminates API key requirements
- Ensures full reproducibility
- Provides sub-second per-case processing
- Enables resume-from-cache support

## Installation

```bash
pip install pydantic
```

## Running

### Sample Cases (37)
```bash
PYTHONPATH=. python code/main.py --sample --output output_sample.csv --compare
```

### All Cases (500)
```bash
PYTHONPATH=. python code/main.py --output output.csv
```

### Evaluation
```bash
PYTHONPATH=. python code/evaluator/main.py --output output.csv
```

## Output Format

Generates `output.csv` with columns:
- `case_id`
- `allocations_json` - List of {ad_variant_id, scope_id, allocation_usd}
- `unallocated_budget_usd`
- `decision_metrics_json` - Primary/secondary metrics for each allocation
- `creative_recommendations_json`
- `comparisons_json` - A/B test findings and proposals
- `evidence_refs_json` - Source IDs citing evidence
- `rationale` - Brief explanation

## Key Design Decisions

1. **Per-scope allocation**: Each scope gets the best eligible ad, maximizing efficiency
2. **Secondary metric filtering**: Only confirmed pass (not pending) options are funded
3. **Exact budget reconciliation**: Allocations sum to budget - unallocated
4. **Cache-based resume**: Results cached to `code/cache/` for crash recovery
5. **No hardcoded answers**: All decisions from data analysis, not case-specific rules

## Performance
- ~100ms per case
- Full 500-case run in ~60 seconds
- Minimal memory footprint (streaming SQLite queries)