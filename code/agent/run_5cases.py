#!/usr/bin/env python3
import os
import sys

# Reset stats
import engine
engine._llm_stats.update({
    "calls": 0,
    "cache_hits": 0,
    "failures": 0,
    "fallbacks": 0,
    "tokens_used": 0,
    "grounding_failures": 0,
})

import json
from pathlib import Path
import importlib

# Reload to ensure fresh import
importlib.reload(engine)
from engine import process_case_deterministic

# Import data loader
import loader

# Get sample cases
sample_path = Path('dataset/sample_marketing_requests.csv')
with open(sample_path, 'r') as f:
    import csv
    reader = csv.DictReader(f)
    sample_cases = [r['case_id'] for r in reader][:5]

print(f'Running 5 sample cases with fresh cache...\n')

# Clear cache
import shutil
cache_dir = Path('cache/llm')
if cache_dir.exists():
    shutil.rmtree(cache_dir)
cache_dir.mkdir(parents=True, exist_ok=True)

for i, case_id in enumerate(sample_cases):
    request_data = get_case_request(case_id)
    result = process_case_deterministic(
        case_id=request_data['case_id'],
        campaign_id=request_data['campaign_id'],
        question=request_data['question'],
        as_of=request_data['as_of'],
        decision_deadline=request_data['decision_deadline'],
        budget_usd=float(request_data['budget_usd']),
        objective=request_data['objective'],
        success_event=request_data['success_event'],
        outcome_value_usd=float(request_data['outcome_value_usd']) if request_data.get('outcome_value_usd') else None,
        incentive_cost_usd=float(request_data['incentive_cost_usd']) if request_data.get('incentive_cost_usd') else None,
        secondary_metric=request_data['secondary_metric'],
        secondary_operator=request_data['secondary_operator'],
        secondary_limit_pct=float(request_data['secondary_limit_pct']),
    )
    print(f'Processed {case_id}')

# Print stats
s = dict(_llm_stats)
print('\n' + '='*50)
print('LLM STATS (5 cases):')
print('='*50)
print(f'Total calls: {s["calls"]}')
print(f'Cache hits: {s["cache_hits"]}')
print(f'Failures: {s["failures"]}')
print(f'Fallbacks: {s["fallbacks"]}')
print(f'Grounding failures: {s.get("grounding_failures", 0)}')
print(f'Tokens used: {s["tokens_used"]}')

if s['calls'] > 0:
    fail_rate = s['failures'] / s['calls'] * 100
    print(f'\nFailure rate: {fail_rate:.1f}%')
    print(f'Target: failures under 10%')
else:
    print('\nNo API calls made (Gemini disabled or API key issue)')

print('\n' + '='*50)
print('TEST COMPLETE')