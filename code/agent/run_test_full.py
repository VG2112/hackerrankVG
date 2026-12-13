#!/usr/bin/env python3
import os
import sys
import json
import time
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from code.agent.engine import _llm_stats, process_case_deterministic
from code.data.loader import get_case_request

def run_cases(sample_size):
    # Get sample cases
    sample_path = Path('dataset/sample_marketing_requests.csv')
    with open(sample_path, 'r') as f:
        import csv
        reader = csv.DictReader(f)
        sample_cases = [r['case_id'] for r in reader][:sample_size]

    print(f'\nRunning {len(sample_cases)} cases...\n')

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
        if i % 5 == 0:
            print(f'  Completed {i+1}/{len(sample_cases)}: {case_id}')
        time.sleep(1.0)  # Rate limit delay

    return len(sample_cases)

def print_stats(label):
    s = dict(_llm_stats)
    print(f'\n{label}')
    print(f'  Total calls: {s["calls"]}')
    print(f'  Cache hits: {s["cache_hits"]}')
    print(f'  Failures: {s["failures"]}')
    print(f'  Fallbacks: {s["fallbacks"]}')
    print(f'  Grounding failures: {s.get("grounding_failures", 0)}')
    print(f'  Tokens used: {s["tokens_used"]}')

    if s['calls'] > 0:
        fail_rate = s['failures'] / s['calls'] * 100
        print(f'  Failure rate: {fail_rate:.1f}%')
        print(f'  PASS' if fail_rate < 10 else '  FAIL (target < 10%)')

if __name__ == '__main__':
    print('='*50)
    print('TEST: 5 CASES')
    print('='*50)

    run_cases(5)
    print_stats('After 5 cases:')

    print('\n' + '='*50)
    print('TEST: 20 CASES')
    print('='*50)

    run_cases(20)
    print_stats('After 20 cases:')