import sys
sys.path.insert(0, '.')
from code.main import run_sample_cases
import csv
import json

results = run_sample_cases()

with open('dataset/sample_output.csv', 'r', encoding='utf-8', errors='ignore') as f:
    reader = csv.DictReader(f)

    total = 0
    matches = {'allocations': 0, 'unallocated': 0, 'decision_metrics': 0, 'creative': 0, 'comparisons': 0, 'evidence_refs': 0, 'rationale': 0}

    for row in reader:
        total += 1
        cid = row['case_id']
        if cid not in results:
            print(f'{cid}: MISSING')
            continue

        o = results[cid]

        # Allocations
        s_alloc = json.loads(row['allocations_json'])
        if s_alloc == o['allocations']:
            matches['allocations'] += 1
        else:
            print(f'{cid}: ALLOCATIONS MISMATCH')

        # Unallocated
        s_unalloc = float(row['unallocated_budget_usd'])
        if abs(s_unalloc - o['unallocated_budget_usd']) < 0.01:
            matches['unallocated'] += 1
        else:
            print(f'{cid}: UNALLOCATED MISMATCH (sample={s_unalloc}, ours={o["unallocated_budget_usd"]})')

        # Decision metrics
        s_dm = json.loads(row['decision_metrics_json'])
        if s_dm == o['decision_metrics']:
            matches['decision_metrics'] += 1
        else:
            print(f'{cid}: DECISION_METRICS MISMATCH')

        # Creative recos
        s_creative = json.loads(row['creative_recommendations_json'])
        if s_creative == o['creative_recommendations']:
            matches['creative'] += 1
        else:
            print(f'{cid}: CREATIVE MISMATCH (sample={len(s_creative)}, ours={len(o["creative_recommendations"])})')

        # Comparisons
        s_comp = json.loads(row['comparisons_json'])
        if s_comp == o['comparisons']:
            matches['comparisons'] += 1
        else:
            print(f'{cid}: COMPARISONS MISMATCH (sample={len(s_comp)}, ours={len(o["comparisons"])})')

        # Evidence refs
        s_ev = json.loads(row['evidence_refs_json'])
        if s_ev == o['evidence_refs']:
            matches['evidence_refs'] += 1
        else:
            print(f'{cid}: EVIDENCE_REFS MISMATCH (sample={len(s_ev)}, ours={len(o["evidence_refs"])})')

        # Rationale
        if row['rationale'] == o['rationale']:
            matches['rationale'] += 1
        else:
            print(f'{cid}: RATIONALE MISMATCH')

    print(f'\n=== FIELD-BY-FIELD MATCH RATES (out of {total}) ===')
    for field, count in matches.items():
        print(f'{field}: {count}/{total} ({100*count/total:.1f}%)')