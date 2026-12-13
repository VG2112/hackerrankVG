import sys
sys.path.insert(0, '.')
from code.main import run_sample_cases
import csv
import json

results = run_sample_cases()

with open('dataset/sample_output.csv', 'r', encoding='utf-8', errors='ignore') as f:
    reader = csv.DictReader(f)
    matches = 0
    total = 0
    for row in reader:
        total += 1
        cid = row['case_id']
        if cid not in results:
            print(f'{cid}: MISSING')
            continue
        s_alloc = {(a['ad_variant_id'], a['scope']['scope_id']): round(a['allocation_usd'], 2) for a in json.loads(row['allocations_json'])}
        o_alloc = {(a['ad_variant_id'], a['scope']['scope_id']): round(a['allocation_usd'], 2) for a in results[cid]['allocations']}
        if s_alloc == o_alloc:
            print(f'{cid}: MATCH')
            matches += 1
        else:
            print(f'{cid}: MISMATCH')
            print(f'  Sample: {s_alloc}')
            print(f'  Ours:   {o_alloc}')
    print(f'\nTotal: {matches}/{total} ({100*matches/total:.1f}%)')