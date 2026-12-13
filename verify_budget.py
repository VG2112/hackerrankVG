import sys
sys.path.insert(0, '.')
from code.main import run_all_cases

results = run_all_cases()

ok = 0
fail = 0
for cid, result in results.items():
    total = sum(a['allocation_usd'] for a in result['allocations'])
    unalloc = result['unallocated_budget_usd']
    import csv
    with open('dataset/marketing_requests.csv') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['case_id'] == cid:
                budget = float(row['budget_usd'])
                break
    if abs(total + unalloc - budget) < 0.01:
        ok += 1
    else:
        fail += 1
        print(f'{cid}: FAIL budget {total+unalloc} vs {budget}')

print(f'Budget reconciliation: {ok}/{ok+fail} pass')