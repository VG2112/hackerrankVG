import sys
sys.path.insert(0, '.')
from code.main import run_all_cases

results = run_all_cases()

multi_alloc = 0
total_alloc = 0
for cid, result in results.items():
    n = len(result['allocations'])
    total_alloc += n
    if n > 1:
        multi_alloc += 1
        print(f'{cid}: {n} allocations')
        for a in result['allocations']:
            print(f'  {a}')

print(f'\nTotal cases: {len(results)}')
print(f'Cases with >1 allocation: {multi_alloc}')
print(f'Total allocations: {total_alloc}')