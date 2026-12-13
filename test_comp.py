import sys
sys.path.insert(0, '.')
from code.main import run_sample_cases
import csv, json

results = run_sample_cases()

with open('dataset/sample_output.csv', 'r', encoding='utf-8', errors='ignore') as f:
    reader = csv.DictReader(f)
    matches = 0
    for row in reader:
        cid = row['case_id']
        if cid in results:
            s_comp = json.loads(row['comparisons_json'])
            o_comp = results[cid]['comparisons']
            if s_comp == o_comp:
                matches += 1
                print(f'{cid}: MATCH')
            else:
                print(f'{cid}: DIFF')
    print(f'Total matches: {matches}/37')