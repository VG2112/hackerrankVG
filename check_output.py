#!/usr/bin/env python3
import csv
import json

with open('output.csv', 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    has_creative = 0
    has_comparisons = 0
    total = 0

    for row in reader:
        total += 1
        recos = json.loads(row['creative_recommendations_json']) if row['creative_recommendations_json'] else []
        comps = json.loads(row['comparisons_json']) if row['comparisons_json'] else []
        if recos:
            has_creative += 1
        if comps:
            has_comparisons += 1

print(f'Total cases: {total}')
print(f'Cases with creative_recommendations: {has_creative}')
print(f'Cases with comparisons: {has_comparisons}')

# Check sample_output.csv for comparison
with open('dataset/sample_output.csv', 'r', encoding='utf-8', errors='ignore') as f:
    reader = csv.DictReader(f)
    sample_creative = 0
    sample_comparisons = 0

    for row in reader:
        recos = json.loads(row['creative_recommendations_json']) if row['creative_recommendations_json'] else []
        comps = json.loads(row['comparisons_json']) if row['comparisons_json'] else []
        if recos:
            sample_creative += 1
        if comps:
            sample_comparisons += 1

print(f'Sample cases with creative_recommendations: {sample_creative}')
print(f'Sample cases with comparisons: {sample_comparisons}')