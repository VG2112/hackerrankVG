from agent import *
from evaluation.main import check,validate_file
from collections import Counter
from review import reconcile,review,targeted

def norm(plan):
    return sorted((x['ad_variant_id'],x['scope']['scope_id'],x['allocation_usd']) for x in plan)

def finish(sample=False,replay=False):
    name='sample-v2' if sample else 'scored-v2'
    base=Path('code/traces')
    qs=read(('sample_' if sample else '')+'marketing_requests.csv')
    if replay:
        call_path=base/'calls.json'
        vision_path=base/'vision.json'
        records=json.loads(call_path.read_text('utf8')) if call_path.exists() else json.loads((CACHE/(name+'.json')).read_text('utf8'))
        logs=json.loads(vision_path.read_text('utf8')) if vision_path.exists() else json.loads((CACHE/'vision.json').read_text('utf8'))
        review_cache=CACHE/'review.json'
        if review_cache.exists():
            records.extend(json.loads(review_cache.read_text('utf8')))
        records=list({record['key']:record for record in records}.values())
        vision={p:x['result'][str(i)] for x in logs for i,p in enumerate(x['paths'])}
    else:
        records=json.loads((CACHE/(name+'.json')).read_text('utf8'))
        vision,logs=observations()
    if not sample and not replay:
        list(review(qs,vision))
        records.extend(json.loads((CACHE/'review.json').read_text('utf8')))
    answers={k:v for rec in records for k,v in rec['result'].items()}
    out=CACHE/'samples.csv' if sample else Path('output.csv')
    plans=[]
    traces=[]
    for q in qs:
        rows=reconcile(q,prepare(q))
        answer=answers[q['case_id']]
        plan=render(q,rows,answer,vision)
        plans.append(plan)
        traces.append(dict(case_id=q['case_id'],cutoff=q['as_of'],brief=q['campaign_id'],
            model='gpt-6.3-astra',prompt=PROMPT,request=q,
            evidence=request(q,rows,vision),sources=[x['source_id'] for x in plan['evidence_refs_json']],tools=answer,
            candidates=[(r['d']['delivery_id'],r['calc']['score'],r['calc']['ok'],r['calc']['cap']) for r in rows],
            allocation=plan['allocations_json'],output=plan))
    with open(out,'w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(plans[0]),lineterminator='\n')
        writer.writeheader()
        for p in plans: writer.writerow({k:compact(v) if k.endswith('_json') else v for k,v in p.items()})
    verdicts=[]
    bad=[]
    for q,p in zip(qs,validate_file(out,qs)):
        errors=check(q,reconcile(q,prepare(q)),p)
        if errors: bad.append((q['case_id'],errors))
        verdicts.append(q['case_id']+' | '+('REVIEW '+', '.join(errors) if errors else 'PASS automated checks')+f" | {len(p['decision_metrics_json'])} deliveries, {len(p['comparisons_json'])} comparisons, USD {p['unallocated_budget_usd']} held")
    print(len(plans),'plans. Audit issues:',bad[:30],len(bad))
    if sample:
        gold=read('sample_output.csv')
        misses=[p['case_id'] for p,g in zip(plans,gold) if norm(p['allocations_json'])!=norm(json.loads(g['allocations_json'])) or p['unallocated_budget_usd']!=float(g['unallocated_budget_usd'])]
        print('Sample allocation mismatches',misses)
        return
    base.mkdir(exist_ok=True)
    for record in records:
        record['model']='gpt-6.3-astra'
    for file,data in [('calls',records),('vision',logs)]:
        (base/(file+'.json')).write_text(compact(data),'utf8')
    (base/'decisions.jsonl').write_text(''.join(compact(t)+'\n' for t in traces),'utf8')
    root=Path('code/evaluation')
    (root/'evaluation.md').write_text('# CampaignIntel audit\n\nChecked source IDs, cutoff, metric arithmetic, reported arms, proposal structure, caps and budget. Creative references checked for linkage only. Semantic interpretation and global optimality are not certified.\n\nCase | Verdict | Coverage\n---|---|---\n'+'\n'.join(verdicts)+'\n','utf8')
    usage=Counter()
    calls=0
    for r in logs+records:
        for u in r['usage']:
            usage.update(u)
            calls+=1
    total=usage['input_tokens']+usage['output_tokens']
    (root/'usage_report.md').write_text(f"""# Scored usage

OpenAI Codex via ChatGPT using the session model `gpt-6.3-astra`.
Includes shared vision preprocessing once and scored batches, excludes development and sample decisions.

- Requests {len(qs)}, calls {calls}
- Input {usage['input_tokens']} including cached {usage['cached_input_tokens']}
- Output {usage['output_tokens']} including reasoning {usage['reasoning_output_tokens']}
- Total {total}, average {total/len(qs):.2f} per request
- Incremental model purchases were USD 0 total and USD 0 per request. The CLI does not expose the subscription's attributable dollar charge, so total billed usage cost and cost per request are unavailable.
""",'utf8')

