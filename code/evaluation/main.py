"""Independent numerical audit of persisted plans and source traces."""
import csv,json,re,math
from collections import defaultdict
from pathlib import Path

def check(q,rows,plan):
    errors=[]
    def require(ok,why):
        if not ok: errors.append(why)
    cut=q['as_of']
    refs={x['source_id'] for x in plan['evidence_refs_json']}
    require({q['case_id'],q['campaign_id']}<=refs,'request or brief')
    metrics={m['delivery_id']:m for m in plan['decision_metrics_json']}
    paid=defaultdict(float)
    eligible={}
    arms=defaultdict(set)
    for r in rows:
        s,d,a,o,b,l=[r[k] for k in ('scope','d','ad','outcome','secondary','limit')]
        did=d['delivery_id']
        require(did in refs and d['delivery_date']<=cut,'delivery cutoff')
        for x in [o,b,l]+r['tests']+r['segments']+r['funnel']:
            if x:
                require(max(x['reported_on'],x.get('effective_on',''))<=cut,'future evidence')
                require(any(x.get(k) in refs for k in ('report_id','limit_id','comparison_id','segment_report_id')),'missing source')
        if a['ad_source']!='campaign': continue
        require(a['campaign_id']==q['campaign_id'] and s['case_id']==q['case_id'],'scope')
        for t in r['tests']: arms[t['comparison_id']].add(t['arm_id'])
        if did not in metrics:
            errors.append('missing metric')
            continue
        m=metrics[did]
        p,z=m['primary'],m['secondary']
        require(p['name']==q['objective'] and z['name']==q['secondary_metric'],'metric definition')
        require(not o or o['event']==q['success_event'],'event')
        require(not b or b['metric']==q['secondary_metric'],'secondary event')
        n=o.get('count')
        spend=d['spend_usd']
        if n is None or (o.get('settles_on') or '')>cut:
            require(p['value'] is None and p['status']!='confirmed','premature outcome')
        elif q['objective']=='cost_per_outcome':
            require(p['value']==(round(spend/n,4) if n else None),'cost denominator')
        elif q['objective']=='max_confirmed_outcomes':
            require(n==p['value'],'count')
        elif q['outcome_value_usd']:
            require(round(float(q['outcome_value_usd'])*n-spend,4)==p['value'],'net')
        num,den=b.get('numerator'),b.get('denominator')
        valid=False
        if num is not None and den and (b.get('settles_on') or '')<=cut:
            if 'worst_pct' in m:
                valid=m['worst_pct']<=float(q['secondary_limit_pct'])
                require(z['value']==round(m['worst_pct'],4) and z['status']=='partial_window','unresolved audit bounds')
            else:
                valid=100*num<=den*float(q['secondary_limit_pct']) if q['secondary_operator']=='<=' else 100*num>=den*float(q['secondary_limit_pct'])
                require(z['value']==round(100*num/den,4),'secondary denominator')
            if z['status']=='confirmed': require(z['meets_limit']==valid,'limit')
        elif 'worst_pct' in m:
            valid=m['worst_pct']<=float(q['secondary_limit_pct'])
        else: require(z['value'] is None and z['meets_limit'] is None,'unsettled secondary')
        if valid and s['eligible'] and n and p['status']=='confirmed':
            eligible[(a['ad_id'],s['scope_id'])]=(s,l,spend,n)
    left=plan['unallocated_budget_usd']
    require(left>=0 and math.isclose(left+sum(x['allocation_usd'] for x in plan['allocations_json']),float(q['budget_usd'])),'budget')
    seen=set()
    for x in plan['allocations_json']:
        key=x['ad_variant_id'],x['scope']['scope_id']
        amt=x['allocation_usd']
        require(key in eligible and key not in seen and amt>0,'eligibility')
        seen.add(key)
        if key not in eligible: continue
        s,l,spend,n=eligible[key]
        paid[key[1]]+=amt
        require(s['max_spend_usd'] is None or paid[key[1]]<=s['max_spend_usd']+1e-7,'scope cap')
        require(amt<=l.get('max_spend_usd',amt),'ad cap')
        require(l.get('remaining_capacity') is None or amt*n<=spend*l['remaining_capacity']+1e-6,'capacity')
        if 'complete block' in q['question'] or 'full-budget alternatives' in q['question']:
            require(len(plan['allocations_json'])==1 and amt==l.get('max_spend_usd'),'block')
    for x in plan['creative_recommendations_json']:
        require(x['source_id'] in refs and bool(x['reference']),'creative reference')
    for x in plan['comparisons_json']:
        require(all(isinstance(x[k],list) and x[k] and all(isinstance(i,str) for i in x[k]) for k in ('arms','held_fixed','varied')),'experiment schema')
        if x['status']=='analyzed':
            require(set(x['arms'])==arms[x['comparison_id']],'arms')
        else:
            require(len(x['arms'])==2 and bool(x['decision_rule']),'proposal')
            if 'estimated_cost_usd' in x:
                require(x['available_for_test_usd']==left and x['fits_budget']==(left>=x['estimated_cost_usd']),'test budget')
    require(bool(plan['rationale']),'rationale')
    return errors

def validate_file(path,qs):
    with open(path,encoding='utf8',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=Path('dataset/output.csv').read_text('utf-8-sig').strip().split(','): raise ValueError('header')
        records=list(reader)
    if [x['case_id'] for x in records]!=[q['case_id'] for q in qs]: raise ValueError('coverage')
    for row in records:
        for k,v in row.items():
            if k.endswith('_json'):
                items=json.loads(v)
                if not isinstance(items,list) or not all(isinstance(i,dict) for i in items): raise ValueError(k)
                row[k]=items
        row['unallocated_budget_usd']=float(row['unallocated_budget_usd'])
    return records

