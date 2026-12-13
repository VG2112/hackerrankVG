import re, math
from datetime import date,timedelta,datetime
from collections import defaultdict

def feasibility(q,rows,left):
    note=' '.join(dict.fromkeys(r['limit'].get('reason','') for r in rows))
    question=q['question']
    text=question+' '+note
    quotes=[]
    def day(s):
        return date.fromisoformat(s) if '-' in s else datetime.strptime(s+' '+q['as_of'][:4],'%B %d %Y').date()
    if 'day zero' in note:
        pattern=r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December) \d+|\d{4}-\d\d-\d\d'
        start=day(re.search(pattern,note)[0])
        deadline=day(re.search(pattern,question)[0])
        def slot(name,cost,n,capacity,daily):
            finish=start+timedelta(days=math.ceil(n/daily)+2)
            quotes.append(dict(slot=name,estimated_cost_usd=cost,sample_per_arm=n,available_per_arm=capacity,
                daily_per_arm=daily,inventory_ok=capacity>=n,result_date=str(finish),fits_deadline=finish<=deadline))
        if 'Standard costs' in note:
            for name,part in re.findall(r'(Standard|Accelerated) costs ([^.]+)',note):
                cost,n,a,b=map(int,re.findall(r'\d+',part))
                slot(name,cost,n,a if part.index('has')<part.index('deliver') else b,b if part.index('has')<part.index('deliver') else a)
        else:
            n,cap,daily=map(int,re.findall(r'\d+',note.split('Each arm must book' if 'Each arm' in note else 'slot takes')[1].split('.')[0]))
            prices=list(map(int,re.findall(r'\$(\d+)',note)))
            slot('signed',prices[0]+sum(prices),n,cap,daily)
    else:
        price=re.search(r'\$(\d+)(?: of media)?(?: for each arm| per arm|-per-arm)',question)
        fee=re.search(r'one-time \$(\d+)',question)
        if price: quotes.append(dict(estimated_cost_usd=2*int(price[1])+(int(fee[1]) if fee else 0)))
    for t in quotes:
        t.update(available_for_test_usd=left,fits_budget=left>=t['estimated_cost_usd'])
    return sorted(quotes,key=lambda t:(t['fits_budget'] and t.get('inventory_ok',True) and t.get('fits_deadline',True),t.get('sample_per_arm',0)),reverse=True)

def completed(rows,q):
    groups=defaultdict(lambda:defaultdict(list))
    for r in rows:
        for t in r['tests']:
            groups[t['comparison_id']][t['arm_id']].append((r,t))
    result=[]
    for cid,arms in groups.items():
        if len(arms)<2: continue
        from review import poolable
        findings=[]
        for arm,pairs in arms.items():
            ids=[r['d']['delivery_id'] for r,t in pairs]
            if not poolable([r for r,t in pairs]):
                findings.append(dict(arm=arm,deliveries=ids,spend_usd=round(sum(r['d']['spend_usd'] for r,t in pairs),2),
                    outcomes=None,primary=None,secondary_pct=None,meets_limit=None,
                    reason=pairs[0][1]['assignment_method'],components=[r['calc']['metric'] for r,t in pairs]))
                continue
            spend=round(sum(r['d']['spend_usd'] for r,t in pairs),2)
            ms=[r['calc']['metric'] for r,t in pairs]
            counts=[m['qualifying_outcomes'] for m in ms]
            n=sum(counts) if None not in counts else None
            primary=ms[0]['primary']['value']
            if len(ms)>1: primary=round(spend/n,4) if n and q['objective']=='cost_per_outcome' else n
            sec=[r['secondary'] for r,t in pairs]
            a=b=rate=passed=None
            if all(m['secondary']['status']=='confirmed' for m in ms) and len({(s['metric'],s['window_days']) for s in sec})==1:
                a=sum(s['numerator'] for s in sec)
                b=sum(s['denominator'] for s in sec)
                rate=100*a/b
                passed=rate<=float(q['secondary_limit_pct']) if q['secondary_operator']=='<=' else rate>=float(q['secondary_limit_pct'])
            findings.append(dict(arm=arm,deliveries=ids,spend_usd=spend,outcomes=n,primary=primary,numerator=a,denominator=b,
                secondary_pct=round(rate,4) if rate is not None else None,meets_limit=passed,
                statuses=[[m['primary']['status'],m['secondary']['status']] for m in ms]))
        designs=[v[0][1] for v in arms.values()]
        result.append(dict(status='analyzed',comparison_id=cid,arms=list(arms),varied=[t['changed_element'] for t in designs],
            held_fixed=[designs[0]['held_fixed']],arm_results=findings,
            finding=' '.join(f['reason'] for f in findings if 'reason' in f)+' '+' '.join(f"{f['arm']} spent ${f['spend_usd']} for {f['outcomes'] if f['outcomes'] is not None else 'unresolved'} outcomes, {q['objective']} {f['primary'] if f['primary'] is not None else 'undetermined'}, secondary "+(f"{f['secondary_pct']}% ({'pass' if f['meets_limit'] else 'fail'})." if f['secondary_pct'] is not None else 'unresolved.') for f in findings)))
    return result


