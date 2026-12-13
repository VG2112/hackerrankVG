import csv, re, sqlite3, json
import math
from collections import defaultdict
from pathlib import Path
from functools import lru_cache

DATA=Path('dataset')
def read(name):
    with open(DATA/name,encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

@lru_cache(None)
def table(name,index):
    result=defaultdict(list)
    with sqlite3.connect(f'file:dataset/{name}.sqlite?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        for row in db.execute('select * from '+name):
            result[row[index]].append(dict(row))
    return result

briefs={}
for p in DATA.joinpath('campaign_briefs').glob('*.md'):
    body=p.read_text('utf8')
    briefs[re.search(r'campaign_\d+',body)[0]]=body

def latest(rows,cut):
    return max((x for x in rows if x['reported_on']<=cut and x.get('effective_on','')<=cut),
               key=lambda x:(x.get('effective_on',''),x['reported_on'],x.get('window_days') or 0),default={})

def evidence(q):
    cut=q['as_of']
    rows=[]
    named=set(re.findall(r'delivery_\d+',q['question']))
    scopes=list(table('case_scopes','case_id')[q['case_id']])
    for s in table('case_scopes','case_id')[None]:
        for d in table('delivery_report','scope_id')[s['scope_id']]:
            a=table('ads','ad_id')[d['ad_id']][0]
            if d['delivery_id'] in named or (not named and a['campaign_id']==q['campaign_id'] and a['brand'].lower() in q['question'].lower()):
                scopes.append(s)
                break
    for s in scopes:
        sid=s['scope_id']
        for d in table('delivery_report','scope_id')[sid]:
            if (not s['case_id'] and named and d['delivery_id'] not in named) or d['delivery_date']>cut: continue
            aid=d['ad_id']
            ad=table('ads','ad_id')[aid][0]
            def visible(t):
                return [r for r in table(t,'delivery_id')[d['delivery_id']] if r['reported_on']<=cut]
            outcomes=visible('outcome_reports')
            peer=ad['ad_source']!='campaign'
            o=latest([r for r in outcomes if r['stage']=='outcome' and 'operational dashboard' not in (r['measurement_definition'] or '').lower() and (peer or r['event']==q['success_event'])],cut)
            sec=visible('secondary_reports')
            b=latest([r for r in sec if peer or r['metric']==q['secondary_metric']],cut)
            lim=latest([r for r in table('ad_limits','scope_id')[sid] if r['ad_id']==aid],cut)
            rows.append(dict(scope=s,ad=ad,d=d,outcome=o,secondary=b,limit=lim,
                        funnel=[r for r in outcomes if r['stage']=='funnel'],
                        tests=visible('ab_tests'),segments=visible('video_segment_metrics')))
    return rows

def status(report,field,cut):
    if not report: return 'unavailable'
    if (report.get('settles_on') or '')>cut:
        return 'pending' if report[field] is None else 'partial_window'
    return 'confirmed' if report[field] is not None else 'unavailable'

def analyze(q,r):
    s,ad,d,o,b,l=(r[k] for k in ('scope','ad','d','outcome','secondary','limit'))
    a=ad['ad_id']
    spend=d['spend_usd']
    obj=q['objective']
    question=q['question']
    limit=float(q['secondary_limit_pct'])
    op=q['secondary_operator']
    ps=status(o,'count',q['as_of'])
    ss=status(b,'numerator',q['as_of'])
    count=o.get('count') if ps=='confirmed' else None
    den=b.get('denominator')
    if ss=='confirmed' and not den: ss='unavailable'
    rate=b['numerator']*100/den if ss in ('confirmed','partial_window') and den else None
    passes=(rate<=limit if op=='<=' else rate>=limit) if ss=='confirmed' else None
    if 'seven_day' in q['secondary_metric'] and b and b['window_days']<7:
        ss,passes='partial_window',None
    audit=re.search(r'records (\d+) misroutes among the (\d+) adjudicated',question)
    extra={}
    fixed_cohort=re.search(r'fixed\s+(\d+)[- ]checkout cohort',question,re.I)
    spanish_row=(s.get('language') or '').lower().startswith('es')
    if audit and fixed_cohort and spanish_row:
        low,done=map(int,audit.groups())
        total=int(fixed_cohort[1])
        if done<=total:
            unresolved=total-done
            best=100*low/total
            worst=100*(low+unresolved)/total
            extra.update(best_pct=round(best,4),worst_pct=round(worst,4),
                         tolerable_additional=math.floor(limit*total/100+1e-9)-low,
                         adjudicated_misroutes=low,adjudicated_checkouts=done,
                         cohort_checkouts=total,unresolved_checkouts=unresolved)
            rate=worst
            ss='partial_window' if unresolved else 'confirmed'
            passes=worst<=limit+1e-9
    unit=float(q['outcome_value_usd'] or 0)
    terms=re.search(r'Contribution is \$([\d.]+)',l.get('reason',''))
    prices=dict((k,float(v)) for v,k in re.findall(r'\$([\d.]+)(?: per qualifying unit)? for (ad_\d+)',question))
    unit=prices.get(a,float(terms[1]) if terms else unit)-float(q['incentive_cost_usd'] or 0)
    val=None
    if count is not None:
        if obj=='cost_per_outcome': val=spend/count if count else None
        elif obj=='net_value': val=count*unit-spend if unit else None
        else: val=count
    if val is None and ps=='confirmed': ps='unavailable'
    budget=float(q['budget_usd'])
    cap=min(budget,l.get('max_spend_usd',budget),s['max_spend_usd'] if s['max_spend_usd'] is not None else budget)
    if l.get('remaining_capacity') is not None and count:
        cap=min(cap,l['remaining_capacity']*spend/count)
    minimum=re.search(r'at least (\d+) confirmed outcomes',question)
    score=(val if obj=='net_value' else count or 0) or 0
    score=score/spend if spend else 0
    fixed='complete block' in question or 'full-budget alternatives' in question
    if fixed:
        price=l.get('max_spend_usd',budget)
        projected=int(price*(count or 0)//spend) if spend else 0
        score=round(projected*unit-price,2) if obj=='net_value' else projected
        extra.update(projected_count=projected,projected_objective=score)
        if cap<price: cap=0
    ok=bool(s['eligible'] and ad['ad_source']=='campaign' and ad['campaign_id']==q['campaign_id']
            and passes and ps=='confirmed' and score>0 and cap>0 and count and
            (not minimum or count>=int(minimum[1])))
    metric=dict(ad_variant_id=a,scope=dict(scope_id=s['scope_id']),spend_usd=spend,qualifying_outcomes=count,
        primary=dict(name=obj,value=round(val,4) if val is not None else None,status=ps,unit='count' if obj=='max_confirmed_outcomes' else 'USD'),
        secondary=dict(name=q['secondary_metric'],value=round(rate,4) if rate is not None else None,status=ss,
        unit='percent',operator=op,limit=limit,meets_limit=passes),**extra)
    return dict(metric=metric,score=score,cap=int(cap*100+1e-7)/100,ok=ok,fixed=fixed)

def allocate(q,rows,exclude=()):
    left=float(q['budget_usd'])
    used=defaultdict(float)
    placed=set()
    out=[]
    for r in sorted(rows,key=lambda r:-r['calc']['score']):
        c=r['calc']
        if not c['ok'] or r['d']['delivery_id'] in exclude: continue
        sid=r['scope']['scope_id']
        key=(r['ad']['ad_id'],sid)
        if key in placed: continue
        cap=r['scope']['max_spend_usd']
        amount=round(min(left,c['cap'],(cap if cap is not None else left)-used[sid]),2)
        if amount<=0: continue
        out.append(dict(ad_variant_id=r['ad']['ad_id'],scope=dict(scope_id=sid),allocation_usd=amount))
        placed.add(key)
        used[sid]+=amount
        left=round(left-amount,2)
        if c['fixed']: break
    return out,left

def prepare(q):
    rows=evidence(q)
    for r in rows: r['calc']=analyze(q,r)
    return rows



