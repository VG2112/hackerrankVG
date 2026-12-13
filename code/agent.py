from evidence import *
from experiments import completed,feasibility
from model import infer,compact,CACHE

PROMPT="""You are a marketing analyst calling tools. Each case independently returns an object:
{"why":"brief specific client answer","exclude":[],"creative":["ad_id","element","reference","change"],"test":["control","challenger","single varied factor","controls","decision rule"]}.
Only why required. Use exclude tool with delivery IDs ONLY when mandatory creative, measurement, or request rules disqualify an otherwise bookable option. Allocation tool reranks remaining eligible choices. Default [].
Answer every special question concisely including numerical comparisons, caveats and evidence needed to change decision. Explain draft spend, avoid unsupported causal claims. Peer evidence never funds client. Distinguish full ads vs isolated factors. For proposed tests or creative questions call creative tool with exact copy or visible detail (time in seconds for video from supplied observations within actual played bounds), and test tool where requested or useful. Include actual alternative wording, controls and switch criterion. Never invent visuals, names, audio, dates or IDs. Omit irrelevant optional keys. No markdown.
Delivery arrays = [ad,scope,spend,qualifying count,secondary numerator,denominator,days,settlement,primary value,secondary %,pass,ad cap,terms,impressions,clicks,interactions,funnel events,segments(start ms,end ms,initial,final,CTA),experiment,projections]. Scope arrays = [region,eligible,cap,audience,language,channel,os]. Catalog arrays = [brand,copy,CTA,visual]."""
def observations():
    logs=json.loads((CACHE/'vision.json').read_text('utf8'))
    return {p:x['result'][str(i)] for x in logs for i,p in enumerate(x['paths'])},logs

def request(q,rows,vision):
    from review import reconcile
    rows=reconcile(q,rows)
    rows=reconcile(q,rows)
    plan,left=allocate(q,rows)
    scopes,ads,delivery={},{},{}
    for r in rows:
        s,a,d,o,b,l,c=[r[k] for k in ('scope','ad','d','outcome','secondary','limit','calc')]
        sid=s['scope_id']
        aid=a['ad_id']
        scopes[sid]=[s[k] for k in ('region','eligible','max_spend_usd','audience','language','channel','os')]
        ads[aid]=[a['brand'],a['ad_copy'],a['cta'],vision.get(a['media_path'])]
        m=c['metric']
        delivery[d['delivery_id']]=[aid,sid,d['spend_usd'],o.get('count'),b.get('numerator'),b.get('denominator'),
            b.get('window_days'),b.get('settles_on') or o.get('settles_on'),m['primary']['value'],m['secondary']['value'],
            m['secondary']['meets_limit'],l.get('max_spend_usd'),l.get('reason'),d['impressions'],d['clicks'],d['interactions'],
            {x['event']:x['count'] for x in r['funnel']},[[x[k] for k in ('segment_start_ms','segment_end_ms','playbacks_at_start','playbacks_at_end','cta_clicks')] for x in r['segments']],
            [[x['comparison_id'],x['arm_id'],x['changed_element'],x['held_fixed']] for x in r['tests']],
            {k:v for k,v in m.items() if k.endswith('_pct') or k.startswith('projected')}]
        if a['ad_source']=='peer': delivery[d['delivery_id']].append(['peer',o.get('event'),o.get('measurement_definition'),b.get('metric')])
    return dict(request=q,goal=briefs[q['campaign_id']].split('## Success criteria')[-1].split('## Budget')[0],
        scopes=scopes,catalog=ads,deliveries=delivery,draft=plan,balance=left,quotes=feasibility(q,rows,left))

def run_batches(qs,size,vision):
    from concurrent.futures import ThreadPoolExecutor
    cache=CACHE/('sample-v2.json' if len(qs)==37 else 'scored-v2.json')
    prior=json.loads(cache.read_text('utf8')) if cache.exists() else []
    done={key for record in prior for key in record.get('result',{})}
    pending=[q for q in qs if q['case_id'] not in done]
    def process(i):
        batch=pending[i:i+size]
        data={q['case_id']:request(q,prepare(q),vision) for q in batch}
        record=infer(PROMPT,data)
        return record
    with ThreadPoolExecutor(max_workers=2) as pool:
        for record in pool.map(process,range(0,len(pending),size)):
            prior.append(record)
            cache.write_text(compact(prior),'utf8')
            yield record

def render(q,rows,answer,vision):
    plan,left=allocate(q,rows,answer.get('exclude') or [])
    refs={q['case_id']:f"{q['budget_usd']} USD for {q['success_event']} as of {q['as_of']}",q['campaign_id']:briefs[q['campaign_id']].splitlines()[0]}
    metrics=[]
    for r in rows:
        s,a,d,o,b,l=[r[k] for k in ('scope','ad','d','outcome','secondary','limit')]
        if a['ad_source']=='campaign':
            metrics.append(dict(r['calc']['metric'],delivery_id=d['delivery_id']))
        refs[s['scope_id']]=f"{s['region']} {s['audience']} {s['language']} eligible={s['eligible']} cap={s['max_spend_usd']}"
        refs[a['ad_id']]=(a['ad_copy'] or '')+' '+(a['cta'] or '')+' '+vision.get(a['media_path'],'')
        refs[d['delivery_id']]=f"{a['ad_id']} {s['scope_id']} {d['delivery_date']} USD {d['spend_usd']}, {d['impressions']} impressions, {d['clicks']} clicks, {d['interactions']} interactions"
        safety=r.get('safety')
        if safety: refs[safety['report_id']]=compact(safety)
        if l: refs[l['limit_id']]=l['reason']+f" Cap USD {l['max_spend_usd']}"
        for t in r['tests']: refs[t['comparison_id']]=t['assignment_method']
        if a['media_path'] and len(a['media_path'].splitlines())>1:
            refs[a['ad_id']]+=' '.join(f" Card {i+1} {vision.get(path,'')}" for i,path in enumerate(a['media_path'].splitlines()))
        for x in r['segments']: refs[x['segment_report_id']]=compact(x)
        for x in [o,b]+r['funnel']:
            if x: refs[x['report_id']]=compact({k:v for k,v in x.items() if k!='report_id'})
    comparisons=completed(rows,q)
    creative=[]
    cr=answer.get('creative')
    if isinstance(cr,list) and len(cr)==4 and cr[0] in refs:
        creative.append(dict(ad_variant_id=cr[0],element=cr[1],reference=cr[2],proposed_change=cr[3],source_id=cr[0]))
    t=answer.get('test')
    quotes=feasibility(q,rows,left)
    if isinstance(t,list) and len(t)==5:
        prop=dict(status='proposed',comparison_id=None,arms=t[:2],varied=[t[2]],held_fixed=t[3] if isinstance(t[3],list) else [t[3]],decision_rule=t[4])
        if quotes:
            prop.update(quotes[0])
            if len(quotes)>1: prop['alternatives']=quotes[1:]
        comparisons.append(prop)
    return dict(case_id=q['case_id'],allocations_json=plan,unallocated_budget_usd=left,decision_metrics_json=metrics,
        creative_recommendations_json=creative,comparisons_json=comparisons,
        evidence_refs_json=[dict(source_id=k,detail=v) for k,v in refs.items()],rationale=' '.join(answer['why'].split()))



