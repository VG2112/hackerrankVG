"""Reconcile split assignments, separate safety checks and placement-specific frames."""
from agent import *
from collections import defaultdict
import io,subprocess,hashlib

def split_groups(rows):
    groups=defaultdict(list)
    for r in rows:
        for t in r['tests']:
            groups[(t['comparison_id'],t['arm_id'])].append(r)
    return [group for group in groups.values() if len(group)>1]

def poolable(group):
    if len({x['d']['scope_id'] for x in group})>1: return False
    if len({x['secondary'].get('window_days') for x in group})>1: return False
    return not any(re.search('repeat shoppers|automatic audience expansion|unlinked roster|household overlap',t['assignment_method'],re.I) for r in group for t in r['tests'])

def reconcile(q,rows):
    for group in split_groups(rows):
        if not poolable(group):
            for r in group:
                r['calc']['ok']=False
            continue
        if any(x['outcome'].get('count') is None or x['secondary'].get('numerator') is None for x in group):
            for x in group: x['calc']['ok']=False
            continue
        combined=dict(group[0])
        for key,fields in [('d',['spend_usd']),('outcome',['count']),('secondary',['numerator','denominator'])]:
            combined[key]=dict(combined[key])
            for field in fields:
                combined[key][field]=round(sum(x[key][field] for x in group),6)
        decision=analyze(q,combined)
        for i,x in enumerate(group):
            x['calc'].update(score=decision['score'],ok=decision['ok'] and i==0)
            x['calc']['metric']['assigned_arm']=decision['metric']
    if 'zero live-mode misroutes' in q['question']:
        for r in rows:
            review=latest([s for s in table('secondary_reports','delivery_id')[r['d']['delivery_id']] if s['metric']=='live_mode_misrouting_rate'],q['as_of'])
            r['safety']=review
            if review.get('numerator')!=0 or not review.get('denominator') or status(review,'numerator',q['as_of'])!='confirmed':
                r['calc']['ok']=False
    return rows

def targeted(q,rows):
    return bool(split_groups(rows) or 'zero live-mode misroutes' in q['question'] or 'worst-case rate' in q['question'].lower() or any(
        re.search('Signed trafficking handoff|Cross-check this unit',r['limit'].get('reason','')) for r in rows))

def detail_frames(path,segments):
    from PIL import Image,ImageDraw
    import imageio_ffmpeg as ff
    key=compact([str(path),[(x['segment_start_ms'],x['segment_end_ms']) for x in segments]])
    target=CACHE/(hashlib.sha256(key.encode()).hexdigest()+'.jpg')
    if target.exists(): return target
    points=sorted(set(round((x['segment_start_ms']+f*(x['segment_end_ms']-x['segment_start_ms']))/1000,3) for x in segments for f in (.05,.45,.85)))
    pic=Image.new('RGB',(1008,354*((len(points)+2)//3)),'white')
    draw=ImageDraw.Draw(pic)
    for i,t in enumerate(points):
        raw=subprocess.check_output([ff.get_ffmpeg_exe(),'-loglevel','error','-ss',str(t),'-i',str(path),'-frames:v','1','-f','image2pipe','-vcodec','png','-'])
        if not raw: continue
        im=Image.open(io.BytesIO(raw))
        im.thumbnail((335,330))
        x,y=i%3*336,i//3*354
        pic.paste(im,(x,y))
        draw.text((x,y+330),str(t)+'s',fill='black')
    pic.save(target,quality=94)
    return target

def review(qs,vision):
    from concurrent.futures import ThreadPoolExecutor,as_completed
    groups=defaultdict(list)
    cache=CACHE/'review.json'
    prior=json.loads(cache.read_text('utf8')) if cache.exists() else []
    done={key for record in prior for key in record.get('result',{})}
    for q in qs:
        if q['case_id'] in done: continue
        rows=prepare(q)
        if targeted(q,rows):
            groups[q['campaign_id']].append(q)
    prepared=[]
    for group in groups.values():
        data={}
        images=[]
        for q in group:
            rows=reconcile(q,prepare(q))
            req=request(q,rows,vision)
            req['assignment_and_safety']={}
            for r in rows:
                did=r['d']['delivery_id']
                req['assignment_and_safety'][did]=[t['assignment_method'] for t in r['tests']]+[r.get('safety'),r['calc']['metric'].get('assigned_arm')]
                if not r['scope']['eligible']: continue
                for item in (r['ad']['media_path'] or '').splitlines():
                    path=DATA/item
                    if path.suffix=='.mp4':
                        if not r['segments']: continue
                        path=detail_frames(path,r['segments'])
                    if path not in images: images.append(path)
                    req.setdefault('attached_image_numbers',{}).setdefault(did,[]).append(images.index(path)+1)
            data[q['case_id']]=req
        prepared.append((data,images))
    task=PROMPT+""" Inspect attached images by 1-based number. They override earlier visual summaries. Treat each approval separately. Explicitly exclude every noncompliant eligible delivery ID, including all if none clears. Cite exact served bounds, visible details and observation times. Check assignment notes, avoid pooling contaminated cohorts. Draft already accounts for assignment and safety. Give proposed controlled tests when requested. Use short specific answers."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(infer,task,data,images) for data,images in prepared]
        for future in as_completed(futures):
            record=future.result()
            prior.append(record)
            cache.write_text(compact(prior),'utf8')
            yield record

if __name__=='__main__':
    list(review(read('marketing_requests.csv'),observations()[0]))

