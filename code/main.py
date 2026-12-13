import sys,time
from agent import *

def generate(sample):
    qs=read(('sample_' if sample else '')+'marketing_requests.csv')
    vision,logs=observations()
    if len(vision)!=len(list(DATA.glob('media/*/*.*'))):
        raise RuntimeError('Run vision.py first')
    name='sample-v2' if sample else 'scored-v2'
    list(run_batches(qs,6 if sample else 12,vision))
    records=json.loads((CACHE/(name+'.json')).read_text('utf8'))
    return qs,records

if __name__=='__main__':
    from report import finish
    sample='--sample' in sys.argv
    if '--replay' not in sys.argv:
        if not (CACHE/'vision.json').exists():
            import runpy
            runpy.run_path(str(Path(__file__).with_name('vision.py')),run_name='__main__')
        generate(sample)
    finish(sample,'--replay' in sys.argv)


