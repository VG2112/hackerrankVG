from model import CACHE,infer,compact
from PIL import Image,ImageDraw
from pathlib import Path
import imageio_ffmpeg as ff, subprocess,io

def sheet(path):
    target=CACHE/(path.stem+'.jpg')
    if target.exists(): return target
    if path.suffix=='.jpg':
        pic=Image.open(path).convert('RGB')
        pic.thumbnail((640,640))
    else:
        pic=Image.new('RGB',(1000,900),'white')
        draw=ImageDraw.Draw(pic)
        for n,t in enumerate([0,.4,.9,1.4,2,2.6,3.1,3.6,4.1,4.7,5.4,6,6.8,7.6,8.5,10,12,15,20,30]):
            data=subprocess.check_output([ff.get_ffmpeg_exe(),'-loglevel','error','-ss',str(t),'-i',str(path),'-frames:v','1','-f','image2pipe','-vcodec','png','-'])
            if not data: break
            im=Image.open(io.BytesIO(data))
            im.thumbnail((198,204))
            x,y=n%5*200,n//5*225
            pic.paste(im,(x,y))
            draw.text((x,y+205),str(t)+'s',fill='black')
    pic.save(target,quality=90)
    return target

if __name__=='__main__':
    files=sorted(p for p in Path('dataset/media').rglob('*') if p.is_file())
    records=[]
    for i in range(0,len(files),8):
        group=files[i:i+8]
        records.append(infer("Images supplied in ID order. For each still describe specific visible product, composition and legible offer or CTA in 25 words. For contact sheets give several exact labeled frame times with visible actions, product and legible text including early and later shots. No audio claims. Each value a single string.",{str(j):p.suffix for j,p in enumerate(group)},[sheet(p) for p in group]))
        records[-1]['paths']=[p.relative_to('dataset').as_posix() for p in group]
        (CACHE/'vision.json').write_text(compact(records),'utf8')

