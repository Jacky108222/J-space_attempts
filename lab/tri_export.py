from playwright.sync_api import sync_playwright
from pathlib import Path
from PIL import Image
import sys,io,base64
P=Path('tri_space');tmp=Path('tmp/pdfs/three');tmp.mkdir(parents=True,exist_ok=True)
pdf=Path('output/pdf/J_space_three.pdf')
def doc(pg):
 pg.goto((P/'math.html').resolve().as_uri());pg.emulate_media(media='print')
 pg.evaluate('document.fonts.ready')
 metrics=pg.evaluate("""()=>[...document.querySelectorAll('section')].map((s,i)=>[i+1,s.querySelector('main').style.zoom||1,Math.round(s.querySelector('footer').getBoundingClientRect().top-s.querySelector('main').getBoundingClientRect().bottom),s.scrollWidth-s.clientWidth])""")
 print(metrics,flush=True)
 assert pg.evaluate("[...document.images].every(a=>a.complete&&a.naturalWidth>0)")
 pg.pdf(path=pdf,format='A4',print_background=True,prefer_css_page_size=True)
 import fitz
 f=fitz.open(pdf);print('pdf',len(f),'size',pdf.stat().st_size,flush=True)
 assert len(f)==len(metrics)
 for i,a in enumerate(f):
  t=a.get_text();assert len(t)>100 and '复核' in t,(i,len(t))
  assert metrics[i][2]>1,(i,metrics[i])
 f.close()
def mov(pg):
 pg.goto((P/'index.html').resolve().as_uri());pg.evaluate('playing(false)')
 def pic(t):
  a=pg.evaluate("""t=>{show(t);return ctx.canvas.toDataURL('image/jpeg',.966).split(',')[1]}""",t)
  return Image.open(io.BytesIO(base64.b64decode(a))).convert('RGB')
 sheet=Image.new('RGB',(1440,1080),'#102737')
 for i in range(11):sheet.paste(pic(i*12+(5.2 if i==8 else 10.8)).resize((480,270)),(i%3*480,i//3*270))
 sheet.save(P/'story.png')
 print(pg.evaluate("()=>{for(let j=0;j<660;j++)show(j*.2);return [document.querySelectorAll('table').length,document.documentElement.scrollWidth,innerWidth]}"),flush=True)
 pg.evaluate('jump(7);playing(false)');assert pg.evaluate('at')==7
 pg.locator('#toggle').click();pg.evaluate('playing(false)');pg.locator('#menu').select_option('3')
 assert pg.evaluate('at')==3;pg.evaluate('playing(false)')
 if '--save' in sys.argv:
  import cv2,numpy as np
  cv2.setNumThreads(1)
  movie=P/'J_space.mp4';w=cv2.VideoWriter(str(movie),cv2.VideoWriter_fourcc(*'mp4v'),5,(1280,720))
  assert w.isOpened()
  for i in range(660):
   w.write(cv2.cvtColor(np.asarray(pic(i/5)),cv2.COLOR_RGB2BGR))
   if i%120==119:print(i+1,flush=True)
  w.release();v=cv2.VideoCapture(str(movie));n=0
  while True:
   ok,im=v.read()
   if not ok:break
   n+=1
  assert n==660 and v.get(cv2.CAP_PROP_FPS)==5;v.release();print('decoded',n,flush=True)
if __name__=='__main__':
 with sync_playwright() as p:
  b=p.chromium.launch(channel='chrome',headless=True)
  page=b.new_page(viewport={'width':1440,'height':960});errors=[]
  page.on('pageerror',lambda e:errors.append(str(e)))
  if '--only-pdf' not in sys.argv:mov(page)
  if '--no-pdf' not in sys.argv:doc(page)
  print(errors);assert not errors
  b.close()
