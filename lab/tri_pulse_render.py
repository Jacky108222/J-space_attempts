from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image
import io
P=Path('tri_space');O=P/'pulse'
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome',headless=True)
 pg=b.new_page(viewport={'width':1440,'height':1120},device_scale_factor=1)
 errors=[];pg.on('pageerror',lambda e:errors.append(str(e)))
 pg.set_content((P/'pulse.html').read_text(encoding='utf8'));pg.evaluate('document.fonts.ready')
 print(errors);assert not errors
 def grab(i):
  return pg.locator('#'+i).screenshot(animations='disabled')
 def export(frames,name,lengths):
  seq=[Image.open(io.BytesIO(data)).convert('RGB') for data in frames]
  print(name,[img.size for img in seq]);assert len(set(img.size for img in seq))==1
  seq[0].save(O/(name+'.gif'),save_all=True,append_images=seq[1:],duration=lengths,loop=0)
 (O/'page.png').write_bytes(grab('overview'))
 (O/'follow.png').write_bytes(grab('follow'))
 assert pg.locator('#followtable tbody tr').count()==12
 for i in range(6):
  pg.select_option('#evo',index=i);assert pg.locator('#matrix span').count()==49
 pg.select_option('#evo',index=0)
 (O/'evolution.png').write_bytes(grab('evolution'))
 assert pg.locator('#ledger tbody tr').count()==14
 for x in ('613','659','701','761'):
  pg.select_option('#seed',x);pg.select_option('#fold',x)
  for j in range(6):
   pg.select_option('#layer',str(j))
   assert str(x) in pg.locator('#movie').inner_text()
 for j in range(pg.locator('#example option').count()):
  pg.select_option('#example',index=j);pg.evaluate('geometry(6)')
 for i in ('P','N','R'):
  pg.select_option('#vs',i);pg.select_option('#measure','loss')
  assert pg.locator('#heat span').count()==24
 pg.select_option('#example',index=0);pg.select_option('#seed','613');pg.select_option('#layer','0')
 pg.locator('#play').click()
 pg.wait_for_function("phase===3 && !tm",timeout=13000)
 fs=[]
 for i in range(4):
  pg.locator('#buttons button').nth(i).click()
  fs.append(grab('movie'))
 export(fs,'units',[2400,2400,3400,4500])
 fs=[]
 for j in range(7):
  pg.locator('#layers button').nth(j).click()
  fs.append(grab('diagram'))
 export(fs,'geometry',[2000]*6+[3400])
 print('svg overflow',pg.evaluate("""Array.from(document.querySelectorAll('svg text')).filter(el=> { const w=el.ownerSVGElement.viewBox.baseVal.width, b=el.getBBox();return b.x< -2||b.x+b.width>w+2}).map(t=>t.textContent)"""))
 for width in [1440,1024,860,395]:
  pg.set_viewport_size({'width':width,'height':960})
  drift=pg.evaluate("document.documentElement.scrollWidth-innerWidth")
  print(width,drift)
  assert drift<=1
 assert not errors,errors;b.close()
