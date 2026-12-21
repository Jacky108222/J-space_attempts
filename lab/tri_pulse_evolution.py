"""Exploratory replay of H on the common qualifying set through training."""
from tri_pulse_causal import *
def run():
 rows=[]
 src.SEEDS[:]=src.SEEDS[:8]+[821,887]
 for s in src.SEEDS[4:]:
  x,_,_=src.natural(s,0);xt,t,_=triple(s);n=t.shape[1];a,b=t[1],t[2]
  cal=x[np.random.default_rng(s+130).permutation(len(x))[:448]]
  states_by_tag={}
  for tag in ('e1','post','e2','e3','e4','e5','e6'):
   p=load(s,'H',tag);arr,z=states(p,xt);good=(z[n:2*n].argmax(1)==a)
   states_by_tag[tag]=(p,arr,z,good)
  common=np.logical_and.reduce([v[3] for v in states_by_tag.values()])
  assert common.any()
  for tag,(p,arr,z,good) in states_by_tag.items():
   L=lens(p,src.stem(p,cal))[0]
   for j in range(7):
    h=arr[j][n:2*n].astype(float);g=arr[j][2*n:].astype(float)
    plane=np.stack([L[j][:,a].T,L[j][:,b].T],-1).astype(float)
    d=(plane@(np.linalg.pinv(plane)@(g-h)[:,:,None]))[:,:,0]
    hit=lambda v:src.tail(p,np.ascontiguousarray(v,dtype='f'),start=j).argmax(1)==b
    u,v=hit(h+d),hit(g-d)
    rec=dict(seed=s,tag=tag,layer=j,common=common.sum(),eligible=good.sum(),total=n,plane=u[common].mean(),rest=v[common].mean(),allplane=u[good].mean(),allrest=v[good].mean(),whole=(z[2*n:].argmax(1)[common]==b[common]).mean())
    if tag=='e6':
     base=next(r for r in data(('follow_' if s>800 else '')+'causal') if r['seed']==s and r.get('k','H')=='H' and r['layer']==j)
     assert base['project']==rec['allplane'] and base['rest']==rec['allrest']
    rows.append(rec)
  print(s,common.sum(),n,flush=True)
 write('evolution',rows)
 for tag in states_by_tag:
  print(tag,[(j,round(float(np.mean([r['plane']-r['rest'] for r in rows if r['tag']==tag and r['layer']==j and r['seed']<800])),3)) for j in range(7)])
if __name__=='__main__':
 with threadpool_limits(1):run()
