import tri_pulse as tr
import tri_pulse_eval as ev
import tri_pulse_causal as ca
from tri_pulse import *
from tri_self_eval import triple
from tri_cones import matched
import statistics as st
new=[821,887]
src.SEEDS[:]=src.SEEDS[:8]+new
tr.extension='CSUHKV';tr.review.update(K='K',V='V')
keys='FCUHKV'
def fitall():
 for s,order in zip(new,[keys,keys[::-1]]):
  x,y,_=src.natural(s,0)
  for k in order:
   if not path(s,k).exists():tr.fit(s,k,x,y)
  for k in keys:
   assert all(np.array_equal(a,b) for a,b in zip(load(s,k,'e1'),load(s,'F','e1')))
   if k!='F':assert read(s,k)['replay']==read(s,'C')['replay']
   if k not in 'FC':assert read(s,k)['widths']==read(s,'U')['widths']
  for k,mode in [('K','UH'),('V','HU')]:
   for j in range(6):assert read(s,k)['choice']['ids'][j]==read(s,mode[j//3])['choice']['ids'][j]
def test():
 ev.seeds=new;ev.arms=keys
 orig_write=ev.write
 ev.write=lambda n,rows:orig_write('follow_'+n,rows)
 if not (D/'follow_clock.csv').exists():ev.timeit()
 orig_data=ev.data;ev.data=lambda n:orig_data('follow_'+n)
 ev.tabulate()
 rows=[]
 for s in new:
  assert not any(set(src.backgrounds(s)[2])&set(src.backgrounds(other)[2]) for other in src.SEEDS if other!=s)
  x,_,_=src.natural(s,0);xt,t,_=triple(s)
  n=t.shape[1];a,b=t[1],t[2];p=load(s,'H')
  cal=x[np.random.default_rng(s+130).permutation(len(x))[:448]]
  arr,z=ca.states(p,xt);L=lens(p,src.stem(p,cal))[0]
  good=z[n:2*n].argmax(1)==a
  for j in range(7):
   old=arr[j][n:2*n].astype(float);newh=arr[j][2*n:].astype(float)
   basis=np.stack((L[j][:,a].T,L[j][:,b].T),-1).astype(float)
   proj=(basis@(np.linalg.pinv(basis)@(newh-old)[:,:,None]))[:,:,0]
   def hit(v):return (src.tail(p,v.astype('f'),start=j).argmax(1)==b)[good].mean()
   rows.append(dict(seed=s,layer=j,eligible=good.sum(),project=hit(old+proj),rest=hit(newh-proj)))
 ev.write('causal',rows)
 for r in ev.data('scores'):print(r['seed'],r['k'],r['joint'],r['acc'],r['us'],r['sec'])
 print([r for r in rows if r['layer'] in (3,5)])
if __name__=='__main__':
 with threadpool_limits(1):fitall();test()
