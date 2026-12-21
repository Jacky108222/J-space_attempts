"""Paired replay with an independent suspension clock. Include every attempt in the log."""
from tri_large import *
import ctypes as ct
def uptime():
 tick=ct.c_ulonglong()
 assert ct.windll.kernel32.QueryUnbiasedInterruptTime(ct.byref(tick))
 return tick.value*1.e-7
def pairs():
 x,y,t,v,_=bigger()
 for seed,order in [(101,['Match','R']),(137,['R','Match']),(191,['Match','R'])]:
  w=restore2('wideR',seed)[2].shape[1]
  for rep in range(3):
   logs=[]
   for i,tag in enumerate(order):
    tc=time.process_time();up=uptime();sw=clock()
    p,row,*_=fit(seed,'S' if tag=='Match' else 'R',x,y,w if tag=='Match' else None)
    ds=clock()-sw;du=uptime()-up;cpu=time.process_time()-tc
    r=restore2('wide'+tag,seed);assert len(p)==len(r)==22
    row.update(rep=rep,mode=tag,order=i,wall=ds,awake=du,cpu=cpu,**test(p,t,v))
    row.update(max_abs=max(float(np.max(abs(q-g))) for q,g in zip(p,r)))
    assert row['max_abs']==0
    logs.append(row)
   ok=int(all(abs(a['wall']-a['awake'])<1 for a in logs))
   for row in logs:put('pair',dict(**row,valid=ok));print(seed,row['mode'],row['sec'],row['cpu'],ok,flush=True)
   if ok:break
  assert ok
if __name__=='__main__':
 with threadpool_limits(1):pairs()
