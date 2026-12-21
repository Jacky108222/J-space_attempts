"""Training on ordinary individual examples only. Carry probes live only in tri_self_eval.py."""
from tri_flex import initialize,widths,addition,groupid,pack,adam,gradient,stem,tail,predict,now,threadpool_limits
import sys,json,gc,time,hashlib
import numpy as np
from pathlib import Path
ACTIVE='--active' in sys.argv
ROOT=Path('tri_space/active' if ACTIVE else 'tri_space/self');ROOT.mkdir(exist_ok=True,parents=True)
SEEDS=[401,443,487,541];ARMS='FJNRLD'
def name(s,k):return f'model_{s}_{k}'
def put(n,data):
 (ROOT/(n+'.json')).write_text(json.dumps(data,indent=1,allow_nan=False,default=lambda v:v.tolist(),ensure_ascii=False),encoding='utf8')
def location(n):return Path('tri_space/self') if n.endswith('_F') else ROOT
def read(n):return json.loads((location(n)/(n+'.json')).read_text(encoding='utf8'))
def load(s,k,t='e6'):
 with np.load(location(name(s,k))/(name(s,k)+'.npz')) as d:return [d[t+'_'+str(i)] for i in range(22)]
def backgrounds(s):
 i,j=np.triu_indices(100);fold=SEEDS.index(s)
 blocks=np.roll(np.random.default_rng(312811).permutation(100*i+j).reshape(10,-1),-fold,axis=0)
 return [blocks[2:].ravel(),blocks[1],blocks[0]]
def natural(s,part):
 rng=np.random.default_rng(s+61739+part*1200)
 a,b=np.triu_indices(1000);pairs=np.column_stack([a,b])
 ix=np.flatnonzero(np.isin(groupid(pairs),backgrounds(s)[part]))
 ab=pairs[rng.choice(ix,[60000,2000,10000][part],replace=False)]
 turn=rng.random(len(ab))<.5;ab[turn]=ab[turn,::-1]
 return (*addition(ab),ab)
def fit(s,k,train,val):
 x,y=train
 if k!='F':from tri_self_select import decide,shrink
 plan=read(name(s,'J')) if k in 'NRLD' else None
 gc.collect();cpu=time.process_time();tic=now()
 p=initialize(plan['widths'] if k=='D' else [192]*6,s)
 m=[np.zeros_like(a) for a in p];u=[np.zeros_like(a) for a in p]
 rng=np.random.default_rng(s+130);hist=[];snap={};skip=0.;fee=0.;hits=[];choice={};e0=0;step=0;stop=False
 def record(tag):
  nonlocal skip
  start=now();hist.append(dict(tag=tag,sec=start-tic-skip,step=step,widths=widths(p)))
  pack(snap,tag,p);skip+=now()-start
 for e in range(1,7):
  order=rng.permutation(len(x))
  if e==1:first=order
  for j in range(0,len(x),256):
   ix=order[j:j+256];step+=1
   adam(p,m,u,gradient(p,x[ix],y[ix],len(ix)),step)
  record(f'e{e}')
  if k not in 'FD' and e<=5 and not stop:
   start=now();L=None
   if k=='J':
    ev,L=decide(p,x[first[:448]],val[0],val[1],s,e);hits.append(ev);go=ev['go']
   else:go=e==plan['epoch']
   if go:
    p,choice=shrink(p,m,u,x[first[:448]],x[first[448:512]],val[0],s,k,L,plan)
    if sum(widths(p))!=1152:e0=e
    stop=True
   fee+=now()-start
   if go:record('post')
 wall=now()-tic;cpu=time.process_time()-cpu
 ws=widths(p);params=sum(a.size for a in p)
 assert step==1410 and params==4554+129*sum(ws)
 r=dict(seed=s,arm=k,widths=ws,params=params,epoch=e0,step=step,examples=360000,
        time=wall-skip,cpu=cpu,wall=wall,snap=skip,selector=fee,history=hist,events=hits,choice=choice)
 np.savez(ROOT/(name(s,k)+'.npz'),**snap);put(name(s,k),r)
 print(s,k,'sec',round(r['time'],3),'selector',round(fee,3),'epoch',e0,'widths',ws,flush=True)
def main():
 for j,s in enumerate(SEEDS):
  x,y,_=natural(s,0);v,_,ab=natural(s,1)
  for k in ['FJNRLD','FJLDNR','FJRDNL','FJDNRL'][j]:
   if len(sys.argv)>1 and not sys.argv[1].startswith('--') and k not in sys.argv[1]:continue
   if (location(name(s,k))/(name(s,k)+'.json')).exists():continue
   assert k!='F' or not ACTIVE
   fit(s,k,(x,y),(v,groupid(ab)))
if __name__=='__main__':
 with threadpool_limits(1):main()

