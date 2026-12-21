"""Paired natural input perturbations. Training does not import the test code."""
import sys
if '--active' not in sys.argv:sys.argv.append('--active')
import tri_self as src
from tri_self_select import build,solve,inherit,orderpacks,alloc,lens
from tri_tasks import sq
import numpy as np, gc, json, time
from pathlib import Path
from threadpoolctl import threadpool_limits
now=time.perf_counter
D=Path('tri_space/pulse');D.mkdir(exist_ok=True,parents=True)
seeds=[613,659,701,761]
src.SEEDS[:]=[401,443,487,541]+seeds
arms='FNJPGRTBQA'
extension='CSUH'
review=dict(T='F',B='N',Q='P',A='G',C='F',S='N',U='P',H='G')
def path(s,k,ext='.json'):return D/(str(s)+'_'+k+ext)
def store(file,x):
 file.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist()),encoding='utf8')
def read(s,k):return json.loads(path(s,k).read_text(encoding='utf8'))
def load(s,k,tag='e6'):
 with np.load(path(s,k,'.npz')) as f:return [f[tag+'_'+str(j)] for j in range(22)]
def neighbours(x):
 a=x.reshape(len(x),6,10).argmax(-1);powers=10**np.arange(5,-1,-1)
 h=a@powers;inv=np.full(1000000,-1,dtype=np.int32);inv[h]=np.arange(len(x))
 assert len(np.unique(h))==len(h)
 left,slot=np.nonzero(a<9);right=inv[h[left]+powers[slot]];valid=right>=0
 assert ((a[right[valid]]-a[left[valid]])**2).sum()==valid.sum()
 return left[valid],right[valid],slot[valid]
def make_replay(p,x,y):
 left,right,slot=neighbours(x);ok=y[left]!=y[right];a,b=left[ok],right[ok]
 ids,inv=np.unique(np.r_[a,b],return_inverse=True)
 z=src.predict(p,x[ids]).astype(float);loss=np.logaddexp.reduce(z,1)-z[np.arange(len(ids)),y[ids]]
 err=z.argmax(1)!=y[ids];fail=err[inv].reshape(2,-1).any(0)
 w=loss[inv].reshape(2,-1).mean(0);w/=w.sum()
 n=int(round(len(x)*fail.mean()/2))
 return (a,b,w,n),dict(natural=len(left),different=len(a),failed=int(fail.sum()),replace=2*n,pairs_byslot=np.bincount(slot[ok],minlength=6),mass_byslot=np.bincount(slot[ok],weights=w,minlength=6))
def diverse(x,y):
 a,b,pos=neighbours(x)
 rate=np.bincount(pos,weights=(y[a]!=y[b]).astype(float))/np.bincount(pos)
 low=[int(np.argmin(rate[:3])),3+int(np.argmin(rate[3:]))]
 codes=x.reshape(-1,6,10).argmax(-1);codes[:,low]=0
 _,idx,counts=np.unique(codes@(10**np.arange(5,-1,-1)),return_counts=True,return_inverse=True)
 lo=np.full(len(counts),10);hi=np.full(len(counts),-1)
 np.minimum.at(lo,idx,y);np.maximum.at(hi,idx,y)
 mixed=lo<hi;pr=mixed[idx]/counts[idx];pr/=pr.sum()
 return pr,dict(rate=rate,low=low,mixed=int(mixed.sum()),groups=len(lo),cases=int(mixed[idx].sum()))
def norm(a):return a/(a.mean()+1.e-12)
def choose(p,m,u,x,first,s,k):
 cal=x[first[:448]];probe=x[first[448:512]];fees={};details={}
 t=now()
 blocks,stats,_=build(p,cal,probe,s,'J' if k=='J' else 'N',None,fees)
 basis=[(np.argsort(-b[4]),*b[1:5],b[4]) for b in blocks]
 _,order=orderpacks(basis)
 capacity=int((.2*(4480+128*1152)-4480)//(8*128))
 ws=alloc(order,capacity);assert sum(ws)==200
 fees['common_and_score']=now()-t
 if k in 'PGRKV':
  t=now();ia,ib,slot=neighbours(x);ix,r=np.unique(np.r_[ia,ib],return_inverse=True)
  z=src.predict(p,x[ix]);top=np.partition(z,-2,axis=1)[:,-2:];gap=top[:,1]-top[:,0]
  score=gap[r].reshape(2,-1).mean(0)
  take=np.argsort(score,kind='stable')[:448]
  rows=np.r_[ia[take],ib[take]];h=src.stem(p,x[rows]);cache=[];logits=src.tail(p,h,cache=cache)
  q=(logits[:448]+logits[448:])/2
  rank=np.argsort(-q,axis=1);a,b=rank[:,0],rank[:,1]
  fees['pairs']=now()-t;t=now()
  if k in 'GRKV':L=lens(p,src.stem(p,cal))[0]
  if k=='R':
   rot=np.linalg.qr(np.random.default_rng(s+551).normal(size=(64,64)))[0].astype('f')
  fees['jac']=now()-t;t=now()
  info=[]
  for j in range(6):
   v=cache[j][1];w=p[4+3*j];delta=v[448:]-v[:448]
   if k=='P' or (k=='K' and j<3) or (k=='V' and j>=3):
    change=delta*np.sqrt(sq(w))
   else:
    dl=(L[j+1][:,b]-L[j+1][:,a])
    if k=='R':dl=rot@dl
    change=delta*((w@dl).T)
   term=norm((change.astype(float)**2).mean(0))
   base=blocks[j];score=base[4]+term
   blocks[j]=(np.argsort(-score),*base[1:5],score)
   info.append(dict(natural=base[4],extra=term))
  details=dict(pairs=len(ia),chosen_by_slot=np.bincount(slot[take],minlength=6),sample=rows,terms=info)
  fees['local']=now()-t
 if k=='J':details=dict(terms=stats)
 t=now();q,ids=solve(p,blocks,ws);inherit(q,ids,m,u);fees['solve']=now()-t
 details.update(ids=ids,fees=fees,score=[v[5] for v in blocks])
 return q,details
def fit(s,k,x,y):
 gc.collect();snap={};hist=[];extra=sel=replay_time=0.;tick=now()
 p=src.initialize([192]*6,s);m=[np.zeros_like(a) for a in p];u=[np.zeros_like(a) for a in p]
 rng=np.random.default_rng(s+130);rn=np.random.default_rng(s+10876)
 details={};rev={};step=0
 def record(tag):
  nonlocal extra
  t=now();hist.append(dict(tag=tag,sec=t-tick-extra,step=step));src.pack(snap,tag,p);extra+=now()-t
 for e in range(1,7):
  order=rng.permutation(len(x))
  if e==1:first=order
  if k in review and e>1:
   t=now()
   if k in extension:
    order[:2*n]=rn.choice(len(x),size=2*n,p=alt)
   else:
    ids=rn.choice(len(a),size=n,p=prob)
    order[:n]=a[ids];order[n:2*n]=b[ids]
   rn.shuffle(order)
   replay_time+=now()-t
  for j in range(0,len(x),256):
   ix=order[j:j+256];step+=1
   src.adam(p,m,u,src.gradient(p,x[ix],y[ix],len(ix)),step)
  record('e'+str(e))
  if e==1:
   if k in review:
    t=now();(a,b,prob,n),rev=make_replay(p,x,y)
    if k in extension:alt,rev['group']=diverse(x,y)
    replay_time+=now()-t
   base=review.get(k,k)
   if base!='F':
    t=now();p,details=choose(p,m,u,x,first,s,base);sel=now()-t;record('post')
 dt=now()-tick-extra
 assert step==1410
 out=dict(seed=s,k=k,sec=dt,sel=sel,replay_sec=replay_time,step=step,widths=src.widths(p),params=sum(w.size for w in p),replay=rev,choice=details,hist=hist)
 np.savez(path(s,k,'.npz'),**snap);store(path(s,k),out)
 print(s,k,'total',round(dt,3),'choice',round(sel,3),'replay',round(replay_time,3),src.widths(p),rev.get('replace',0),flush=True)
def train():
 for i,s in enumerate(seeds):
  x,y,_=src.natural(s,0)
  order=['FNJPGRTBQA','AQBTRGPJNF','RGPJNFAQBT','TBQAFNJPGR'][i]
  if '--balance' in sys.argv:order=['CSUH','HUSC','USCH','HCSU'][i]
  if '--balance' in sys.argv:assert sorted(order)==sorted(extension)
  else:assert sorted(order)==sorted(arms)
  for k in order:
   if not path(s,k).exists():fit(s,k,x,y)
if __name__=='__main__':
 with threadpool_limits(1):train()
