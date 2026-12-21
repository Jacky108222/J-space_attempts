"""Independent audit. No imports of project network, selector, scoring, split or data helpers."""
from pathlib import Path
from threadpoolctl import threadpool_limits
import json,csv,math,statistics as st,numpy as np
P=Path('tri_space');O=P/'recheck';S=[401,443,487,541]
def write(name,rows):
 with (O/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def raw(p):return json.loads(p.read_text(encoding='utf8'))
def read(p):
 with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def load(base,s,k,tag='e6'):
 folder=P/('self' if k=='F' and base!='recheck' else base);path=folder/f'model_{s}_{k}'
 with np.load(path.with_suffix('.npz')) as z:w=[z[tag+'_'+str(j)].astype('d') for j in range(22)]
 return w,raw(path.with_suffix('.json'))
def subsets(s):
 # Independent enumeration in ascending order. Each fold draws a disjoint test background set.
 keys=[100*i+j for i in range(100) for j in range(i,100)]
 groups=np.random.default_rng(312811).permutation(keys).reshape(10,505)
 j=S.index(s);test=set(groups[j]);val=set(groups[j+1]);train=set(keys)-test-val
 assert len(train)==4040 and len(test)==len(val)==505 and not test&val
 return train,val,test
def sample(s,part):
 ids=subsets(s)[part];a,b=np.nonzero(np.triu(np.ones((1000,1000),dtype=bool)))
 ix=np.flatnonzero(np.isin(a//10*100+b//10,list(ids)))
 rng=np.random.default_rng(s+61739+1200*part)
 keep=rng.choice(ix,[60000,2000,10000][part],replace=False)
 x=np.stack((a[keep],b[keep]),axis=1)
 rev=rng.random(len(x))<.5;x[rev]=x[rev,::-1]
 return x
def stress(keys):
 return np.array([[(10*u+i,10*v+k-i) for k in (8,9,10)] for q in sorted(keys) if q//100%10+q%10==9 for u,v in (divmod(q,100),divmod(q,100)[::-1]) for i in range(1,9)],int)
def answer(x):return (x[...,0]+x[...,1])%1000//100
def stem(p,x):
 # The six active columns index input rows; accumulate in FP64 without an encoding matrix.
 i=(x[:,:,None]//np.array([100,10,1])%10).reshape(len(x),6)
 return p[1]+p[0][i+10*np.arange(6)].sum(axis=1)
def run(p,h,cut=None,keep=None):
 for j in range(6):
  u,b,w=p[2+3*j:5+3*j];v=(h@u+b).clip(min=0)
  if cut and cut[0]==j:v[:,cut[1]]=0
  if keep is not None:keep.append(v)
  h=h+v@w
 return h@p[-2]+p[-1]
def pred(p,x):
 return np.concatenate([run(p,stem(p,x[i:i+768])).argmax(1) for i in range(0,len(x),768)])
def influence(p,x):
 taps=[];run(p,stem(p,x),keep=taps)
 res=np.broadcast_to(p[-2],(len(x),64,10)).copy()
 for j in reversed(range(6)):
  u,b,w=p[2+j*3:5+j*3]
  res+=u@((w@res)*(taps[j]>0)[:,:,None])
 return res.mean(0)
def coeff(h,B):
 # Explicit exhaustive least squares with residual scoring, including faces of the positive cone.
 best=np.sum(h*h,axis=1);c=np.zeros((len(h),10))
 for i in range(10):
  for j in range(i,10):
   ix=[i] if i==j else [i,j];d=B[:,ix]
   a=np.linalg.lstsq(d,h.T,rcond=None)[0].T
   loss=np.square(h-a@d.T).sum(1)
   ok=(loss<best)&(a>=0).all(1)
   best[ok]=loss[ok];c[ok]=0;c[np.ix_(ok,ix)]=a[ok]
 return c
def geom(h,d,v):
 # Orthogonalize and match the requested displacement and post-state norm.
 def proj(w):return h*((h*w).sum(1)/np.square(h).sum(1))[:,None]
 u=proj(d);v=v-proj(v)
 return u+v*(np.linalg.norm(d-u,axis=1)/np.maximum(np.linalg.norm(v,axis=1),1.e-15))[:,None]
def intervention(p,x,lens,s,alt=False):
 h=stem(p,x);z=run(p,h);cc=coeff(h,lens);i=np.arange(len(h));hat=z.argmax(1)
 a=np.where(cc.max(1)>0,cc.argmax(1),hat)
 mask=cc==0;mask[i,hat]=False;mask[i,a]=False
 b=np.where(mask,z,-np.inf).argmax(1)
 rng=np.random.default_rng(s+800)
 if alt:
  mask[i,b]=False;b=np.where(mask,rng.random(mask.shape),-np.inf).argmax(1)
 moved=cc.copy();moved[i,b],moved[i,a]=cc[i,a].copy(),cc[i,b].copy()
 d=(moved-cc)@lens.T
 old=geom(h,d,-rng.standard_normal(h.shape))
 out=geom(h,d,(p[-2][:,b]-p[-2][:,a]).T)
 return h,z,d,a,b,old,out
def diagnoses(s,x,xc):
 p,_=load('active',s,'J');B=influence(p,xc);y=answer(x)
 out=[]
 for alt in (False,True):
  h,z,d,a,b,old,simple=intervention(p,x,B,s,alt)
  i=np.arange(len(x));hat=z.argmax(1);correct=hat==y
  def metrics(dd):
   post=run(p,h+dd);ans=post.argmax(1)
   np.testing.assert_allclose(np.linalg.norm(dd,axis=1),np.linalg.norm(d,axis=1),atol=1e-8)
   np.testing.assert_allclose(np.linalg.norm(h+dd,axis=1),np.linalg.norm(h+d,axis=1),atol=1e-8)
   return np.array([(ans==b).mean(),(post[i,b]-post[i,a]-z[i,b]+z[i,a]).mean(),(ans==y).mean(),(ans[correct]!=hat[correct]).mean(),(ans[correct]==b[correct]).mean()])
  rng=np.random.default_rng(s+26543+int(alt));draws=np.array([metrics(geom(h,d,rng.normal(size=h.shape))) for _ in range(32)])
  for kind,v in [('J',metrics(d)),('original_random',metrics(old)),('random32',draws.mean(0)),('output',metrics(simple))]:
   out.append(dict(seed=s,test='new' if alt else 'second',method=kind,target=v[0],gain=v[1],after_correct=v[2],broken=v[3],hit_on_correct=v[4],before=correct.mean(),winner_is_source=(a==hat).mean(),active=(np.linalg.norm(d,axis=1)>0).mean()))
 return out
def frac(a,b):return np.linalg.norm(a-b)/max(np.linalg.norm(b),1.e-10)
def verify_deletions(s,x,xc,triples):
 _,plan=load('active',s,'J');e=plan['epoch'];p,_=load('active',s,'F','e'+str(e))
 lens=influence(p,xc);h,z,d,a,b,_,_=intervention(p,x,lens,s,True)
 v=np.vstack((h,h+d));n=len(h);i=np.arange(n)
 t=stem(p,triples.reshape(-1,2));y=answer(triples);m=len(y);j=np.arange(m)
 def measure(cut=None):
  r=run(p,v,cut).reshape(2,n,10);g=r[:,i,b]-r[:,i,a]
  r=run(p,t,cut).reshape(m,3,10);marg=r[j,:,y[:,2]]-r[j,:,y[:,1]]
  return g[1]-g[0],marg[:,[0,2]]-marg[:,1:2],(r.argmax(-1)==y).all(1).mean()
 g0,z0,ok=measure();result=[]
 idsN=load('active',s,'N')[1]['choice']['ids'];idsJ=plan['choice']['ids']
 for l in range(6):
  for arm,first,other in [('J',idsJ,idsN),('N',idsN,idsJ)]:
   ix=sorted(set(first[l])-set(other[l]))
   g,tg,acc=measure((l,ix))
   result.append(dict(seed=s,layer=l+1,arm=arm,n=len(ix),swap=frac(g,g0),carry=frac(tg,z0),jointloss=ok-acc,initial=ok))
 return result
def check():
 score=[];diagn=[];drops=[];whole=[];meas=[];tt=[];stats=[];tested=set();replays=[]
 for s in S:
  keys=subsets(s)[2];assert not keys&tested;tested|=keys
  x=sample(s,2);y=answer(x);tri=stress(keys);labels=answer(tri)
  assert np.all(labels[:,0]==labels[:,1]) and np.all((labels[:,1]+1)%10==labels[:,2])
  cal=sample(s,0)[np.random.default_rng(s+130).permutation(60000)[:448]]
  print('independent',s,'triples',len(tri),flush=True)
  for version in ('self','active'):
   rows=read(P/version/'scores.csv');times=read(P/version/'time.csv')
   assert len(rows)==24 and len(times)==336
   for r in rows:
    if int(r['seed'])!=s:continue
    k=r['arm'];p,model=load(version,s,k)
    v=pred(p,x);q=pred(p,tri.reshape(-1,2)).reshape(-1,3)
    estimates=dict(acc=(v==y).mean(),joint=(q==labels).all(1).mean(),pair=(q[:,1:]==labels[:,1:]).all(1).mean(),false_flip=(q[:,0]!=q[:,1]).mean(),direct=(q[:,2]==labels[:,2]).mean())
    for t in ['acc','joint','pair','false_flip','direct']:
     if abs(estimates[t]-float(r[t]))>1.e-10:print('FP64 divergence',version,s,k,t,estimates[t],r[t])
    assert sum(w.size for w in p)==int(r['params'])==model['params']
    assert abs(model['wall']-model['snap']-float(r['sec']))<1.e-7
    for ir in [0,1]:
     runs=[t for t in times if int(t['seed'])==s and t['arm']==k and int(t['round'])==ir]
     assert sorted(int(t['rep']) for t in runs)==list(range(7))
     assert st.median(float(t['us']) for t in runs)==float(r['us2' if ir else 'us'])
    score.append(dict(version=version,seed=s,arm=k,n=len(tri),**estimates,max_abs_diff=max(abs(v-float(r[t])) for t,v in estimates.items())))
  diagn+=diagnoses(s,x[:512],cal)
  drops+=verify_deletions(s,x[:512],cal,tri)
  # Exhaustively include every allowed ordered pair in each held-out prefix, without random sampling.
  pairs=np.array([(10*i+m,10*j+n) for key in sorted(keys) for i,j in sorted(set([divmod(key,100),divmod(key,100)[::-1]])) for m in range(10) for n in range(10)])
  signed=answer(pairs);mask=(pairs[:,0]//10%10+pairs[:,1]//10%10)==9
  for k in 'FJN':
   p,_=load('active',s,k);v=pred(p,pairs);ok=v==signed
   whole.append(dict(seed=s,arm=k,n=len(pairs),correct=ok.sum(),acc=ok.mean(),hard=mask.sum(),hardacc=ok[mask].mean(),other=ok[~mask].mean()))
   p2,new=load('recheck',s,k)
   same=all(np.array_equal(w,v) for w,v in zip(p,p2))
   original=load('active',s,k)[1]
   pre_equal=all(np.array_equal(w,v) for w,v in zip(load('active',s,k,'e1')[0],load('recheck',s,k,'e1')[0]))
   assert pre_equal
   if k=='F':assert same
   q=pred(p2,tri.reshape(-1,2)).reshape(-1,3)
   replays.append(dict(seed=s,arm=k,epoch=new['epoch'],widths=' '.join(map(str,new['widths'])),sec=new['time'],selector=new['selector'],params=new['params'],equal_e1=pre_equal,equal_e6=same,same_width=original['widths']==new['widths'],acc=(pred(p2,x)==y).mean(),joint=(q==labels).all(1).mean()))
  print('checked',s,flush=True)
 for n,r in [('labels',score),('geometry',diagn),('deletion',drops),('exhaustive',whole),('rerun',replays)]:write(n,r)
if __name__=='__main__':
 with threadpool_limits(1):check()

