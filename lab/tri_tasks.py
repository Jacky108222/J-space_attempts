"""Reproducible cross-task comparison. np.float32 networks, single threaded BLAS."""
import gzip,struct,sys,ctypes,time,json,hashlib,csv,gc,statistics as st
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
from time import perf_counter as now
from loc_train import stem,tail,adam,gradient,centered
from tri_cones import matched,sq
from tri_core import rel
from functools import lru_cache
from tri_pair import uptime
P=Path('tri_space/tasks');P.mkdir(exist_ok=True,parents=True)
D=6;W=64;M=192;K=64;BS=256;E=6
SEEDS=[17,29,43];TASKS=['digits','hard','carry','pair'];MODES='FSCNA'
def put(name,rows):
 if not rows:return
 f=P/(name+'.csv');new=not f.exists()
 with f.open('a',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]))
  if new:w.writeheader()
  w.writerows(rows)
def get(name):
 f=P/(name+'.csv')
 if not f.exists():return []
 with f.open() as h:return list(csv.DictReader(h))
def save(name,obj):
 (P/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),ensure_ascii=False,allow_nan=False),encoding='utf8')
def fn(t,s,m):return P/f'{t}_{s}_{m}.npz'
def loadnet(t,s,m,tag='final'):
 with np.load(fn(t,s,m)) as f:return [f[f'{tag}_{i}'] for i in range(22)]
def pack(d,tag,p):
 for i,v in enumerate(p):d[f'{tag}_{i}']=v.copy()
def mnist(n,kind):
 path=Path('data/mnist')/f"{n}-{kind}-idx{3 if kind=='images' else 1}-ubyte.gz"
 raw=gzip.decompress(path.read_bytes())
 assert struct.unpack('>II',raw[:8])==(2051 if kind=='images' else 2049,60000 if n=='train' else 10000)
 if kind=='images':
  assert struct.unpack('>II',raw[8:16])==(28,28)
  return np.frombuffer(raw,np.uint8,offset=16).reshape(-1,28,28)
 return np.frombuffer(raw,np.uint8,offset=8).astype('i')
def harden(x,seed):
 rng=np.random.default_rng(seed);out=np.empty_like(x)
 for start in range(0,len(x),512):
  img=x[start:start+512];a=len(img)
  dy,dx=rng.integers(-3,4,(2,a,1,1))
  i=np.arange(a)[:,None,None];yy=np.arange(28)[None,:,None];xx=np.arange(28)[None,None,:]
  y=np.pad(img,((0,0),(3,3),(3,3)))[i,yy+3-dy,xx+3-dx].astype('f')/255
  cy,cx=rng.integers(4,18,(2,a,1,1))
  y[(yy>=cy)&(yy<cy+7)&(xx>=cx)&(xx<cx+7)]=0
  out[start:start+a]=np.rint(np.clip(y+.15*rng.standard_normal(y.shape,dtype=np.float32),0,1)*255)
 return out
def addition(ab):
 a,b=ab.T
 d=(ab[:,:,None]//np.array([100,10,1])[None,None,:])%10
 x=np.eye(10,dtype='f')[d].reshape(-1,60)
 return x,((a+b)//100%10).astype('i')
def dataset(t):
 if t=='carry':
  rng=np.random.default_rng(391)
  # Sample unordered pairs once, randomly orient each pair.
  i,j=np.triu_indices(1000);u=rng.choice(len(i),70000,replace=False)
  v=np.column_stack([i[u],j[u]]);order=rng.random(len(v))<.5;v[order]=v[order,::-1]
  assert len(np.unique(v.min(1)*1000+v.max(1)))==70000
  x,y=addition(v)
  return x[:60000],y[:60000],x[60000:],y[60000:],v[60000:]
 def imgs(split,seed):
  a=mnist(split,'images');y=mnist(split,'labels')
  if t=='hard':a=harden(a,seed)
  a=a.reshape(len(y),-1)
  if t=='pair':
   # One-to-one pairing without self matches within each split.
   r=np.random.default_rng(seed).permutation(len(y));idx=np.empty_like(r);idx[r]=np.roll(r,-1)
   assert (idx!=np.arange(len(y))).all()
   y=np.column_stack([y,y[idx]]);a=np.concatenate([a,a[idx]],axis=1)
  return a.astype('f')/255,y
 return *imgs('train',111),*imgs('t10k',331),None
def init(dim,nc,k,seed):
 rng=np.random.default_rng(seed)
 def w(a,b,scale=1):return (rng.normal(size=(a,b))*scale/np.sqrt(a)).astype('f')
 p=[w(dim,64,1.35),np.zeros(64,'f')]
 for i in range(6):p.extend([w(64,k),np.zeros(k,'f'),w(k,64,.35)])
 p.extend([w(64,nc),np.zeros(nc,'f')])
 return p
def bothgrad(p,x,y):
 if y.ndim==1:return gradient(p,x,y,len(y))
 c=[];z=tail(p,stem(p,x),cache=c).reshape(-1,10);h=c.pop()
 r=np.exp(z-z.max(1,keepdims=True));r/=r.sum(1,keepdims=True);r[np.arange(y.size),y.ravel()]-=1
 r=(r/y.size).reshape(len(y),20)
 g=[None]*22;g[20]=h.T@r;g[21]=r.sum(0);r=r@p[-2].T
 for l in reversed(range(6)):
  i=2+3*l;v,u=c[l];g[i+2]=u.T@r;s=(r@p[i+2].T)*(u>0);g[i]=v.T@s;g[i+1]=s.sum(0);r=r+s@p[i].T
 g[0]=x.T@r;g[1]=r.sum(0)
 return g
def score(z,y):
 b=z.reshape(-1,10);n=np.arange(y.size);ok=b.argmax(1)==y.ravel()
 return dict(acc=ok.mean(),loss=(np.logaddexp.reduce(b,1)-b[n,y.ravel()]).mean(),joint=ok.reshape(len(y),-1).all(1).mean(),left=ok.reshape(len(y),-1)[:,0].mean(),right=ok.reshape(len(y),-1)[:,-1].mean())
def predict(p,x):
 return np.vstack([tail(p,stem(p,x[i:i+512])) for i in range(0,len(x),512)])
def lens(p,h):
 c=[];z=tail(p,h,cache=c)
 R=np.broadcast_to(p[-2],(len(h),*p[-2].shape)).copy();out=[p[-2]]
 for l in reversed(range(6)):
  i=2+l*3
  for a in range(0,len(h),4):
   b=R[a:a+4];buf=p[i+2]@b;buf*=(c[l][1][a:a+4]>0)[:,:,None];b+=p[i]@buf
  out.append(R.mean(0))
 return out[::-1],z
def cone(h,L):
 # exact at most two nonnegative directions for 10 classes
 v=L.astype(float);assert v.shape==(64,10)
 H=h.astype(float);G=v.T@v;z=H@v;ii,jj=np.triu_indices(10,1)
 a=G[ii,ii];d=G[jj,jj];b=G[ii,jj];det=a*d-b*b
 assert min(det/(a*d))>1.e-10
 u=(z[:,ii]*d-z[:,jj]*b)/det;w=(z[:,jj]*a-z[:,ii]*b)/det
 sc=np.where((u>=0)&(w>=0),u*z[:,ii]+w*z[:,jj],-np.inf)
 ray=np.maximum(z,0)/np.diag(G);rr=z*ray
 n=np.arange(len(h));i=rr.argmax(1);k=sc.argmax(1);good=sc[n,k]>rr[n,i]
 c=np.zeros_like(z);c[n,i]=ray[n,i];c[good]=0;c[good,ii[k[good]]]=u[good,k[good]];c[good,jj[k[good]]]=w[good,k[good]]
 j=c@v.T
 assert (c>=0).all() and (np.count_nonzero(c,axis=1)<=2).all()
 np.testing.assert_allclose(sq(H-j)+sq(j),sq(H),rtol=2.e-9,atol=2.e-9)
 return c,j
def cut(p,head=0):
 return p[:-2]+[p[-2][:,10*head:10*(head+1)],p[-1][10*head:10*(head+1)]]
def edits(h,z,L,nt,seed):
 a=z.argmax(1);b=(a[None,:]+1+np.random.default_rng(seed).random((9,len(a))).argsort(0)[:nt])%10
 V=np.stack((L.T[np.broadcast_to(a,b.shape)],L.T[b]),-1).astype(float)
 r=np.linalg.pinv(V)@h[None,:,:,None];sw=h+(V@(r[:,:,::-1]-r))[:,:,:,0].astype('f')
 j=cone(h,L)[1]
 return np.vstack([h,(h-j).astype('f'),sw.reshape(-1,64)]),a,b
def diffpack(z,a,b):
 n=len(a);u=z.reshape(-1,n,10);dv=u[2:]-u[0];i=np.arange(n);q=np.arange(len(b))[:,None]
 return centered(u[0]),centered(u[1]-u[0]),dv[q,i,b]-dv[q,i,a],u[0].argmax(1)
def compare(base,test,a,b):
 z,j,d,r=diffpack(base,a,b);v,k,e,t=diffpack(test,a,b)
 return dict(drift=rel(v,z),flip=(r!=t).mean(),rem=rel(k,j),swap=rel(e,d))
def prepare(p,cal,seed,rule,heads=(0,),fees=None):
 fees={} if fees is None else fees
 start=now();h=stem(p,cal);patch=[];n=len(h)
 if rule!='N':
  L,_=lens(p,h);fees['lens']=now()-start;start=now()
  for k in heads:
   j=cone(h,L[0][:,k*10:k*10+10])[1]
   if rule=='P':j=matched(h,j,np.random.default_rng(seed+931+k))
   patch.append((h-j).astype('f'))
  fees['cone']=now()-start;start=now()
 else:L=None
 c=[];tail(p,np.vstack([h]+patch),cache=c);blocks=[]
 def unit(v):return v/(v.mean()+1.e-12)
 for l in range(6):
  i=4+l*3;act=c[l][1];v=act[:n];w=p[i];normal=unit(sq(w)*np.mean(v*v,axis=0))
  sens=[];B=[v]
  for u,k in enumerate(heads if patch else []):
   d=act[n*(u+1):n*(u+2)]-v;gain=sq(centered(w@L[l+1][:,10*k:10*k+10]))
   sens.append(unit(np.mean(d*d,axis=0)*gain))
   B.append(d*(np.linalg.norm(v)/max(np.linalg.norm(d),1.e-9)/np.sqrt(np.float32(len(patch)))))
  score=normal+np.mean(sens,axis=0) if sens else normal
  B=np.vstack(B);G=(B.T@B).astype(float)
  blocks.append((np.argsort(-score),G,B.T@(B@w),.002*G.trace()/M,normal,score))
 fees['build']=now()-start
 return blocks,L
def project(p,blocks,k):
 if k==M:return [w.copy() for w in p]
 q=p[:2]
 for l,(order,G,b,ridge,*_) in enumerate(blocks):
  i=2+l*3;ix=np.sort(order[:k]);old=p[i+2][ix]
  w=np.linalg.solve(G[np.ix_(ix,ix)]+ridge*np.eye(k),b[ix]+ridge*old).astype('f')
  q.extend([p[i][:,ix].copy(),p[i+1][ix],w])
 return q+p[-2:]
def gate(r):return r['drift']<=.16 and r['flip']<=.04 and r['rem']<=.25 and r['swap']<=.20
def handoff(p,m,u,cal,seed,mode,fees,grid):
 blocks,L=prepare(p,cal[:448],seed,mode,fees=fees)
 start=now()
 if mode=='A':
  h=stem(p,cal[448:]);z=tail(p,h)
  ins,a,b=edits(h,z,L[0],4,seed+75);ref=tail(p,ins)
  for k in [32,48,64,80,96,128,160,192]:
   q=project(p,blocks,k);r=compare(ref,tail(q,ins),a,b)
   grid.append(dict(k=k,ok=int(gate(r)),**r))
   if gate(r):break
  assert gate(r)
 else:k=K;q=project(p,blocks,k)
 ids=np.array([np.sort(t[0][:k]) for t in blocks])
 if k<M:
  for state in [m,u]:
   for l,ix in enumerate(ids):
    i=2+l*3;state[i]=state[i][:,ix].copy();state[i+1]=state[i+1][ix];state[i+2]=np.zeros_like(q[i+2])
 fees['solve']=now()-start
 return q,ids
def training(task,data,seed,mode):
 x,y,t,v,extra=data
 gc.collect();wall=now();cpu=time.process_time();up=uptime()
 fees=dict(lens=0.,cone=0.,build=0.,solve=0.);initk=K if mode=='S' else M
 p=init(x.shape[1],10 if y.ndim==1 else 20,initk,seed);m=[np.zeros_like(a) for a in p];u=[np.zeros_like(a) for a in p]
 rng=np.random.default_rng(seed+130);shots={};points=[];grid=[];over=fee=0.;step=0
 def snap(tag):
  nonlocal over
  start=now();points.append(dict(tag=tag,step=step,elapsed=start-wall-over,k=p[2].shape[1]))
  pack(shots,tag,p);over+=now()-start
 for e in range(E):
  order=rng.permutation(len(x))
  for a in range(0,len(x),BS):
   idx=order[a:a+BS];step+=1
   adam(p,m,u,bothgrad(p,x[idx],y[idx]),step)
   if step in (16,64):snap('u'+str(step))
  snap('e'+str(e+1))
  if e==0 and mode not in 'FS':
   begin=now();p,ids=handoff(p,m,u,x[order[:640]],seed,mode,fees,grid);fee=now()-begin
   snap('post');shots['ids']=ids
 total=now()-wall;cpu=time.process_time()-cpu;awake=uptime()-up
 assert abs(total-awake)<.8,(total,awake)
 row=dict(k=p[2].shape[1],steps=step,params=sum(a.size for a in p),sec=total-over,wall=total,cpu=cpu,copy=over,handoff=fee,**fees)
 return row,shots,points,grid
def run(task,s,ms):
 d=dataset(task);x,y,t,v,a=d
 for i,mode in enumerate(ms):
  key=dict(task=task,seed=s,mode=mode)
  if any(r['task']==task and r['seed']==str(s) and r['mode']==mode for r in get('fit')):continue
  row,shots,points,grid=training(task,d,s,mode)
  p=[shots[f'e{E}_{j}'] for j in range(22)];pred=predict(p,t)
  pack(shots,'final',p)
  assert row['steps']==1410
  np.savez(fn(task,s,mode),**shots)
  put('steps',[{**key,**r} for r in points]);put('gate',[{**key,**r} for r in grid])
  row.update(score(pred,v));put('fit',[dict(**key,order=i,**row)])
  print(task,s,mode,row['k'],round(row['sec'],3),round(row['acc'],5),round(row['handoff'],4),flush=True)
def main():
 for j,seed in enumerate(SEEDS):
  for i,t in enumerate(TASKS):
   if t=='pair':modes='F'
   else:
    a=(i+2*j)%5;modes=MODES[a:]+MODES[:a]
   run(t,seed,modes)
if __name__=='__main__':
 with threadpool_limits(1):
  if len(sys.argv)==1:main()
  else:run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
