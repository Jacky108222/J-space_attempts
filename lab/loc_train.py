from loc_data import *
import csv,time,sys,gc
from threadpoolctl import threadpool_limits
from time import perf_counter as clock
D=6;W=64;M=384;PACK=8;N=M//PACK;BS=256;E=6
def init(seed):
 rng=np.random.default_rng(seed)
 def w(a,b,s=1.):return (rng.normal(size=(a,b))*s/np.sqrt(a)).astype('f')
 p=[w(6*C,W,3.),np.zeros(W,'f')]
 for i in range(D):p.extend([w(W,M),np.zeros(M,'f'),w(M,W,.35)])
 return p+[w(W,C),np.zeros(C,'f')]
def stem(p,x):return x@p[0]+p[1]
def tail(p,h,start=0,cache=None):
 for i in range(start,D):
  j=2+3*i
  u=np.maximum(h@p[j]+p[j+1],0)
  if cache is not None:cache.append((h,u))
  h=h+u@p[j+2]
 if cache is not None:cache.append(h)
 return h@p[-2]+p[-1]
def lens(p,x):
 cache=[];h=stem(p,x);z=tail(p,h,cache=cache);cache.pop()
 R=np.broadcast_to(p[-2],(len(x),W,C))
 for i in range(D-1,-1,-1):
  j=2+3*i
  R=R+p[j]@((p[j+2]@R)*(cache[i][1]>0)[:,:,None])
 return R.mean(0),z
def intervention(h,z,J,seed):
 a=z.argmax(1);b=(a+np.random.default_rng(seed+173).integers(1,C,len(a)))%C
 V=np.stack([J.T[a],J.T[b]],axis=2).astype(float)
 c=(np.linalg.pinv(V)@h[:,:,None])[:,:,0]
 delta=(V@(c[:,::-1]-c)[:,:,None])[:,:,0].astype('f')
 return a,b,delta
def centered(z):return z-z.mean(-1,keepdims=True)
def effects(p,x,J,z,seed):
 # For every pack remove its residual write, then run the true suffix again.
 h=stem(p,x);a,b,delta=intervention(h,z,J,seed)
 q=[];zh=tail(p,np.concatenate((h,h+delta)),cache=q);q.pop()
 n=len(x);r=np.arange(n)
 def gap(z):return z[...,r,b]-z[...,r,a]
 response=gap(zh[n:]-zh[:n])
 scores=[]
 for i,(hh,u) in enumerate(q):
  w=p[4+3*i];hnext=hh+u@w
  bypack=u.reshape(2*n,N,PACK).transpose(1,0,2)@w.reshape(N,PACK,W)
  layer=[]
  for k in range(0,N,8):
   suffix=tail(p,(hnext-bypack[k:k+8]).reshape(-1,W),i+1).reshape(-1,2*n,C)
   obs=(centered(suffix[:,:n]-zh[:n])**2).mean(-1)
   err=(gap(suffix[:,n:]-suffix[:,:n])-response)**2
   layer.append((obs,err))
  obs,err=(np.concatenate(s) for s in zip(*layer))
  scores.append([obs,err])
 return np.asarray(scores)
def allocate(sc,ids,mode,seed):
 # A common prefix shared across groups is placed between private banks.
 lev=sc/(sc.mean(axis=(2,3),keepdims=True)+1e-12)
 score=lev.mean(1) if mode!='O' else lev[:,0]
 a=score[:,:,~ids].mean(-1);b=score[:,:,ids].mean(-1)
 assert ids.sum()>0 and (~ids).sum()>0
 I=[]
 for i,(l,r) in enumerate(zip(a,b)):
  total=l+r;rank=np.argsort(-total);delta=l-r
  if mode=='G':seq=np.sort(rank[:16])
  elif mode=='L':
   left=np.argsort(-delta)[:24]
   seq=np.r_[np.sort(left),np.setdiff1d(np.arange(N),left)]
  elif mode=='B':seq=np.random.default_rng(361+seed+i).permutation(N)[:24]
  else:
   both=rank[:8];rest=rank[8:]
   # alternate taking best available marginal value for each route
   left=[];right=[];free=set(rest.tolist())
   for turn in range(16):
    use0=(i+turn)%2==0
    val=l if use0 else r
    pick=max(free,key=lambda j:(val[j],-j));free.remove(pick)
    (left if use0 else right).append(pick)
   seq=np.r_[sorted(left),sorted(both),sorted(right)]
  I.append(seq)
 return np.array(I),a,b
def plan(p,x,mode,seed):
 J,z=lens(p,x)
 # Forecast a blank relative to a letter before doing the six blocks.
 v=J[:,27]-J[:,:26].mean(1)
 if mode=='R':v=np.random.default_rng(seed+387).normal(size=W).astype('f')
 v=v/np.linalg.norm(v)
 threshold=np.median(stem(p,x)@v)
 g=p[0]@v;d=p[1]@v-threshold
 ids=x@g+d>=0
 sc=effects(p,x,J,z,seed)
 I,a,b=allocate(sc,ids,mode,seed)
 return g,d,I,dict(J=J,v=v,threshold=threshold,left=a,right=b,part=sc.mean(-1),A0=p[0].copy(),b0=p[1].copy())
def compact(p,I):
 q=p[:2]
 for i,groups in enumerate(I):
  j=2+3*i;ix=(PACK*groups[:,None]+np.arange(PACK)).ravel()
  q.extend([p[j][:,ix].copy(),p[j+1][ix],p[j+2][ix].copy()])
 return q+p[-2:]
def slice_bank(p,mode,r):
 if mode in ['G','F']:return p
 m=192 if mode=='L' else 128
 a=r*(192 if mode=='L' else 64);sl=slice(a,a+m)
 q=p[:2]
 for i in range(D):
  j=2+3*i;q.extend([p[j][:,sl],p[j+1][sl],p[j+2][sl]])
 return q+p[-2:]
def gradient(p,x,y,total):
 h=stem(p,x);q=[];z=tail(p,h,cache=q);last=q.pop()
 r=np.exp(z-z.max(1,keepdims=True));r/=r.sum(1,keepdims=True);r[np.arange(len(y)),y]-=1;r/=total
 g=[0]*len(p);g[-2]=last.T@r;g[-1]=r.sum(0);r=r@p[-2].T
 for i in reversed(range(D)):
  j=2+3*i;s,u=q[i]
  g[j+2]=u.T@r;t=(r@p[j+2].T)*(u>0);g[j]=s.T@t;g[j+1]=t.sum(0);r=r+t@p[j].T
 g[0]=x.T@r;g[1]=r.sum(0)
 return g
def routedgrad(p,banks,mode,x,y,ids):
 if ids is None:return gradient(p,x,y,len(x))
 g=[np.zeros_like(w) for w in p]
 for k in range(2):
  sel=np.flatnonzero(ids==k)
  if len(sel):
   d=gradient(banks[k],x[sel],y[sel],len(y))
   for dest,src in zip(slice_bank(g,mode,k),d):dest+=src
 return g
def adam(p,m,u,g,t):
 lr=np.float32(.0015*np.sqrt(1-.999**t)/(1-.9**t))
 for a,b,c,e in zip(p,m,u,g):
  b*=.9;b+=.1*e;c*=.999;c+=.001*e*e;a-=lr*b/(np.sqrt(c)+1e-8)
def count(p):return sum(a.size for a in p)
def evaluate(z,y):
 return dict(acc=float((z.argmax(1)==y).mean()),bpc=float(np.mean(np.logaddexp.reduce(z,1)-z[np.arange(len(y)),y])/np.log(2)))
def predict(p,mode,x,ids=None):
 if ids is None:return tail(p,stem(p,x))
 z=np.empty((len(x),C),'f')
 for i in range(2):
  sel=ids==i;bank=slice_bank(p,mode,i)
  if sel.any():z[sel]=tail(bank,stem(bank,x[sel]))
 return z
def append(file,row):
 f=ROOT/(file+'.csv');new=not f.exists()
 with f.open('a',newline='') as out:
  w=csv.DictWriter(out,fieldnames=list(row)); 
  if new:w.writeheader()
  w.writerow(row)
def fit(seed,mode,x,y):
 start=clock();rng=np.random.default_rng(seed+130);p=init(seed)
 m=[np.zeros_like(w) for w in p];u=[q.copy() for q in m]
 g=np.zeros(6*C,'f');d=np.float32(0);I=np.tile(np.arange(N),(D,1));extras={}
 it=0;cal=0;banks=None;timeline=[];rates=[]
 for ep in range(E):
  order=rng.permutation(len(x));n1=0
  for j in range(0,len(x),BS):
   idx=order[j:j+BS];inp=x[idx];labels=y[idx];it+=1
   ids=None if banks is None else inp@g+d>=0
   if ids is not None:n1+=int(ids.sum())
   grad=routedgrad(p,banks,mode,inp,labels,ids)
   adam(p,m,u,grad,it)
  if ep==0:
   warm=clock()-start
   if mode!='F':
    tic=clock();g,d,I,extras=plan(p,x[order[:192]],mode,seed)
    p,m,u=[compact(arr,I) for arr in (p,m,u)]
    if mode!='G':banks=[slice_bank(p,mode,i) for i in range(2)]
    cal=clock()-tic
  timeline.append(clock()-start);rates.append(n1/len(x))
 sec=clock()-start
 dynamic=banks is not None
 info=dict(seed=seed,mode=mode,sec=sec,warm=warm,cal=cal,after=sec-warm-cal,steps=it,params=count(p)+(g.size+1 if dynamic else 0),active=count(banks[0] if dynamic else p)+(g.size+1 if dynamic else 0),rate=rates[-1])
 return p,g,d,I,extras,info,timeline
def run(seed,mode,data):
 x,y,t,v,_=data;gc.collect()
 p,g,d,I,ext,row,times=fit(seed,mode,x,y)
 route=None if mode in 'FG' else t@g+d>=0
 z=predict(p,mode,t,route)
 row.update(**evaluate(z,v),test_rate=0 if route is None else float(route.mean()))
 np.savez(ROOT/f'{mode}{seed}.npz',*p,g=g,d=d,I=I,**ext)
 append('train',row)
 for i,tm in enumerate(times):append('timecurve',dict(seed=seed,mode=mode,epoch=i+1,sec=tm))
 print(row,flush=True)
def restore(mode,seed):
 with np.load(ROOT/f'{mode}{seed}.npz') as f:
  p=[f['arr_'+str(i)] for i in range(3*D+4)]
  return p,{k:f[k] for k in f.files if not k.startswith('arr_')}
if __name__=='__main__':
 data=read()
 with threadpool_limits(1):
  for pair in sys.argv[1:]:
   seed=int(pair[1:]);mode=pair[0]
   if (ROOT/f'{pair}.npz').exists():continue
   run(seed,mode,data)

