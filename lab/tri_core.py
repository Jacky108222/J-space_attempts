import loc_train as lt
from loc_train import *
import os,platform
OUT=Path('tri_space')
SEEDS=[17,29,43,61,83]
WIDTHS=[32,48,64,96,128,160,192,256,320,384]
def save(name,values):
 (OUT/(name+'.json')).write_text(json.dumps(values,default=lambda q:q.tolist(),allow_nan=False,ensure_ascii=False),encoding='utf8')
def put(name,r):
 file=OUT/(name+'.csv');new=not file.exists()
 with file.open('a',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r))
  if new:w.writeheader()
  w.writerow(r)
def load(name):
 def conv(v):
  try:return float(v)
  except ValueError:return v
 return [{k:conv(v) for k,v in r.items()} for r in csv.DictReader((OUT/(name+'.csv')).open())]
def data(fresh=False):
 if fresh or not (OUT/'new.npz').exists():
  home=Path(sysconfig.get_path('stdlib'))
  names=['base64','bz2','graphlib','locale','shlex','statistics','uuid','weakref']
  train={r['file'] for r in json.loads((ROOT/'manifest.json').read_text())}
  xx=[];yy=[];ids=[];manifest=[]
  for name in names:
   path=home/(name+'.py');assert path.name not in train
   s=path.read_text(encoding='utf8');k=(len(s)-4097)//2;assert k>0
   c=encode(s[k:k+4097]);x,y=features(c)
   xx.append(x);yy.append(y);ids.append(c[:-1])
   manifest.append(dict(name=name,start=k,sha=hashlib.sha256(path.read_bytes()).hexdigest()))
  save('newfiles',manifest)
  np.savez(OUT/'new.npz',x=np.vstack(xx),y=np.concatenate(yy),ids=np.concatenate(ids))
 with np.load(OUT/'new.npz') as f:return f['x'],f['y'],f['ids']
def jac(p,h):
 cache=[];z=tail(p,h,cache=cache);cache.pop()
 R=np.broadcast_to(p[-2],(len(h),W,C));L=[p[-2]]
 for i in reversed(range(D)):
  j=2+3*i;R=R+p[j]@((p[j+2]@R)*(cache[i][1]>0)[:,:,None])
  L.append(R.mean(0))
 return L[::-1],z
def patchset(h,z,J,k,seed,strength=1.):
 n=len(h);a=z.argmax(1)
 rng=np.random.default_rng(seed+1222);targets=(a[None,:]+1+rng.random((47,n)).argsort(0)[:k])%C
 V=np.stack([J.T[np.broadcast_to(a,targets.shape)],J.T[targets]],axis=-1).astype(float)
 c=(np.linalg.pinv(V)@h[None,:,:,None])[:,:,:,0]
 delta=(V@(c[:,:,::-1]-c)[:,:,:,None])[:,:,:,0].astype('f')
 return np.concatenate([h,h+strength*delta.reshape(-1,n,W)[0]]) if k==1 else np.vstack([h,(h+strength*delta).reshape(-1,W)]),a,targets
def responses(z,a,b):
 n=len(a);q=z.reshape(-1,n,C);d=q[1:]-q[0];j=np.arange(len(b))[:,None];r=np.arange(n)
 return d[j,r,b]-d[j,r,a]
def rel(y,x):return float(np.linalg.norm(y-x)/max(1e-10,np.linalg.norm(x)))
def compare(base,z,a,b):
 n=len(a);d=responses(base,a,b);r=responses(z,a,b);er=abs(r-d)/np.maximum(1,abs(d))
 norm=np.linalg.norm(centered(z[:n]-base[:n]),axis=-1)/np.maximum(1e-8,np.linalg.norm(centered(base[:n]),axis=-1))
 win=z[:n].argmax(1)==a
 return dict(drift=rel(centered(z[:n]),centered(base[:n])),flip=float(1-win.mean()),err=rel(r,d),pass1=float((er<=.10).mean()),allpass=float(((er.max(0)<=.10)&(norm<=.05)&win).mean()))
def setup(p,cal,seed,how):
 h=stem(p,cal);J,z=jac(p,h)
 allh,a,ts=patchset(h,z,J[0],3,seed)
 n=len(h);store=[];cache=[]
 tail(p,allh,cache=cache)
 for l in range(D):
  j=2+3*l;u=cache[l][1];q=p[j+2];v=u[:n];diff=(u[n:].reshape(-1,n,M)-v).reshape(-1,M)
  def unit(y):return y/(y.mean()+1e-12)
  normal=unit((v*v).mean(0)*(q*q).sum(1))
  influence=unit((diff*diff).mean(0)*np.sum(centered(q@J[l+1])**2,1))
  score=normal+influence
  if how=='N':score=normal
  if how=='R':score=np.random.default_rng(seed*10+l).random(M)
  order=np.argsort(-score)
  H=v if how=='N' else np.vstack([v,diff*(np.linalg.norm(v)/max(np.linalg.norm(diff),1e-9))])
  Y=H@q
  G=(H.T@H).astype(float);ridge=.002*G.trace()/M
  store.append((order,G,H.T@Y,ridge,score))
 return J[0],store
def project(p,blocks,k,cut=False):
 if k==M:return [a.copy() for a in p]
 result=p[:2]
 for l,(order,G,b,ridge,_) in enumerate(blocks):
  j=2+3*l;ix=np.sort(order[:k])
  if cut:w=p[j+2][ix]
  else:
   old=p[j+2][ix]
   w=np.linalg.solve(G[np.ix_(ix,ix)]+ridge*np.eye(k),b[ix]+ridge*old).astype('f')
  result.extend([p[j][:,ix].copy(),p[j+1][ix],w])
 return result+p[-2:]
def choose_width(p,x,seed,how='J',budget=None):
 J,store=setup(p,x[:448],seed,how)
 h=stem(p,x[448:]);probe,a,b=patchset(h,tail(p,h),J,4,seed+47);base=tail(p,probe)
 rows=[];chosen=None
 for k in WIDTHS if budget is None else [budget]:
  q=project(p,store,k)
  row=compare(base,tail(q,probe),a,b);rows.append(dict(seed=seed,mode=how,k=k,**row))
  if row['drift']<=.22 and row['err']<=.12 and row['flip']<=.22 and chosen is None:chosen=k
  if chosen is not None and how!='pilot':break
 return q,rows,J,store
def train_ep(p,m,u,x,y,order,e):
 for j in range(0,len(x),BS):
  r=order[j:j+BS];adam(p,m,u,gradient(p,x[r],y[r],len(r)),e*(len(x)//BS)+j//BS+1)
def zero(p):return [np.zeros_like(w) for w in p]
def begin(seed,dim):
 old=lt.M;lt.M=dim
 try:p=init(seed)
 finally:lt.M=old
 return p,zero(p),zero(p),np.random.default_rng(seed+130)
def pilot():
 x,y,*_=read();p,m,u,rng=begin(991,M);order=rng.permutation(len(x));train_ep(p,m,u,x,y,order,0)
 q,rows,J,store=choose_width(p,x[order[:640]],991,'pilot')
 for r in rows:print(r);put('pilot',r)
if __name__=='__main__':
 with threadpool_limits(1):data(True);pilot()


