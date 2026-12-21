from tri_core import *
def keys(x):
 q=x[:,:192].reshape(-1,4,C);return np.sum((q.argmax(-1)+(q.max(-1)==0)*C)*np.array([1,49,2401,117649]),1)
def merge(x,y,p,J,seed,how):
 k=keys(x);rng=np.random.default_rng(seed+202)
 if how=='T':
  # Sort equal suffixes using two axes of the contribution of older memory.
  j1=J[:,27]-J[:,:26].mean(1);j2=J[:,28]-J[:,27]
  a=x[:,192:]@(p[0][192:]@np.stack([j1,j2],axis=1))
  u=a/np.maximum(a.std(0),1e-6);sub=np.lexsort((u[:,1],np.floor(u[:,0]*2),k))
 else:sub=np.lexsort((rng.random(len(x)),k))
 ks=k[sub];pos=np.arange(len(x));starts=np.maximum.accumulate(np.where(np.r_[1,np.diff(ks)]!=0,pos,0))
 left=np.flatnonzero(((pos-starts)%8)==0);idx=np.r_[np.diff(left),len(x)-left[-1]]
 Q=np.add.reduceat(x[sub],left,axis=0)/idx.astype('f')[:,None]
 Y=np.add.reduceat(np.eye(C,dtype='f')[y[sub]],left,axis=0)
 assert np.array_equal(Y.sum(0),np.bincount(y,minlength=C)) and idx.max()<=8
 return Q,Y,idx
def softgrad(p,x,y):
 q=[];z=tail(p,stem(p,x),cache=q);last=q.pop()
 r=np.exp(z-z.max(1,keepdims=True));r/=r.sum(1,keepdims=True);r*=y.sum(1,keepdims=True);r-=y;r/=BS
 g=[0]*len(p);g[-2]=last.T@r;g[-1]=r.sum(0);r=r@p[-2].T
 for i in reversed(range(D)):
  j=2+3*i;s,u=q[i];g[j+2]=u.T@r;t=(r@p[j+2].T)*(u>0);g[j]=s.T@t;g[j+1]=t.sum(0);r=r+t@p[j].T
 g[0]=x.T@r;g[1]=r.sum(0)
 return g
def fit(seed,mode,x,y,width=None,trace=False):
 direct=mode=='S';compress=mode not in ['F','S'];merged=mode in ['T','B','R']
 dim=width if direct else M
 logs=[];rows=[];cal=prep=0.;n=len(x);w=dim;it=0;hist=[];updates=len(x)//BS;assert len(x)%BS==0
 gc.collect();st=clock();p,m,u,rng=begin(seed,dim)
 for e in range(6):
  if e==0 or not merged or (mode=='R' and e==5):
   order=rng.permutation(len(x))
   train_ep(p,m,u,x,y,order,e)
  else:
   for j,ix in enumerate(np.array_split(rng.permutation(n),updates)):
    adam(p,m,u,softgrad(p,X[ix],Y[ix]),e*updates+j+1)
  it+=updates
  if trace:hist.append((e+1,0,[v.copy() for v in p]))
  if e==0:
   warm=clock()-st
   if compress:
    tic=clock()
    p,rows,J,store=choose_width(p,x[order[:640]],seed,'N' if mode=='N' else 'J',width if mode=='N' else None)
    w=p[2].shape[1]
    # Retain first layer, output and input-to-ReLU moment coordinates. Reset refitted writes.
    for opt in [m,u]:
     for i,block in enumerate(store):
      ix=np.sort(block[0][:w]);j=2+3*i
      opt[j]=opt[j][:,ix].copy();opt[j+1]=opt[j+1][ix];opt[j+2]=np.zeros_like(p[j+2])
    cal=clock()-tic
    if trace:hist.append((1,1,[v.copy() for v in p]))
    if merged:
     tic=clock();X,Y,weights=merge(x,y,p,J,seed,'T' if mode=='R' else mode);n=len(X)
     prep=clock()-tic
  logs.append(clock()-st)
 sec=clock()-st
 assert it==updates*6
 return p,dict(seed=seed,mode=mode,k=w,params=count(p),sec=sec,warm=warm,select=cal,merge=prep,post=sec-warm-cal-prep,steps=it,visits=(len(x)*2+n*4 if mode=='R' else len(x)+n*5),n=n),logs,rows,hist
def test(p,x,y):
 return evaluate(np.concatenate([tail(p,stem(p,x[j:j+512])) for j in range(0,len(x),512)]),y)
def restore2(mode,seed):
 with np.load(OUT/f'{mode}{seed}.npz') as f:return [f[k] for k in f.files]
def run():
 x,y,*_=read();t,v,_=data()
 for pair in sys.argv[1:]:
  seed=int(pair[1:]);mode=pair[0];fn=OUT/(pair+'.npz')
  if fn.exists():continue
  width=restore2('J',seed)[2].shape[1] if mode in 'NS' else None
  p,row,logs,rows,_=fit(seed,mode,x,y,width)
  row.update(test(p,t,v))
  np.savez(fn,*p);put('train',row)
  if mode=='J':
   for q in rows:put('search',q)
  for e,tm in enumerate(logs):put('curve',dict(seed=seed,mode=mode,ep=e+1,time=tm))
  print(pair,row['k'],round(row['sec'],2),round(row['acc'],4),round(row['bpc'],4),row['n'],flush=True)
if __name__=='__main__':
 with threadpool_limits(1):run()


