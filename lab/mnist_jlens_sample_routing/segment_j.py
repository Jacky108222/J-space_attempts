"""Serial channel segments with exact input-conditioned local-Jacobian edges."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from pathlib import Path
import gzip,json,random,statistics
from time import perf_counter as tick

ROOT=Path(__file__).parent
L=.5
LR=.015
N=4096
def data(prefix):
    root=ROOT.parent/'data/mnist'
    def read(name,skip):
        with gzip.open(root/(prefix+'-'+name+'-idx'+('3' if skip==16 else '1')+'-ubyte.gz')) as f:
            return np.frombuffer(f.read()[skip:],np.uint8)
    return read('images',16).reshape(-1,784).astype('f')/255,read('labels',8)

def init(seed,k):
    rng=np.random.default_rng(seed)
    r=lambda shape: rng.uniform(-1,1,shape).astype('f')/np.sqrt(np.float32(shape[-1]))
    P=r((128,784)); C=r((10,128))
    d=128//k
    return [P,np.zeros(128,'f'),r((k,d,d))*1.6,np.zeros((k,d),'f'),C,np.zeros(10,'f')]

def gate(kind,mask,i,avg):
    if kind=='jac': return mask
    if kind=='shift': return np.roll(mask,mask.shape[-1]//2,axis=-1)
    if kind=='mean': return avg[i]
    if kind=='half': return .5
    return 1.

def forward(p,x,kind,avg=None,cache=False):
    P,b,W,c,C,e=p
    k,d=c.shape
    s=(x@P.T+b).reshape(*x.shape[:-1],k,d)
    h=np.empty_like(s)
    for i in range(k):
        z=s[...,i,:]@W[i].T+c[i]
        if i and kind!='off':
            prev=h[...,i-1,:]
            z+=L*gate(kind,prev>0,i-1,avg)*(prev@W[i-1].T)
        h[...,i,:]=np.maximum(z,0)
    logits=h.reshape(*x.shape[:-1],128)@C.T+e
    return (logits,s,h) if cache else logits

def grad(p,x,y,kind):
    P,b,W,c,C,e=p
    z,s,h=forward(p,x,kind,cache=True)
    g=np.exp(z-z.max());g/=g.sum();g[y]-=1
    dh=(C.T@g).reshape(c.shape)
    ds=np.empty_like(s)
    dw=np.empty_like(W)
    dc=np.empty_like(c)
    for i in reversed(range(len(W))):
        dc[i]=dh[i]*(h[i]>0)
        dw[i]=np.outer(dc[i],s[i])
        ds[i]=W[i].T@dc[i]
        if i<len(W)-1 and kind!='off':
            r=L*gate(kind,h[i]>0,i,None)*dc[i+1]
            dw[i]+=np.outer(r,h[i])
    # dh at previous stage also receives the edge contribution
        if i and kind!='off':
            dh[i-1]+=W[i-1].T@(L*gate(kind,h[i-1]>0,i-1,None)*dc[i])
    return z,[np.outer(ds.ravel(),x),ds.ravel(),dw,dc,np.outer(g,h.ravel()),g],h

def check():
    rng=np.random.default_rng(19)
    for kind in ('off','plain','jac','shift'):
        p=[w.astype('d') for w in init(11,4)]
        x=rng.normal(size=784)
        z,G,h=grad(p,x,3,kind)
        np.testing.assert_allclose(z,forward(p,x[None],kind)[0],atol=1e-10)
        def loss(q):
            a=forward(q,x,kind)
            return np.logaddexp.reduce(a)-a[3]
        for j,w in enumerate(p):
            u=rng.normal(size=w.shape);u/=np.linalg.norm(u)
            q=p.copy();q[j]=w+1e-6*u
            r=p.copy();r[j]=w-1e-6*u
            np.testing.assert_allclose((loss(q)-loss(r))/2e-6,(G[j]*u).sum(),atol=1e-7)
    print('24 gradient checks passed',flush=True)

def run(seed,k,kind,train,test):
    p=init(seed,k)
    x,y=train
    X,Y=test
    hits=0; total=0; trace=[]; masks=np.zeros_like(p[3]); events=[]
    for i,(a,b) in enumerate(zip(x,y),1):
        t=tick()
        z,G,h=grad(p,a,b,kind)
        guess=int(z.argmax())
        for w,g in zip(p,G): w-=LR*g
        total+=tick()-t
        hits+=guess==b
        masks+=h>0
        if i<=8: events.append([int(b),guess,(h>0).sum(1).tolist()])
        if i in (1,8,64,256,512,1024,2048,N): trace.append([i,int(hits),total])
    assert all(np.isfinite(w).all() for w in p)
    avg=masks/N
    results={}
    for mode in (['jac','plain','mean','off','shift'] if kind=='jac' and k>1 else [kind]):
        z=forward(p,X,mode,avg)
        results[mode]=float((z.argmax(1)==Y).mean())
    info=dict(seed=seed,k=k,kind=kind,seconds=total,online=hits/N,acc=results,trace=trace,
              bytes=sum(w.nbytes for w in p),first=events)
    print(seed,k,kind,round(total,3),round(hits/N,4),results,flush=True)
    return info,p,avg

def bench(models,X,seed):
    rng=random.Random(seed)
    times={name:[] for name in models}
    for name,(p,mode,avg) in models.items():
        v=forward(p,X[:64],mode,avg)
        np.testing.assert_allclose(v,np.stack([forward(p,a,mode,avg) for a in X[:64]]),atol=2e-5,rtol=2e-5)
    for _ in range(7):
        for name in rng.sample(list(models),len(models)):
            p,mode,avg=models[name]
            t=tick()
            for a in X[:1024]: forward(p,a,mode,avg).argmax()
            times[name].append((tick()-t)*1e6/1024)
    print('us', {n:round(statistics.median(v),2) for n,v in times.items()},flush=True)
    return times

if __name__=='__main__':
    check()
    X,Y=data('train');test=data('t10k')
    out=[]
    for seed in (17,31,47):
        ids=np.random.default_rng(seed+700).permutation(len(Y))[:N]
        train=(X[ids],Y[ids])
        cases=[(1,'off'),(2,'jac'),(4,'jac'),(4,'plain'),(4,'off'),(4,'shift'),(8,'jac')]
        rows=[]; models={}
        for k,kind in random.Random(seed).sample(cases,len(cases)):
            info,p,avg=run(seed,k,kind,train,test)
            rows.append(info)
            models[str(k)+kind]=(p,kind,avg)
            if k==4 and kind=='jac':
                models['4jac_mean']=(p,'mean',avg)
                models['4jac_off']=(p,'off',avg)
                models['4jac_plain']=(p,'plain',avg)
        out.append(dict(rows=rows,times=bench(models,test[0],seed),numpy=np.__version__))
        (ROOT/'segment_j.json').write_text(json.dumps(out,indent=2))

