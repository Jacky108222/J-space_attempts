"""Single-entry, last-exit local-Jacobian recursion. CPU FP32, per-input SGD."""
from segment_j import np,ROOT,data,random,json,tick,statistics
N=4096
EPS=1e-4
def init(seed,k,d):
    rng=np.random.default_rng(seed)
    def w(m,n,a):
        return (rng.uniform(-1,1,(m,n))*np.sqrt(3*a/n)).astype('f')
    return [w(d,784,1),np.zeros(d,'f'),w(d,d,2),np.zeros((k,d),'f'),w(10,d,1/3),np.zeros(10,'f')]

def calc(p,x,op,y=None,diag=False,detach=False):
    P,b,W,B,C,e=p
    u=P@x+b
    h=np.maximum(u,0)
    tape=[]
    I=None
    if op in ('res','blend'): I=np.eye(len(h),dtype=W.dtype)
    for i,bi in enumerate(B):
        spec=None
        if not i or op=='tied': A=W
        elif op=='res': A=I+.5*J
        elif op=='blend': A=.75*I+.25*J
        elif op=='norm':
            if y is None:
                scale=np.linalg.svd(J,compute_uv=False)[0]+EPS
            else:
                U,S,V=np.linalg.svd(J,full_matrices=False)
                scale=S[0]+EPS
                spec=scale,U[:,0].copy(),V[0].copy()
            A=J/scale
        else: A=J
        z=A@h+bi
        g=(z>0).astype(W.dtype)
        if op=='leak': g=.1+.9*g
        if op=='abs': g=2*g-1
        if y is not None: tape.append((h,A,g,spec))
        h=z*g
        if i+1<len(B) and op!='tied': J=g[:,None]*A
    logits=C@h+e
    if y is None: return logits
    r=np.exp(logits-logits.max()); r/=r.sum();r[y]-=1
    dC=np.outer(r,h)
    dh=C.T@r
    dB=np.empty_like(B)
    dW=np.zeros_like(W)
    M=None
    profile=[]
    for i in reversed(range(len(B))):
        prev,A,g,spec=tape[i]
        dz=dh*g
        if diag:
            a=g[:,None]*A
            profile.append([np.linalg.norm(h),np.mean(h>0),np.mean(np.any(a!=0,axis=1)),np.linalg.norm(dh),np.linalg.norm(dz),np.linalg.norm(a)])
        dB[i]=dz
        T=np.outer(dz,prev)
        if M is not None and not detach: T+=g[:,None]*M
        dh=A.T@dz
        if not i or op=='tied': dW+=T
        elif op=='res': M=.5*T
        elif op=='blend': M=.25*T
        elif op=='norm':
            scale,v,w=spec
            M=(T-np.sum(T*A)*np.outer(v,w))/scale
        else: M=T
        h=prev
    du=dh*(u>0)
    return logits,[np.outer(du,x),du,dW,dB,dC,r],profile[::-1]

def check():
    rng=np.random.default_rng(9)
    for op in ('pure','tied','norm','res','blend','leak','abs'):
        p=[a.astype('d') for a in init(29,4,16)]
        p[3][:]=rng.normal(0,.1,p[3].shape)
        x=rng.normal(size=784)
        z,G,_=calc(p,x,op,3)
        def loss(q):
            v=calc(q,x,op)
            return np.logaddexp.reduce(v)-v[3]
        for i,w in enumerate(p):
            v=rng.normal(size=w.shape);v/=np.linalg.norm(v)
            plus=p.copy();minus=p.copy()
            plus[i]=w+1e-6*v;minus[i]=w-1e-6*v
            np.testing.assert_allclose((loss(plus)-loss(minus))/2e-6,np.sum(G[i]*v),atol=2e-6)
    print('42 gradient checks passed',flush=True)

def predict(p,X,op):
    P,b,W,B,C,e=p
    h=np.maximum(X@P.T+b,0)
    # J = diag(a) W + diag(t), per input
    a=t=0
    for i,bi in enumerate(B):
        if i==0 or op=='tied': a,t=1,0
        elif op=='res': a,t=.5*a,1+.5*t
        elif op=='blend': a,t=.25*a,.75+.25*t
        elif op=='norm':
            scale=np.linalg.svd(a[:,:,None]*W,compute_uv=False)[:,0]+EPS
            a=a/scale[:,None]
        z=a*(h@W.T)+t*h+bi
        g=(z>0).astype('f')
        if op=='leak': g=.1+.9*g
        if op=='abs': g=2*g-1
        h=g*z
        a,t=a*g,t*g
    return h@C.T+e

def evalset(p,X,Y,op):
    z=np.concatenate([predict(p,X[i:i+256],op) for i in range(0,len(X),256)])
    assert np.isfinite(z).all()
    np.testing.assert_allclose(z[:16],np.stack([calc(p,x,op) for x in X[:16]]),rtol=.002,atol=.002)
    return float((z.argmax(1)==Y).mean())

def run(seed,k,d,op,train,val,test):
    p=init(seed,k,d)
    clock=0;hits=0;clipped=0;trace=[]
    for i,(x,y) in enumerate(zip(*train),1):
        start=tick()
        z,G,_=calc(p,x,op,y)
        pred=z.argmax()
        sq=sum(float(g.ravel()@g.ravel()) for g in G)
        if not np.isfinite(sq): raise ArithmeticError((seed,k,op,i))
        rate=.015*min(1.,5/(sq**.5+1e-12))
        for w,g in zip(p,G): w-=rate*g
        clock+=tick()-start
        clipped+=rate<.015
        hits+=pred==y
        if i in (1,64,256,1024,N):
            layers=np.mean([calc(p,xx,op,yy,True)[2] for xx,yy in zip(val[0][:48],val[1][:48])],axis=0)
            trace.append(dict(n=i,hits=int(hits),sec=clock,profile=layers.tolist()))
    valacc=evalset(p,*val,op)
    acc=evalset(p,*test,op)
    times=[]
    for _ in range(5):
        start=tick()
        for xx in test[0][:256]: calc(p,xx,op).argmax()
        times.append((tick()-start)*1e6/256)
    size=sum(w.nbytes for w in p)
    folder=ROOT/'chain_models';folder.mkdir(exist_ok=True)
    path=folder/f'{seed}_{op}_{k}_{d}.npz'
    np.savez(path,*p)
    print(seed,op,k,d,round(clock,2),round(hits/N,4),valacc,acc,round(statistics.median(times),1),clipped,flush=True)
    return dict(seed=seed,k=k,d=d,op=op,sec=clock,online=hits/N,val=valacc,test=acc,times=times,
        weights=size,file=path.stat().st_size,clip=int(clipped),trace=trace)

def sets():
    X,Y=data('train')
    return (X[:54000],Y[:54000]),(X[54000:56000],Y[54000:56000]),data('t10k')

def stream(pool,seed):
    ids=np.random.default_rng(700+seed).permutation(len(pool[1]))[:N]
    return pool[0][ids],pool[1][ids]

def experiment(cases,filename):
    pool,val,test=sets()
    dest=ROOT/filename
    rows=json.loads(dest.read_text()) if dest.exists() else []
    for seed in (17,31,47):
        train=stream(pool,seed)
        for op,k,d in random.Random(seed).sample(cases,len(cases)):
            if any((r['seed'],r['op'],r['k'],r['d'])==(seed,op,k,d) for r in rows): continue
            rows.append(run(seed,k,d,op,train,val,test))
            dest.write_text(json.dumps(rows,indent=1))
if __name__=='__main__':
    check()
    cases=[('pure',k,128//k) for k in (1,2,4,8,16)]
    cases+=[(o,k,128//k) for o in ('res','norm','tied','leak','blend') for k in (4,8)]
    cases+=[('pure',k,32) for k in (1,2,8)]
    experiment(cases,'chain.json')


