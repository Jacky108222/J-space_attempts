"""Compiled per-arrival SGD. Inputs always 784 dense pixels, no label in routing."""
from chain import np,ROOT,init,sets,stream,N,random,json,tick
from numba import njit
F=np.float32
# 0 baseline/pure, 1 blend, 2 adaptive, 3 residual, 4 identity carry, 5 fixed low
# (K,width,mode,negative slope,tolerance)
CASES={'base128':(1,128,0,0,0),'base32':(1,32,0,0,0),'base16':(1,16,0,0,0),
 'pure':(8,16,0,0,0),'blend':(8,16,1,0,0),'res32':(4,32,3,0,0),
 'adapt':(8,16,2,0,0),'leak':(8,16,2,.25,0),'fixedLeak':(8,16,1,.25,0),
 'stop':(8,16,2,.25,.045),'stopRelu':(8,16,2,0,.045),'stop32':(4,32,2,.25,.045),
 'fixedStop':(8,16,1,.25,.045),'carry':(8,16,4,.25,.045),'two':(2,16,2,.25,0),
 'low':(8,16,5,.25,.045)}
@njit(cache=True)
def kernel(p,X,Y,mode,leak,tol,train):
    P,b,W,B,C,e=p
    k,d=B.shape
    n=len(X)
    active=np.empty(784,np.int32)
    acts=np.empty((k+1,d),np.float32)
    gates=np.empty((k,d),np.float32)
    A=np.empty((k if train else 1,d,d),np.float32)
    alfa=np.empty(k,np.float32)
    grad=np.empty(d,np.float32); prev=np.empty(d,np.float32)
    M=np.empty((d,d),np.float32)
    db=np.empty((k,d),np.float32)
    z=np.empty(10,np.float32)
    pred=np.empty(n,np.int32); depths=np.empty(n,np.int32)
    for a in range(n):
        cnt=0; xs=F(0)
        for j in range(784):
            if X[a,j]!=0:
                active[cnt]=j
                cnt+=1
                xs+=X[a,j]*X[a,j]
        for j in range(d): acts[0,j]=b[j]
        for t in range(cnt):
            j=active[t]
            for m in range(d): acts[0,m]+=X[a,j]*P[j,m]
        for j in range(d): acts[0,j]=max(F(0),acts[0,j])
        for i in range(k):
            live=0; step=F(0); norm=F(0)
            buf=i if train else 0
            for j in range(d):
                v=B[i,j]
                for m in range(d):
                    if i==0: w=W[j,m]
                    else:
                        w=alfa[i-1]*gates[i-1,j]*A[buf-1 if train else 0,j,m]
                        if j==m and mode!=0: w+=F(1) if mode==3 else F(1)-alfa[i-1]
                    if train or i+1<k: A[buf,j,m]=w
                    v+=w*acts[i,m]
                if v>0: live+=1
                gates[i,j]=F(1) if v>0 else (F(.75) if i>0 and mode==7 else leak)
                new=v*gates[i,j]
                acts[i+1,j]=new
                diff=new-acts[i,j]
                step+=diff*diff
                norm+=acts[i,j]*acts[i,j]
            alpha=F(1)
            if mode==1: alpha=F(.25)
            if mode==2: alpha=F(.125 if live*2<d else (.25 if live*4<3*d else .375))
            if mode==3: alpha=F(.5)
            if mode==4: alpha=F(0)
            if mode==5: alpha=F(.125)
            if mode==6 or mode==7: alpha=F(.0625 if live*2<d else (.09375 if live*4<3*d else .125))
            alfa[i]=alpha
            depth=i+1
            if tol>0 and depth>=2 and step<=tol*tol*(norm+F(1e-8)): break
        depths[a]=depth
        best=0
        for j in range(10):
            v=e[j]
            for m in range(d): v+=C[j,m]*acts[depth,m]
            z[j]=v
            if v>z[best]: best=j
        pred[a]=best
        if not train: continue
        high=z[best]; den=F(0)
        for j in range(10):
            z[j]=np.exp(z[j]-high)
            den+=z[j]
        sq=F(0)
        for j in range(10):
            z[j]=z[j]/den-F(j==Y[a])
            sq+=z[j]*z[j]
        last=F(1)
        for m in range(d):
            last+=acts[depth,m]*acts[depth,m]
            grad[m]=F(0)
            for j in range(10):grad[m]+=C[j,m]*z[j]
        sq*=last
        for i in range(depth-1,-1,-1):
            for m in range(d): prev[m]=F(0)
            for j in range(d):
                dz=grad[j]*gates[i,j]
                db[i,j]=dz
                sq+=dz*dz
                for m in range(d):
                    T=dz*acts[i,m]
                    if i<depth-1: T+=gates[i,j]*M[j,m]
                    prev[m]+=A[i,j,m]*dz
                    M[j,m]=alfa[i-1]*T if i else T
                    if i==0: sq+=T*T
            for m in range(d): grad[m]=prev[m]
        for j in range(d):
            if acts[0,j]<=0: grad[j]=F(0)
            sq+=grad[j]*grad[j]*(xs+F(1))
        rate=F(.015)*min(F(1),F(5)/np.sqrt(sq+F(1e-20)))
        for j in range(d):
            b[j]-=rate*grad[j]
            for m in range(d):W[j,m]-=rate*M[j,m]
            for i in range(depth):B[i,j]-=rate*db[i,j]
        for j in range(10):
            e[j]-=rate*z[j]
            for m in range(d): C[j,m]-=rate*z[j]*acts[depth,m]
        for t in range(cnt):
            j=active[t]
            for m in range(d): P[j,m]-=rate*X[a,j]*grad[m]
    return pred,depths

def state(seed,cfg):
    p=init(seed,*cfg[:2]);p[0]=p[0].T.copy()
    return tuple(p)
def execute(p,data,cfg,train):
    return kernel(p,*data,cfg[2],F(cfg[3]),F(cfg[4]),train)
def outcome(res,y,k):
    pred,steps=res
    return [float(np.mean(pred==y)),np.bincount(steps,minlength=k+1)[1:].tolist()]
def main(second=False):
    pool,val,test=sets()
    folder=ROOT/'adaptive_weights'
    folder.mkdir(exist_ok=True)
    out=[]
    for seed in ((137,149,163) if second else (97,109,127)):
        train=stream(pool,seed)
        rng=random.Random(seed)
        results={}; models={}
        for name,cfg in CASES.items():
            p=state(seed,cfg)
            mini=tuple(a[:32] for a in train)
            execute(p,mini,cfg,True);execute(p,mini,cfg,False)
            results[name]=dict(seed=seed,name=name,cfg=cfg,train=[],infer=[],weights=sum(v.nbytes for v in p))
        for rep in range(3):
            for name in rng.sample(list(CASES),len(CASES)):
                cfg=CASES[name];r=results[name]
                p=state(seed,cfg)
                start=tick()
                res=execute(p,train,cfg,True)
                r['train'].append(tick()-start)
                if not rep:
                    r['online'],r['trainCounts']=outcome(res,train[1],cfg[0])
                    r['early']=[int((res[0][:i]==train[1][:i]).sum()) for i in [64,256,1024,N]]
                    assert all(np.isfinite(w).all() for w in p)
                    models[name]=p
                    np.savez(folder/f'{seed}_{name}.npz',*p)
                else:
                    assert all(np.array_equal(a,b) for a,b in zip(p,models[name]))
        for rep in range(7):
            for name in rng.sample(list(CASES),len(CASES)):
                cfg=CASES[name];p=models[name];r=results[name]
                start=tick()
                res=execute(p,test,cfg,False)
                r['infer'].append((tick()-start)*1e6/len(test[1]))
                if not rep:
                    r['test'],r['testCounts']=outcome(res,test[1],cfg[0])
                    r['val']=outcome(execute(p,val,cfg,False),val[1],cfg[0])[0]
                    assert np.array_equal(res[0],execute(p,(test[0],np.zeros_like(test[1])),cfg,False)[0])
        for r in results.values():
            print(seed,r['name'],round(r['online'],4),r['test'],round(np.median(r['train']),4),round(np.median(r['infer']),2),r['testCounts'],flush=True)
            out.append(r)
        (ROOT/('adaptive_extra.json' if second else 'adaptive.json')).write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()

