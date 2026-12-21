"""Memory and layer profiles. All diagnostic work is outside timed runs."""
from vector_workflow import *
import tracemalloc

def prep(X,engine):
    if engine!='pool':return X
    a=X.reshape(-1,14,2,14,2)
    return ((a[:,:,0,:,0]+a[:,:,0,:,1]+a[:,:,1,:,0]+a[:,:,1,:,1])*F(.5)).reshape(len(X),196)

def trace(p,x,y,cfg):
    # Use double precision to separate representation error from long-trajectory error.
    k,d,mode,leak,tol=cfg
    P,b,W,B,C,e=p
    h=np.maximum(x@P+b,0);I=np.eye(d);cum=I
    u=np.ones(d);v=np.zeros(d)
    A=W;tape=[];metrics=[]
    for i in range(k):
        a=u[:,None]*W+np.diag(v)
        z=u*(W@h)+v*h+B[i]
        od=A@h+B[i]
        phi=np.where(z>0,1.,.75 if i and mode==7 else leak)
        hnew=z*phi
        cum=(phi[:,None]*a)@cum
        sv=np.linalg.svd(cum,compute_uv=False)
        q=0 if (z>0).mean()<.5 else (1 if (z>0).mean()<.75 else 2)
        alpha=[1,.25,(.125,.25,.375)[q],.5,0,.125,(.0625,.09375,.125)[q],(.0625,.09375,.125)[q]][mode]
        frac=np.linalg.norm(hnew-h)/np.sqrt(h@h+1e-8)
        metrics.append([np.mean(np.abs(u)),np.mean(np.abs(v)),np.linalg.norm(hnew),0.,
                        np.sum(sv**2)/sv[0]**2 if sv[0] else 0.,frac,
                        np.max(np.abs(a-A)),np.max(np.abs(z-od)),float(np.mean(u==0))])
        tape.append((u,v,phi,A))
        h=hnew
        if i and tol and frac<=tol:break
        offset=1 if mode==3 else 1-alpha
        A=alpha*phi[:,None]*A+offset*I
        u,v=alpha*phi*u,offset+alpha*phi*v
    l=C@h+e;err=np.exp(l-l.max());err/=err.sum();err[y]-=1
    dh=C.T@err
    for i in reversed(range(len(tape))):
        u,v,phi,A=tape[i]
        dz=phi*dh
        metrics[i][3]=np.linalg.norm(dz)
        dh=W.T@(u*dz)+v*dz
    return l.argmax(),metrics

def memory(p,cfg,eng,test):
    # Warm all allocator/compiler paths before starting tracing.
    out=[]
    for tr in [True,False]:
        peaks=[]
        for rep in range(4):
            q=tuple(v.copy() for v in p)
            if rep:tracemalloc.start()
            r=call(q,test,cfg,tr,eng)
            if rep:
                peaks.append(tracemalloc.get_traced_memory()[1]);tracemalloc.stop()
        out.append(int(median(peaks)))
    return out

def audit():
    pool,val,test=sets()
    warm(stream(pool,193))
    mini=tuple(x[:1] for x in test)
    mem={}
    for n,(eng,cfg) in CASES.items():
        p=stored(SEEDS[0],n)
        k,d=cfg[:2]
        train,infer=memory(p,cfg,eng,mini)
        mem[n]=dict(peak=[train,infer],weight=sum(v.nbytes for v in p),
           operator=[4*k*d*d,4*d*d] if eng=='m' else [8*k*d,8*d])
    print('peak',mem['blend64m'],mem['blend64v'],flush=True)
    save('memory',mem)
    names=['pure16v','blend16v','full16v','soft16v','gentle16v','wideStep16v','three16v','gentle32v','gentle64v','blend64v']
    prof=[]
    for seed in SEEDS:
        train=stream(pool,seed)
        for n in names:
            eng,cfg=CASES[n];k,d=cfg[:2]
            q=start(seed,cfg,eng);idx=0
            for end in [1,256,4096]:
                call(q,tuple(a[idx:end] for a in train),cfg,True,eng);idx=end
                sample=tuple(a[:48] for a in val)
                preds,depths=call(q,sample,cfg,False,eng)
                hist=[[] for i in range(k)]
                mismatch=0
                weights=[w.astype('d') for w in q]
                for j,(x,y) in enumerate(zip(*sample)):
                    label,metrics=trace(weights,x.astype('d'),y,cfg)
                    mismatch+=int(label!=preds[j] or len(metrics)!=depths[j])
                    for i,arr in enumerate(metrics):
                        assert max(arr[6:8])<1e-10
                        hist[i].append(arr)
                prof.append(dict(seed=seed,name=n,seen=end,mismatch=mismatch,
                    layers=[[len(h),*np.mean(h,axis=0).tolist()] if h else [0] for h in hist]))
            assert all(np.array_equal(a,b) for a,b in zip(q,stored(seed,n)))
        save('layers',prof)
        print('profiled',seed,'mismatch',sum(r['mismatch'] for r in prof),flush=True)
if __name__=='__main__':audit()
