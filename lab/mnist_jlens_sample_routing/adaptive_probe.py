from adaptive import *
from statistics import median,mean

def reference(p,x,y,cfg):
    k,d,mode,leak,tol=cfg
    P,b,W,B,C,e=p
    h=np.maximum(x@P+b,0)
    A=W;I=np.eye(d,dtype=W.dtype)
    cum=I
    rec=[];tape=[]
    for i in range(k):
        z=A@h+B[i]
        g=np.where(z>0,1,.75 if mode==7 and i else leak).astype(W.dtype)
        nxt=z*g
        frac=(z>0).mean()
        q=0 if frac<.5 else (1 if frac<.75 else 2)
        alpha=[1,.25,(.125,.25,.375)[q],.5,0,.125,(.0625,.09375,.125)[q],(.0625,.09375,.125)[q]][mode]
        J=g[:,None]*A
        cum=J@cum
        sig=np.linalg.svd(cum,compute_uv=False)
        gain=np.linalg.norm(nxt)
        delta=np.linalg.norm(nxt-h)/np.sqrt(h@h+1e-8)
        rec.append([float(gain),float(delta),float((sig**2).sum()/(sig[0]**2)) if sig[0]>0 else 0,
                    float(sig[0]),float(np.mean(np.any(J!=0,axis=1))),alpha,0])
        tape.append((h,g,A,alpha))
        h=nxt
        if i and tol and delta<=tol:break
        A=alpha*J+(1 if mode==3 else 1-alpha)*I
    logits=C@h+e
    r=np.exp(logits-logits.max());r/=r.sum();r[y]-=1
    dh=C.T@r
    db=np.zeros_like(B);M=0
    for i in reversed(range(len(tape))):
        old,g,A,alpha=tape[i]
        db[i]=dh*g
        rec[i][-1]=float(np.linalg.norm(db[i]))
        T=np.outer(db[i],old)+g[:,None]*M
        if i:M=tape[i-1][3]*T
        dh=A.T@db[i]
    du=dh*(tape[0][0]>0)
    G=[np.outer(x,du),du,T,db,np.outer(r,h),r]
    return logits,G,rec

def verify(cfg,train):
    p=state(13,cfg)
    rng=np.random.default_rng(131)
    p[3][:]=rng.normal(0,.025,p[3].shape)
    x=train[0][0];y=train[1][0]
    z,G,rec=reference(p,x,y,cfg)
    single=tuple(v[:1] for v in train)
    pred,depth=execute(p,single,cfg,False)
    assert pred[0]==z.argmax() and depth[0]==len(rec)
    rate=.015*min(1.,5/np.sqrt(sum(np.sum(a*a) for a in G)+1e-20))
    expected=[w-rate*a for w,a in zip(p,G)]
    execute(p,single,cfg,True)
    for u,v in zip(expected,p): np.testing.assert_allclose(u,v,atol=2e-6,rtol=2e-5)
    q=[a.astype('d') for a in p]
    x=x.astype('d')
    z,G,_=reference(q,x,y,cfg)
    def loss(q):
        v=reference(q,x,y,cfg)[0]
        return np.logaddexp.reduce(v)-v[y]
    for j,w in enumerate(q):
        v=rng.normal(size=w.shape);v/=np.linalg.norm(v)
        low=q.copy();hi=q.copy()
        low[j]=w-1e-6*v;hi[j]=w+1e-6*v
        np.testing.assert_allclose((loss(hi)-loss(low))/2e-6,(G[j]*v).sum(),atol=2e-6)

def load_model(r):
    with np.load(ROOT/'adaptive_weights'/f"{r['seed']}_{r['name']}.npz") as f:
        return tuple(f[a] for a in f.files)

def records():
    return [json.loads((ROOT/name).read_text()) for name in ('adaptive.json','adaptive_extra.json')]

if __name__=='__main__':
    pool,val,test=sets()
    out=[]
    allrows=sum(records(),[])
    cfgs=set(tuple(r['cfg']) for r in allrows)
    for cfg in cfgs: verify(cfg,stream(pool,97))
    print(len(cfgs)*6,'directional checks passed')
    for r in allrows:
        seed=r['seed'];cfg=r['cfg'];name=r['name']
        p=load_model(r)
        pred,depth=execute(p,test,cfg,False)
        assert outcome((pred,depth),test[1],cfg[0])==[r['test'],r['testCounts']]
        if name not in ('pure','blend','adapt','stop','leak','fixedStop','gentle','gentleFull','soft','low','carry','gentle2'):continue
        train=stream(pool,seed)
        q=state(seed,cfg)
        prof={};start=0
        for end in (1,256,4096):
            execute(q,tuple(v[start:end] for v in train),cfg,True);start=end
            probe=tuple(v[:96] for v in val)
            preds,depths=execute(q,probe,cfg,False)
            layers=[[] for _ in range(cfg[0])]
            for j,(x,y) in enumerate(zip(*probe)):
                z,_,vec=reference(q,x,y,cfg)
                assert len(vec)==depths[j] and z.argmax()==preds[j],(seed,name,end,j)
                for i,v in enumerate(vec):layers[i].append(v)
            prof[end]=[[len(l),*np.mean(l,axis=0).tolist()] if l else [0] for l in layers]
        assert all(np.array_equal(a,b) for a,b in zip(q,p))
        cross={}
        if name in ('stop','gentle','soft','gentleFull','leak'):
            for label,mode,tol in [('full',cfg[2],0),('early',cfg[2],.045),('noJ',4,0),('fixed',1,0)]:
                if name=='soft' and mode!=7: continue
                new=(*cfg[:2],mode,cfg[3],tol)
                a,b=execute(p,test,new,False)
                cross[label]=[float(np.mean(a==test[1])),float(np.mean(b)),int(((a==test[1])&(pred!=test[1])).sum()),int(((a!=test[1])&(pred==test[1])).sum())]
        out.append(dict(seed=seed,name=name,prof=prof,cross=cross))
    (ROOT/'adaptive_probe.json').write_text(json.dumps(out,indent=1))
    print('verified',len(allrows),'profiled',len(out))

