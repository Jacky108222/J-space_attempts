"""J operator factored into u,v. No per-layer dense operators in production."""
from adaptive import np,ROOT,F,njit,state,execute,sets,stream,tick,random,N,json
from adaptive_probe import reference
from pathlib import Path
OUT=ROOT/'vector_runs'
OUT.mkdir(exist_ok=True)
@njit(cache=True)
def vec(p,X,Y,mode,leak,tol,train,pool=False):
    P,b,W,B,C,e=p
    k,d=B.shape
    n=len(X)
    active=np.empty(784,np.int32)
    pixels=np.empty(784,np.float32)
    # Two state slots suffice for inference.
    size=k if train else 1
    h=np.empty((k+1 if train else 2,d),np.float32)
    g=np.empty((size,d),np.float32)
    u=np.empty((size,d),np.float32);v=np.empty((size,d),np.float32)
    dw=np.empty((d if train else 0,d),np.float32)
    db=np.empty((k if train else 0,d),np.float32)
    grad=np.empty(d,np.float32);prev=np.empty(d,np.float32)
    z=np.empty(10,np.float32)
    pred=np.empty(n,np.int32); depths=np.empty(n,np.int32)
    for a in range(n):
        cnt=0;xs=F(0)
        for j in range(196 if pool else 784):
            if pool:
                ix=(j//14)*56+(j%14)*2
                pix=(X[a,ix]+X[a,ix+1]+X[a,ix+28]+X[a,ix+29])*F(.5)
            else: pix=X[a,j]
            if pix!=0:
                active[cnt]=j;pixels[cnt]=pix
                cnt+=1;xs+=pix*pix
        for j in range(d):
            h[0,j]=b[j]
            u[0,j]=F(1);v[0,j]=F(0)
        for t in range(cnt):
            j=active[t]
            for m in range(d):h[0,m]+=pixels[t]*P[j,m]
        for j in range(d):h[0,j]=max(F(0),h[0,j])
        for i in range(k):
            src=i if train else i%2
            dst=i+1 if train else 1-src
            slot=i if train else 0
            live=0;step=F(0);norm=F(0)
            for j in range(d):
                if not i:
                    val=B[i,j]
                    for m in range(d):val+=W[j,m]*h[src,m]
                else:
                    val=B[i,j]+v[slot,j]*h[src,j]
                    if u[slot,j]!=0:
                        dot=F(0)
                        for m in range(d):dot+=W[j,m]*h[src,m]
                        val+=u[slot,j]*dot
                if val>0:live+=1
                q=F(1) if val>0 else (F(.75) if i and mode==7 else leak)
                g[slot,j]=q
                new=val*q;h[dst,j]=new
                if tol>0 and i:
                    diff=new-h[src,j];step+=diff*diff;norm+=h[src,j]*h[src,j]
            depth=i+1
            if depth==k or (tol>0 and i and step<=tol*tol*(norm+F(1e-8))): break
            alpha=F(1)
            if mode==1:alpha=F(.25)
            if mode==2:alpha=F(.125 if live*2<d else (.25 if live*4<3*d else .375))
            if mode==3:alpha=F(.5)
            if mode==4:alpha=F(0)
            if mode==5:alpha=F(.125)
            if mode==6 or mode==7:alpha=F(.0625 if live*2<d else (.09375 if live*4<3*d else .125))
            offset=F(1) if mode==3 else F(1)-alpha
            ns=slot+1 if train else 0
            for j in range(d):
                r=alpha*g[slot,j]
                u[ns,j]=r*u[slot,j]
                v[ns,j]=offset+r*v[slot,j]
        depths[a]=depth;best=0
        for j in range(10):
            val=e[j]
            for m in range(d):val+=C[j,m]*h[dst,m]
            z[j]=val
            if val>z[best]:best=j
        pred[a]=best
        if not train:continue
        high=z[best];den=F(0)
        for j in range(10):
            z[j]=np.exp(z[j]-high);den+=z[j]
        sq=F(0)
        for j in range(10):
            z[j]=z[j]/den-F(j==Y[a]);sq+=z[j]*z[j]
        last=F(1)
        for m in range(d):
            last+=h[depth,m]*h[depth,m];grad[m]=F(0)
            for j in range(10):grad[m]+=C[j,m]*z[j]
        sq*=last
        for i in range(depth-1,-1,-1):
            for m in range(d):prev[m]=F(0)
            for j in range(d):
                dz=grad[j]*g[i,j];db[i,j]=dz;sq+=dz*dz
                t=dz*u[i,j]
                prev[j]+=v[i,j]*dz
                for m in range(d):
                    prev[m]+=W[j,m]*t
                    dw[j,m]=(F(0) if i==depth-1 else dw[j,m])+t*h[i,m]
                    if not i:sq+=dw[j,m]*dw[j,m]
            for m in range(d):grad[m]=prev[m]
        for j in range(d):
            if h[0,j]<=0:grad[j]=F(0)
            sq+=grad[j]*grad[j]*(xs+F(1))
        rate=F(.015)*min(F(1),F(5)/np.sqrt(sq+F(1e-20)))
        for j in range(d):
            b[j]-=rate*grad[j]
            for m in range(d): W[j,m]-=rate*dw[j,m]
            for i in range(depth): B[i,j]-=rate*db[i,j]
        for j in range(10):
            e[j]-=rate*z[j]
            for m in range(d): C[j,m]-=rate*z[j]*h[depth,m]
        for t in range(cnt):
            j=active[t]
            for m in range(d):P[j,m]-=rate*pixels[t]*grad[m]
    return pred,depths

def call(p,data,cfg,train,engine='v'):
    if engine=='m': return execute(p,data,cfg,train)
    return vec(p,*data,cfg[2],F(cfg[3]),F(cfg[4]),train,engine=='pool')

def start(seed,cfg,engine):
    p=state(seed,cfg)
    if engine=='pool':
        p=(p[0][:196].copy()*F(2),*p[1:])
    return p

def fact(p,x,y,cfg):
    k,d,mode,leak,tol=cfg
    P,b,W,B,C,e=p
    h=np.maximum(x@P+b,0)
    u=np.ones(d);v=np.zeros(d)
    tape=[];mats=[];hd=[];changes=[]
    for i in range(k):
        z=u*(W@h)+v*h+B[i]
        phi=np.where(z>0,1.,.75 if i and mode==7 else leak)
        new=z*phi
        tape.append((h,u,v,phi));hd.append(new)
        A=u[:,None]*W+np.diag(v);mats.append(A)
        delta=np.linalg.norm(new-h)/np.sqrt(h@h+1e-8)
        changes.append(delta)
        h=new
        if i and tol and delta<=tol: break
        r=(z>0).mean()
        level=0 if r<.5 else (1 if r<.75 else 2)
        alpha=[1,.25,(.125,.25,.375)[level],.5,0,.125,(.0625,.09375,.125)[level],(.0625,.09375,.125)[level]][mode]
        u,v=alpha*phi*u,(1 if mode==3 else 1-alpha)+alpha*phi*v
    logits=C@h+e
    err=np.exp(logits-logits.max());err/=err.sum();err[y]-=1
    dh=C.T@err;db=np.zeros_like(B);dw=np.zeros_like(W)
    for i in reversed(range(len(tape))):
        old,u,v,phi=tape[i]
        dz=phi*dh;db[i]=dz
        dw+=np.outer(u*dz,old)
        dh=W.T@(u*dz)+v*dz
    du=dh*(tape[0][0]>0)
    return logits,[np.outer(x,du),du,dw,db,np.outer(err,h),err],mats,hd,changes

def save(name,obj):
    tmp=OUT/(name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False))
    tmp.replace(OUT/(name+'.json'))

def checks():
    from adaptive_probe import reference
    X,Y=stream(sets()[0],193)
    rng=np.random.default_rng(933)
    errs=dict(A=0.,h=0.,logit=0.,gradient=0.,diff=0.,step=0.)
    def compare(key,x,y,atol=1e-9):
        np.testing.assert_allclose(x,y,atol=atol,rtol=1e-9)
        errs[key]=max(errs[key],float(np.max(np.abs(x-y))))
    cfgs=[(8,16,m,0 if m in (0,1,3) else .25,0 if m<4 else .045) for m in range(8)]
    cfgs.extend([(3,32,5,.25,0),(8,64,6,.25,0),(1,16,0,0,0),(4,32,2,0,.045)])
    for cfg in cfgs:
        k,d,mode,leak,tol=cfg
        for t in range(6):
            p=state(193+t,cfg)
            p[3][:]=rng.normal(0,.035,p[3].shape)
            q=[a.astype('d') for a in p];x=X[t].astype('d');y=Y[t]
            logits,G,mats,hd,_=fact(q,x,y,cfg)
            l,g,rec=reference(q,x,y,cfg)
            compare('logit',logits,l)
            assert len(rec)==len(mats)
            A=q[2];h=np.maximum(x@q[0]+q[1],0.)
            for i,record in enumerate(rec):
                compare('A',mats[i],A)
                z=A@h+q[3][i];D=np.where(z>0,1,.75 if i and mode==7 else leak)
                h=z*D;compare('h',hd[i],h)
                A=record[5]*D[:,None]*A+(1 if mode==3 else 1-record[5])*np.eye(d)
            for a,b in zip(G,g):compare('gradient',a,b)
            if t==0:
                def loss(w):
                    a=fact(w,x,y,cfg)[0]
                    return np.logaddexp.reduce(a)-a[y]
                for idx,w in enumerate(q):
                    u=rng.normal(size=w.shape);u/=np.linalg.norm(u)
                    a=q.copy();b=q.copy();a[idx]=w+1e-6*u;b[idx]=w-1e-6*u
                    compare('diff',(loss(a)-loss(b))/2e-6,(G[idx]*u).sum(),3e-6)
            mini=(X[t:t+1],Y[t:t+1])
            pp=tuple(w.copy() for w in p)
            for train in [False,True]:
                a=call(p,mini,cfg,train,'m');b=call(pp,mini,cfg,train)
                assert np.array_equal(a,b) and b[0][0]==logits.argmax() and b[1][0]==len(mats)
            for a,b in zip(p,pp):compare('step',a,b,2e-5)
    print('passed',errs,flush=True)
    save('checks',dict(cases=len(cfgs)*6,directions=len(cfgs)*6,maxabs=errs))
if __name__=='__main__': checks()
