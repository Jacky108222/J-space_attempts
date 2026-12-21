"""Optional diagonal W ablation. Same projection, same data and SGD as vector_j."""
from vector_workflow import *
from vector_j import F,njit
@njit(cache=True)
def diagonal(p,X,Y,train,tol):
    P,b,w,B,C,e=p
    k,d=B.shape
    count=len(X)
    ids=np.empty(784,np.int32);pix=np.empty(784,np.float32)
    h=np.empty((k+1,d),np.float32)
    jac=np.empty((k,d),np.float32)
    du=np.empty((k,d),np.float32)
    db=np.empty((k,d),np.float32)
    delta=np.empty(d,np.float32)
    dw=np.empty(d,np.float32)
    yhat=np.empty(count,np.int32);depths=np.empty(count,np.int32)
    z=np.empty(10,np.float32)
    for t in range(count):
        nn=0;xx=F(0)
        for j in range(784):
            val=X[t,j]
            if val!=0:
                ids[nn]=j;pix[nn]=val
                nn+=1;xx+=val*val
        for j in range(d):h[0,j]=b[j]
        for i in range(nn):
            idx=ids[i]
            for j in range(d):h[0,j]+=pix[i]*P[idx,j]
        for j in range(d):h[0,j]=max(F(0),h[0,j])
        dep=0;al=F(0)
        for i in range(k):
            live=0;diff=F(0);norm=F(0)
            for j in range(d):
                a=w[j] if i==0 else F(1)-al+al*jac[i-1,j]
                val=h[i,j]*a+B[i,j]
                slope=F(1) if val>0 else F(.25)
                if val>0:live+=1
                jac[i,j]=slope*a
                du[i,j]=slope if i==0 else slope*al*du[i-1,j]
                db[i,j]=slope
                h[i+1,j]=val*slope
                if tol>0 and i:
                    v=h[i+1,j]-h[i,j];diff+=v*v;norm+=h[i,j]*h[i,j]
            dep=i+1
            if i and tol>0 and diff<=tol*tol*(norm+F(1e-8)):break
            al=F(.0625 if live*2<d else (.09375 if live*4<3*d else .125))
        depths[t]=dep
        best=0
        for j in range(10):
            a=e[j]
            for m in range(d):a+=C[j,m]*h[dep,m]
            z[j]=a
            if a>z[best]:best=j
        yhat[t]=best
        if not train:continue
        high=z[best];total=F(0)
        for j in range(10):
            z[j]=np.exp(z[j]-high)
            total+=z[j]
        sq=F(0)
        for j in range(10):
            z[j]=z[j]/total-F(j==Y[t]);sq+=z[j]*z[j]
        last=F(1)
        for m in range(d):
            delta[m]=F(0)
            last+=h[dep,m]*h[dep,m]
            for j in range(10):delta[m]+=C[j,m]*z[j]
        sq*=last
        for j in range(d):
            v=delta[j];dw[j]=F(0)
            for i in range(dep-1,-1,-1):
                db[i,j]*=v
                sq+=db[i,j]*db[i,j]
                dw[j]+=du[i,j]*v*h[i,j]
                v*=jac[i,j]
            delta[j]=v if h[0,j]>0 else F(0)
            sq+=dw[j]*dw[j]+(F(1)+xx)*delta[j]*delta[j]
        rate=F(.015)*min(F(1),F(5)/np.sqrt(sq+F(1e-20)))
        for j in range(d):
            b[j]-=rate*delta[j]
            if dep:w[j]-=rate*dw[j]
            for i in range(dep):B[i,j]-=rate*db[i,j]
        for j in range(10):
            e[j]-=rate*z[j]
            for m in range(d):C[j,m]-=rate*z[j]*h[dep,m]
        for i in range(nn):
            idx=ids[i]
            for m in range(d):P[idx,m]-=rate*pix[i]*delta[m]
    return yhat,depths

def ds(seed,d,k):
    p=list(state(seed,(k,d,6,.25,.045)))
    p[2]=np.ones(d if k else 0,np.float32)
    return tuple(p)
def diagcheck():
    rng=np.random.default_rng(267)
    for k in (1,3,8):
        p=ds(91,32,k)
        p[2][:]=rng.uniform(.5,1.5,32);p[3][:]=rng.normal(0,.2,p[3].shape)
        x=rng.normal(size=(1,784)).astype('f');y=np.array([2],np.uint8)
        q=[a.astype('d') for a in p]
        q[2]=np.diag(q[2])
        l,G,_,hd,_=fact(q,x[0].astype('d'),y[0],(k,32,6,.25,.045))
        G[2]=np.diag(G[2]);rate=.015*min(1,5/np.sqrt(sum((g*g).sum() for g in G)))
        expect=[a-rate*g for a,g in zip(p,G)]
        pred,dep=diagonal(p,x,y,True,F(.045))
        assert pred[0]==l.argmax() and dep[0]==len(hd)
        for a,b in zip(expect,p):np.testing.assert_allclose(a,b,atol=1e-6,rtol=1e-5)

def run_diag():
    diagcheck()
    pool,val,test=sets()
    for seed in LONG:
        name='diag'+str(seed)
        if (OUT/(name+'.json')).exists():continue
        rng=random.Random(seed)
        train=stream2(pool,seed,16384)
        pairs=[tuple(v[j:j+1] for v in test) for j in range(384)]
        rows={}
        for d in (32,64):
            models={}; tags=['direct','diag1','diag3','diag8','base','gentle']
            for tag in tags:
                k=dict(direct=0,diag1=1,diag3=3,diag8=8,base=1,gentle=8)[tag]
                dense=tag in ('base','gentle')
                cfg=(k,d,6,.25 if k>1 else 0,.045 if k==8 else 0.)
                p=state(seed,cfg) if dense else ds(seed,d,k)
                models[tag]=(p,cfg,dense)
                rows[tag+str(d)]=dict(train=[],test_us=[],calls=[],bytes=sum(w.nbytes for w in p))
            def launch(p,tag,data,flag):
                cfg,dense=models[tag][1:]
                return call(p,data,cfg,flag) if dense else diagonal(p,*data,flag,F(cfg[4]))
            ready=tuple(a[:12] for a in train)
            for tag in tags:
                p=tuple(a.copy() for a in models[tag][0])
                launch(p,tag,ready,True);launch(p,tag,ready,False)
            fitted={}
            for rep in range(3):
                for tag in rng.sample(tags,len(tags)):
                    r=rows[tag+str(d)]
                    p=tuple(a.copy() for a in models[tag][0])
                    t=tick();pred,dep=launch(p,tag,train,True);r['train'].append(tick()-t)
                    if not rep:
                        fitted[tag]=p
                        r['online']=float(np.mean(pred==train[1]))
                        r['val']=float(np.mean(launch(p,tag,val,False)[0]==val[1]))
                        a,b=launch(p,tag,test,False)
                        r['test']=float(np.mean(a==test[1]));r['depth']=float(b.mean())
                        if not models[tag][2]:np.savez(OUT/f'diag{seed}-{tag}{d}.npz',*p)
                    else:assert all(np.array_equal(w,q) for w,q in zip(p,fitted[tag]))
            for rep in range(5):
                for tag in rng.sample(tags,len(tags)):
                    r=rows[tag+str(d)];p=fitted[tag]
                    block=tuple(q[:2048] for q in test)
                    t=tick();launch(p,tag,block,False);r['test_us'].append((tick()-t)*1e6/2048)
                    t=tick()
                    for pair in pairs:launch(p,tag,pair,False)
                    r['calls'].append((tick()-t)*1e6/len(pairs))
            print('diagonal',seed,d,[(tag,rows[tag+str(d)]['test']) for tag in tags],flush=True)
        save(name,dict(seed=seed,rows=rows))
if __name__=='__main__':run_diag()
