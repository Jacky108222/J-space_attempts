"""Inference-only matched cut intervention with one compiler path for all controls."""
from vector_workflow import *
@njit(cache=True)
def infer(p,X,mode,leak,cut):
    P,b,W,B,C,e=p
    k,d=B.shape
    h=np.empty(d,np.float32);q=np.empty(d,np.float32)
    u=np.empty(d,np.float32);v=np.empty(d,np.float32)
    out=np.empty(len(X),np.int32)
    for t in range(len(X)):
        for j in range(d):
            h[j]=b[j];u[j]=F(1);v[j]=F(0)
        for i in range(784):
            pix=X[t,i]
            if pix!=0:
                for j in range(d): h[j]+=P[i,j]*pix
        for j in range(d):h[j]=max(h[j],F(0))
        for i in range(k):
            live=0
            for j in range(d):
                a=B[i,j]
                if not i:
                    for m in range(d): a+=W[j,m]*h[m]
                else:
                    a+=v[j]*h[j]
                    if i+1<cut and u[j]!=0:
                        dot=F(0)
                        for m in range(d):dot+=W[j,m]*h[m]
                        a+=u[j]*dot
                if a>0:live+=1
                q[j]=a
            al=F(.25) if mode==1 else F(.0625 if live*2<d else (.09375 if live*4<3*d else .125))
            for j in range(d):
                gate=F(1) if q[j]>0 else leak
                h[j]=q[j]*gate
                if i+1<k:
                    v[j]=F(1)-al+al*gate*v[j]
                    if i+2<cut:u[j]=al*gate*u[j]
        best=0;hi=F(-1e30)
        for j in range(10):
            a=e[j]
            for m in range(d):a+=C[j,m]*h[m]
            if a>hi:hi=a;best=j
        out[t]=best
    return out

def run_cut():
    X,Y=sets()[-1];out=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        cases={}
        for name in ['base16v','base32v','base64v','full16v','blend32v','blend64v']:
            p=stored(seed,name)
            eng,cfg=CASES[name]
            full=infer(p,X,cfg[2],F(cfg[3]),9)
            ref=call(p,(X,Y),cfg,False,eng)[0]
            np.testing.assert_array_equal(full,ref)
            for k in ([9] if cfg[0]==1 else [3,4,9]):
                a=infer(p,X,cfg[2],F(cfg[3]),k)
                entry=dict(name=name,seed=seed,cut=k,accuracy=float(np.mean(a==Y)),flips=int((full!=a).sum()),us=[],single=[])
                cases[(name,k)]=(entry,p,cfg[2],F(cfg[3]))
                out.append(entry)
        block=X[:1024];pairs=[X[j:j+1] for j in range(256)]
        for rep in range(5):
            for name,k in rng.sample(list(cases),len(cases)):
                r,p,m,l=cases[(name,k)]
                t=tick();infer(p,block,m,l,k);r['us'].append((tick()-t)*1e6/len(block))
                t=tick()
                for a in pairs:infer(p,a,m,l,k)
                r['single'].append((tick()-t)*1e6/len(pairs))
        save('cut',out)
        print('cut',seed,flush=True)
if __name__=='__main__':run_cut()
