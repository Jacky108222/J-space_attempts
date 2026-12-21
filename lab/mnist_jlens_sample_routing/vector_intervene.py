"""Inference interventions. Preserve h up to the cut, remove one coefficient thereafter."""
from vector_workflow import *
def replay(p,X,cfg,cut,which):
    P,b,W,B,C,e=p
    k,d,mode,leak,tol=cfg
    assert not tol and mode in (1,6)
    h=np.maximum(X@P+b,0)
    u=np.ones_like(h);v=np.zeros_like(h)
    for i in range(k):
        if i+1>=cut:
            if which=='u': u.fill(0)
            else: v.fill(0)
        z=B[i]+v*h
        if not (i+1>=cut and which=='u'): z+=u*(h@W.T)
        g=np.where(z>0,F(1),F(leak))
        h=g*z
        frac=np.mean(z>0,axis=1,keepdims=True)
        a=F(.25) if mode==1 else np.where(frac<.5,.0625,np.where(frac<.75,.09375,.125)).astype('f')
        u,v=a*g*u,(1-a)+a*g*v
    return h@C.T+e

def main():
    X,Y=sets()[-1]
    out=[]
    for name in ['blend16v','full16v','blend32v','blend64v']:
        eng,cfg=CASES[name]
        for seed in SEEDS:
            p=stored(seed,name)
            z=replay(p,X,cfg,9,'u');pred=z.argmax(1)
            ref=call(p,(X,Y),cfg,False,eng)[0]
            for w in ['u','v']:
                for k in range(2,9):
                    alt=replay(p,X,cfg,k,w)
                    yhat=alt.argmax(1)
                    out.append(dict(seed=seed,name=name,remove=w,cut=k,original=float(np.mean(pred==Y)),intervention=float(np.mean(yhat==Y)),
                        baseline_mismatch=int((ref!=pred).sum()),flips=int((yhat!=pred).sum()),fixes=int(((pred!=Y)&(yhat==Y)).sum()),
                        harms=int(((pred==Y)&(yhat!=Y)).sum()),maxchange=float(np.abs(alt-z).max())))
        save('intervention',out)
        print(name,'replay vs compiled disagreement',sum(r['baseline_mismatch'] for r in out if r['name']==name and r['remove']=='u' and r['cut']==2))
        for w in ['u','v']:
            print(w,[(k,sum(r['flips'] for r in out if r['name']==name and r['remove']==w and r['cut']==k)) for k in range(2,9)])
if __name__=='__main__':main()
