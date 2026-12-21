"""Read, decompose and intervene. Exact k<=2 nonnegative union of cones on 48 atoms.
Only uses the original CPython-character experiment and original held-out slices."""
from tri_train import *
import itertools
def sq(x):return np.sum(x*x,axis=-1)
def sparse(h,L):
 # solve each two-atom normal equation and compete against all rays and the origin
 x=h.astype(float);V=L.T.astype(float);G=V@V.T;z=x@V.T
 ii,jj=np.triu_indices(C,1);a=G[ii,ii];b=G[ii,jj];d=G[jj,jj];det=a*d-b*b
 assert min(det/(a*d))>1.e-9 and len(ii)==1128
 u=(z[:,ii]*d-z[:,jj]*b)/det;v=(z[:,jj]*a-z[:,ii]*b)/det
 score=np.where((u>=0)&(v>=0),u*z[:,ii]+v*z[:,jj],-np.inf)
 ray=np.maximum(z,0)/np.diag(G);rr=ray*z
 k=np.arange(len(h));a1=rr.argmax(1);p=score.argmax(1);two=score[k,p]>rr[k,a1]
 coef=np.zeros_like(z)
 coef[k,a1]=ray[k,a1];single=coef@V
 coef[two]=0;coef[k[two],ii[p[two]]]=u[k,p][two];coef[k[two],jj[p[two]]]=v[k,p][two]
 part=coef@V;res=x-part
 assert (coef>=0).all() and ((coef>1e-10).sum(1)<=2).all()
 np.testing.assert_allclose(sq(x),sq(part)+sq(res),atol=2.e-10,rtol=2.e-10)
 assert np.max(abs((res@V.T)*coef))<1.e-9
 assert (sq(res)<=sq(x-single)+1.e-9).all()
 return coef,part,single
def matched(h,j,rng):
 # Match length and the component along h. Randomize the remaining direction in h-perp.
 x=h.astype(float)
 def par(a):return x*(np.sum(x*a,axis=1)/sq(x))[:,None]
 u=par(j);v=rng.standard_normal(x.shape);e=v-par(v)
 q=u+e*np.sqrt(sq(j-u)/sq(e))[:,None]
 np.testing.assert_allclose(sq(x-q),sq(x-j),atol=2e-9)
 np.testing.assert_allclose(sq(q),sq(j),atol=2e-9)
 return q
def streams(p,x):
 cache=[];z=tail(p,stem(p,x),cache=cache)
 return [v[0] for v in cache[:-1]]+[cache[-1]],z
def metric(z,b):
 orig=z.argmax(1);q=np.arange(len(b))
 return np.array([(b.argmax(1)!=orig).mean(),np.sqrt(np.mean(centered(b-z)**2)),np.mean(centered(z-b)[q,orig])])
def stage(seed,p,label,cal,t,y,demo=None):
 H,z=streams(p,t);L=jac(p,stem(p,cal))[0];out=[]
 if demo is not None:states,zd=streams(p,demo)
 for l,h in enumerate(H):
  V=L[l];coef,j,j1=sparse(h,V)
  def cut(part):return tail(p,(h-part).astype('f'),l)
  src=z.argmax(1);probe=(h@V).argmax(1)
  direct=h@p[-2];u=cut(j);metrics=metric(z,u);rng=np.random.default_rng(seed+7707+l)
  other=np.mean([metric(z,cut(matched(h,j,rng))) for _ in range(8)],axis=0)
  aux=sparse(h,p[-2])[1]
  row=dict(seed=seed,phase=label,layer=l,n=len(h),share=np.mean(sq(j)/sq(h.astype(float))),share1=np.mean(sq(j1)/sq(h.astype(float))),
       lateral=np.mean(sq(aux)/sq(h.astype(float))),read=(probe==src).mean(),logit=(direct.argmax(1)==src).mean(),truth=(src==y).mean(),
       flip=metrics[0],error=metrics[1],drop=metrics[2],rand=other[0],randerr=other[1],randdrop=other[2],
       flip1=metric(z,cut(j1))[0],keep=metric(z,tail(p,j.astype('f'),l))[0],direct=metric(z,cut(aux))[0],
       restore=np.max(abs(tail(p,((h-j)+j).astype('f'),l)-z)))
  assert row['restore']<2e-5
  put('cone_layers',row)
  if demo is not None:
   x=states[l];c,g,_=sparse(x,V);r=matched(x,g,np.random.default_rng(910+l))
   cs=[]
   for i in range(len(x)):
    idx=np.flatnonzero(c[i]>0);idx=idx[np.argsort(-c[i,idx]*np.linalg.norm(V[:,idx],axis=0))]
    item=dict(h=x[i],part=g[i],res=x[i]-g[i],beta=c[i,idx],ids=idx,atoms=V[:,idx].T,scores=x[i]@V,direct=x[i]@p[-2],
       share=sq(g[i])/sq(x[i].astype(float)),z=zd[i],ctrl=r[i],sham=tail(p,(x[i]-r[i]).astype('f'),l),only=tail(p,g[i].astype('f'),l))
    item['paths']=tail(p,(x[i]-np.linspace(0,1,41)[:,None]*g[i]).astype('f'),l)
    item['one']=[tail(p,(x[i]-c[i,k]*V[:,k].astype(float)).astype('f'),l) for k in idx]
    cs.append(item)
   out.append(cs)
 return out
def ablation(p,cal,L,amount):
 # Additional candidate: preserve responses to removing the sparse component instead of swapping.
 h=stem(p,cal);acts=[];tail(p,np.vstack([h,h-amount]).astype('f'),cache=acts)
 blocks=[]
 for l in range(D):
  j=2+3*l;up=acts[l][1];v=up[:448];diff=up[448:]-v;w=p[j+2]
  n=(v*v).mean(0)*(w*w).sum(1);m=(diff*diff).mean(0)*(centered(w@L[l+1])**2).sum(1)
  sc=n/(n.mean()+1e-12)+m/(m.mean()+1e-12)
  A=np.vstack([v,diff*(np.linalg.norm(v)/max(np.linalg.norm(diff),1e-9))]);G=(A.T@A).astype(float)
  blocks.append((np.argsort(-sc),G,A.T@(A@w),.002*G.trace()/384,sc))
 return blocks
def rank(a):return a[0].argsort()+1
def select(seed,p,cal,t,demo):
 L=jac(p,stem(p,cal))[0];V=L[0];h=stem(p,t);z=tail(p,h)
 swap,a,b=patchset(h,z,V,47,seed+811);target=tail(p,swap)
 amount=sparse(h,V)[1]
 def effect(net):
  normal=tail(net,h);return centered(tail(net,(h-amount).astype('f'))-normal)
 ref=effect(p)
 natural=setup(p,cal,seed,'N')[1];original=setup(p,cal,seed,'J')[1]
 def reorder(order,fit):return [(o[0],*f[1:4],o[4]) for o,f in zip(order,fit)]
 hc=stem(p,cal);sh=sparse(hc,V)[1]
 cones=ablation(p,cal,L,sh)
 rand=ablation(p,cal,L,matched(hc,sh,np.random.default_rng(seed+932)))
 stores={'N':natural,'list':reorder(original,natural),'fit':reorder(natural,original),'J':original,'cone':cones,'sham':rand}
 story={};lst={}
 for key,blocks in stores.items():
  q=project(p,blocks,128);arg=compare(target,tail(q,swap),a,b)
  changed=[np.sum((rank(b0)<=128)&(rank(a0)>128)) for b0,a0 in zip(blocks,natural)]
  row=dict(seed=seed,mode=key,**arg,cone=rel(effect(q),ref),replace=sum(changed),n=128)
  put('cone_choice',row)
  if key in ['J','N']:
   check=next(r for r in load('transfer') if r['mode']==key and r['seed']==seed and r['strength']==1)
   assert abs(check['err']-row['err'])<1e-5
  if seed==17:
   hd=stem(p,demo[:1]);jv=sparse(hd,V)[1]
   story[key]=dict(changed=changed,rank=[rank(k) for k in blocks],scores=[k[4] for k in blocks],base=tail(q,hd)[0],cut=tail(q,(hd-jv).astype('f'))[0])
   lst[key]=q
 if seed==17:
  # Hold the probe fixed, vary one block at a time. All gates are recomputed.
  orderN=rank(natural[0]);orderJ=rank(original[0]);orderC=rank(cones[0])
  active=np.maximum(stem(p,demo[:1])@p[2]+p[3],0)[0]
  for name,alt in [('J',orderJ),('cone',orderC)]:
   pair=[]
   for condition in [(orderN>128)&(alt<=128),(orderN<=128)&(alt>128)]:
    poss=np.flatnonzero(condition);assert len(poss)>0
    pick=int(poss[np.argmax(active[poss]*np.linalg.norm(p[4][poss],axis=1))])
    pair.append(pick)
   story[name]['picks']=pair
  save('cone_choice_trace',story)
def run():
 x,y,*_=read();tx,ty,tc=data();t=tx[31::256];labels=ty[31::256];assert len(t)==128
 demo=np.vstack([x[1577],t[:11]])
 story={}
 for seed in SEEDS:
  p,m,u,rng=begin(seed,M);order=rng.permutation(len(x));cal=x[order[:448]]
  initial=stage(seed,p,'init',cal,t,labels,demo if seed==17 else None)
  train_ep(p,m,u,x,y,order,0)
  first=stage(seed,p,'warm',cal,t,labels,demo if seed==17 else None)
  q=project(p,setup(p,cal,seed,'J')[1],128)
  small=stage(seed,q,'handoff',cal,t,labels,demo if seed==17 else None)
  final=stage(seed,restore2('R',seed),'final',cal,t,labels,demo if seed==17 else None)
  select(seed,p,cal,t,demo)
  if seed==17:
   story=dict(init=initial,warm=first,handoff=small,final=final)
   save('cone_trace',dict(snap=story,chars=chars,truth=np.r_[y[1577],labels[:11]],ids=np.r_[1577,np.arange(31,len(tx),256)[:11]],
        keys=demo[:,:192].reshape(-1,4,48).argmax(2)[:,::-1]))
  print('complete',seed,flush=True)
if __name__=='__main__':
 with threadpool_limits(1):
  assert not any((OUT/(f+'.csv')).exists() for f in ['cone_layers','cone_choice'])
  run()
