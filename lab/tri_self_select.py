"""No target labels, input-pair construction or carry rules in selection."""
from tri_self import *
from tri_flex_search import infer,solve,inherit,orderpacks,alloc
from tri_tasks import lens,cone,matched,sq
from scipy.stats import binom
def gap(z,a,b):
 i=np.arange(len(a));return z[...,i,b]-z[...,i,a]
def edit(h,z,L,rng,target=None):
 rank=np.argsort(-z,axis=1)
 a=rank[:,0];b=rank[:,1] if target is None else target
 c=cone(h,L)[0];i=np.arange(len(h))
 if ACTIVE:
  # Choose a direction with nonzero mass, with a distinct unused destination.
  # Exclude the model's current winner so switching to b is measurable.
  a=np.where(c.max(1)>0,c.argmax(1),rank[:,0])
  valid=c==0;valid[i,rank[:,0]]=False;valid[i,a]=False
  b=np.where(valid,z,-np.inf).argmax(1)
  if target is not None:
   valid[i,b]=False
   b=np.where(valid,rng.random(valid.shape),-np.inf).argmax(1)
  assert np.all(c[i,b]==0) and np.all(a!=b)
 dm=(c[i,a]-c[i,b])[:,None]*(L[:,b].T.astype(float)-L[:,a].T)
 rnd=-matched(h,-dm,rng)
 d=dm.astype('f');r=rnd.astype('f')
 return a,b,c,d,r
def decide(p,cal,v,groups,s,e):
 t=now();L=lens(p,stem(p,cal))[0];dt=now()-t
 # Gate on the first half of ordinary validation; use distinct rows for latency.
 h=stem(p,v[:1000]);z=tail(p,h);a,b,c,d,r=edit(h,z,L[0],np.random.default_rng(s+905+e))
 old=gap(z,a,b);gj=gap(tail(p,h+d),a,b)-old;gr=gap(tail(p,h+r),a,b)-old
 ix=np.unique(groups[:1000],return_inverse=True)[1]
 diff=np.bincount(ix,weights=gj-gr);win=int((diff>0).sum());lose=int((diff<0).sum());n=win+lose
 prob=float(binom.sf(win-1,n,.5)) if n else 1.
 return dict(epoch=e,lens=dt,win=win,lose=lose,tie=len(diff)-n,pvalue=prob,go=prob<=.01,
             j=gj.mean(),random=gr.mean(),zero=(sq(d)==0).mean()),L
def removal(p,c,l,a,b,ref):
 # For each neuron remove its write from BOTH branches and rerun the exact downstream network.
 n=len(a);before,v=c[l];after=c[l+1][0] if l<5 else c[-1]
 w=p[4+3*l];result=np.empty((len(w),n),dtype='f')
 for j in range(0,len(w),16):
  q=slice(j,j+16)
  states=after[None,:,:]-v[:,q].T[:,:,None]*w[q,None,:]
  z=tail(p,states.reshape(-1,64),l+1).reshape(-1,2,n,10)
  g=gap(z,a,b)
  result[q]=ref-(g[:,1]-g[:,0])
 return result
def build(p,cal,probe,s,k,L,fees):
 tic=now();h=stem(p,cal);cache=[];tail(p,h,cache=cache);n=len(probe)
 if k!='N':
  if L is None:L=lens(p,h)[0]
  base=stem(p,probe);z=tail(p,base)
  a,b,c,d,r=edit(base,z,L[0],np.random.default_rng(s+391))
  delta=r if k=='R' else d
  states=[];out=tail(p,np.vstack([base,base+delta]),cache=states).reshape(2,n,10)
  g=gap(out,a,b);ref=g[1]-g[0]
 fees['setup']=now()-tic;tic=now()
 blocks=[];stats=[]
 def unit(v):return v/(v.mean()+1.e-12)
 for l in range(6):
  w=p[4+3*l];v=cache[l][1];norm=unit((v**2).mean(0)*sq(w))
  scores=norm
  if k!='N':
   if k=='L':
    dv=states[l][1][n:]-states[l][1][:n]
    sens=w@L[l+1];change=(dv*(sens[:,b]-sens[:,a]).T).T
   else:change=removal(p,states,l,a,b,ref)
   response=unit((change.astype(float)**2).mean(1))
   scores=norm+response
   stats.append(dict(natural=norm,finite=response,change=change[:,0]))
  G=(v.T@v).astype(float)
  blocks.append((np.argsort(-scores),G,v.T@(v@w),.002*G.trace()/192,norm,scores))
 fees['score']=now()-tic
 example={}
 if k!='N':example=dict(a=a[0],b=b[0],coeff=c[0],h=base[0],d=delta[0],z=out[:,0],gap=g[:,0],L=L[0],ref=ref[0],active=(sq(delta)>0).sum())
 return blocks,stats,example
def search(p,blocks,x):
 start=now();sums,order=orderpacks(blocks);lo=6;hi=143;grid=[];best=None
 while lo<=hi:
  num=(lo+hi)//2;ws=alloc(order,num);q,ids=solve(p,blocks,ws)
  infer(p,x);infer(q,x);a=[];b=[]
  for rep in range(5):
   if (rep+len(grid))%2:b.append(infer(q,x)[0]);a.append(infer(p,x)[0])
   else:a.append(infer(p,x)[0]);b.append(infer(q,x)[0])
  ratio=float(np.median(np.array(b)/a))
  grid.append(dict(n=num,widths=ws,parent=a,candidate=b,ratio=ratio,passed=ratio<=.20))
  if ratio<=.20:lo=num+1;best=q,ids
  else:hi=num-1
 if best is None:best=(p,[np.arange(192) for _ in range(6)])
 return *best,grid,now()-start
def shrink(p,m,u,cal,probe,val,s,k,L,plan):
 fees={};blocks,stats,example=build(p,cal,probe,s,k,L,fees)
 if k=='J':q,ids,grid,fees['search']=search(p,blocks,val[1000:1256])
 else:
  t=now();q,ids=solve(p,blocks,plan['widths']);fees['search']=now()-t;grid=[]
 inherit(q,ids,m,u)
 return q,dict(ids=ids,stats=stats,example=example,fees=fees,grid=grid,order=[b[0] for b in blocks],score=[b[5] for b in blocks])

