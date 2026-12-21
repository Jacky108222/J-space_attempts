from tri_flex import *
import ctypes as ct
V=ct.c_void_p;I=ct.c_int
lib=ct.CDLL(str((BASE/'flex.dll').resolve()))
fn=lib.run;fn.argtypes=[V,I,I,V,I,V,V,V];fn.restype=I
def infer(p,x):
 n,d=x.shape;ws=np.asarray(widths(p),dtype=np.int32)
 assert x.dtype==np.float32 and x.flags.c_contiguous and d==60 and p[0].shape==(60,64) and p[-2].shape==(64,10)
 assert all(a.dtype==np.float32 and a.flags.c_contiguous for a in p)
 assert all(p[4+3*i].shape==(w,64) and p[2+3*i].shape==(64,w) and p[3+3*i].shape==(w,) for i,w in enumerate(ws))
 ptr=(V*22)(*[a.ctypes.data for a in p]);z=np.empty((n,10),'f');counts=np.empty((n,6),'i')
 start=now();r=fn(ptr,n,d,ws.ctypes.data,0,x.ctypes.data,z.ctypes.data,counts.ctypes.data)
 dt=now()-start
 assert r==0 and (counts==ws).all()
 return dt*1.e6/n,z
def trigger(p,trip,e):
 x,y,_=trip;a=predict(p,x.reshape(-1,60)).argmax(1).reshape(y.shape)
 good=(a[1]==y[1])&(a[2]==y[2]);bad=(a[0]!=a[1])
 diff=(good.astype(int)-bad).reshape(2,50,8).sum((0,2))
 pos=int((diff>0).sum());neg=int((diff<0).sum());pv=float(binom.sf(pos-1,pos+neg,.5)) if pos+neg else 1.
 return dict(epoch=e,good=good.mean(),bad=bad.mean(),pos=pos,neg=neg,tie=50-pos-neg,pvalue=pv,go=pv<=.05/5,bygroup=diff)
def create(p,nat,ed,first,s,rule):
 fees={};ix=np.random.default_rng(s+700).choice(ed[0][1].shape[1],256,replace=False)
 blocks,L=make_blocks(p,nat[0][0][first[:448]],ed[0][0][:,ix],ed[0][1][:,ix],rule,fees)
 return blocks,fees
def solve(p,blocks,ws):
 q=p[:2];ids=[]
 for l,(order,G,b,ridge,*_) in enumerate(blocks):
  k=ws[l];i=2+3*l;ix=np.sort(order[:k]);ids.append(ix)
  if k==192:q.extend(p[i:i+3]);continue
  w=np.linalg.solve(G[np.ix_(ix,ix)]+ridge*np.eye(k),b[ix]+ridge*p[i+2][ix]).astype('f')
  q.extend([p[i][:,ix].copy(),p[i+1][ix],w])
 return q+p[-2:],ids
def inherit(q,ids,m,u):
 for state in [m,u]:
  for l,ii in enumerate(ids):
   if len(ii)==192:continue
   j=2+l*3;state[j]=state[j][:,ii].copy();state[j+1]=state[j+1][ii];state[j+2]=np.zeros_like(q[j+2])
def refit(p,m,u,nat,ed,first,s,rule,ws):
 blocks,fees=create(p,nat,ed,first,s,rule)
 t=now();q,ids=solve(p,blocks,ws);inherit(q,ids,m,u);fees['solve']=now()-t
 return q,dict(fees=fees,ids=ids)
def orderpacks(blocks):
 score=[b[5][b[0]] for b in blocks];sums=np.asarray(score,dtype=float).reshape(6,24,8).sum(-1)
 # 1 pack reserved per layer. Sort all marginal benefits; prefix property follows from row ordering.
 order=np.argsort(-sums[:,1:].ravel(),kind='stable')
 return sums,order
def alloc(order,num):
 return ((1+np.bincount(order[:num-6]//23,minlength=6))*8).tolist()
def choose(p,m,u,nat,ed,first,s,k):
 blocks,fees=create(p,nat,ed,first,s,'J' if k=='J' else 'T')
 begin=now();sums,order=orderpacks(blocks);val=nat[1][0][:256]
 grid=[];hi=143;lo=6;best=None;measuretime=0.
 while lo<=hi:
  n=(lo+hi)//2;ws=alloc(order,n)
  q,ids=solve(p,blocks,ws)
  t=now();tq=[];tp=[]
  infer(p,val);infer(q,val)
  for rep in range(5):
   if (rep+len(grid)+RUNS.index(s))%2:
    tq.append(infer(q,val)[0]);tp.append(infer(p,val)[0])
   else:
    tp.append(infer(p,val)[0]);tq.append(infer(q,val)[0])
  measuretime+=now()-t
  rate=float(np.median(np.array(tq)/tp));passed=rate<=.2
  grid.append(dict(n=n,ws=ws,parent=tp,candidate=tq,ratio=rate,passed=passed))
  if passed:
   best=q,ids,n;lo=n+1
  else:hi=n-1
 if best is None:q=p;ids=[np.arange(192) for _ in range(6)];n=144
 else:q,ids,n=best;inherit(q,ids,m,u)
 fees['measured']=measuretime;fees['search_total']=now()-begin
 return q,dict(fees=fees,grid=grid,ids=ids,packs=sums,order=order,n=n,rank=[b[0] for b in blocks],scores=[b[5] for b in blocks])

