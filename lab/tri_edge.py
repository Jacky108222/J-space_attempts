"""Counterfactual foreground task, fixed prefix split, phase 1."""
from tri_tasks import *
from functools import lru_cache
R=Path('tri_space/edge');R.mkdir(parents=True,exist_ok=True)
SEEDS=[109,137,173];ARMS='FSCTJABRGH'
names=dict(F='全宽',S='直接小网',C='原 J-space',T='题对能量',J='方向选权',A='自动选宽',B='全宽＋复习',R='小网＋复习',G='题对＋复习',H='方向＋复习',D='同宽直训')
def write(name,rows):
 if not rows:return
 f=R/(name+'.csv');new=not f.exists()
 with f.open('a',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]))
  if new:w.writeheader()
  w.writerows(rows)
def readrows(name,**kw):
 f=R/(name+'.csv')
 if not f.exists():return []
 with f.open() as g:return [r for r in csv.DictReader(g) if all(r[k]==str(v) for k,v in kw.items())]
def store(name,o):
 (R/(name+'.json')).write_text(json.dumps(o,default=lambda v:v.tolist(),ensure_ascii=False,allow_nan=False),encoding='utf8')
def file(s,k):return R/f'{s}_{k}.npz'
def model(s,k,tag='e6'):
 with np.load(file(s,k)) as z:return [z[tag+'_'+str(i)] for i in range(22)]
def groupid(ab):
 p=ab//10
 return 100*p.min(1)+p.max(1)
def data_split():
 rng=np.random.default_rng(91208);i,j=np.triu_indices(100);ids=i*100+j
 flag=i%10+j%10==9;assert flag.sum()==500
 subsets=[]
 for mask in (flag,~flag):
  perm=rng.permutation(ids[mask])
  subsets.append(np.split(perm,[len(perm)*8//10,len(perm)*9//10]))
 tags=np.full(10000,-1,dtype='i')
 for s,(hard,easy) in enumerate(zip(*subsets)):
  tags[hard]=s;tags[easy]=s
 a,b=np.triu_indices(1000);pool=np.column_stack([a,b]);where=tags[groupid(pool)]
 natural=[];edges=[]
 for s,size in enumerate([60000,2000,10000]):
  ab=pool[rng.choice(np.flatnonzero(where==s),size,replace=False)]
  rev=rng.random(size)<.5;ab[rev]=ab[rev,::-1]
  natural.append((*addition(ab),ab))
  g=subsets[0][s];u=np.column_stack([g//100,g%100]);u=np.vstack([u,u[:,::-1]])
  d=np.tile(np.arange(1,9),len(u));u=np.repeat(u,8,0)
  triple=np.stack([u*10+np.column_stack([d,c-d]) for c in (8,9,10)])
  x,y=addition(triple.reshape(-1,2));Y=y.reshape(3,-1)
  assert (Y[0]==Y[1]).all() and ((Y[2]-Y[1])%10==1).all()
  assert (tags[groupid(triple.reshape(-1,2))]==s).all()
  edges.append((x.reshape(3,-1,60),Y,triple))
 return natural,edges,tags
def lens_edges(p,h,L):
 # h is a [3,n,64] tensor for 8,9,10. Keep the residual of the middle state.
 j=cone(h.reshape(-1,64),L)[1].reshape(h.shape)
 return (h[1]+(j[[0,2]]-j[1])).astype('f')
def make_blocks(p,x,X,Y,rule,fees):
 """T = finite input response control. J also tests a J-space transplant."""
 start=now();n=X.shape[1];h=stem(p,X.reshape(-1,60)).reshape(3,n,64);a=stem(p,x);sections=[a,h.reshape(-1,64)]
 if rule=='J':
  L=lens(p,a)[0];fees['lens']=now()-start;start=now()
  sections.append(lens_edges(p,h,L[0]).reshape(-1,64));fees['cone']=now()-start;start=now()
 else:L=None
 cache=[];tail(p,np.vstack(sections),cache=cache)
 def unit(v):return v/(v.mean()+1.e-12)
 blocks=[]
 for l in range(6):
  w=p[4+l*3];v=cache[l][1];base=v[:len(a)];u=v[len(a):].reshape(-1,n,192)
  natural=unit(np.mean(base**2,0)*sq(w))
  ds=[u[[0,2]]-u[1]]
  if rule=='J':
   ds.append(u[3:5]-u[1])
   # w_i·(L_{new}−L_{old}) for each true context, downstream of this block.
   gain=(w@L[l+1]);sens=(gain[:,Y[2]]-gain[:,Y[1]]).T**2
  else:sens=sq(w)[None,:]
  scores=[];parts=[base]
  for diff in ds:
   scores.append(unit(np.mean(diff**2*sens[None,:,:],(0,1))))
   delta=diff.reshape(-1,192)
   parts.append(delta*np.float32(np.linalg.norm(base)/(max(np.linalg.norm(delta),1e-9)*np.sqrt(len(ds)))))
  score=natural+np.mean(scores,0)
  B=np.vstack(parts);G=(B.T@B).astype(float)
  blocks.append((np.argsort(-score),G,B.T@(B@w),.002*G.trace()/M,natural,score))
 fees['build']=now()-start
 return blocks,L
def gaptest(z,y):
 r=z.reshape(-1,y.shape[1],10);i=np.arange(y.shape[1]);g=r[:,i,y[2]]-r[:,i,y[1]]
 return g[[0,2]]-g[1],g[[3,4]]-g[1]
def ruler(p,v,X,Y,L):
 n=len(X[0]);h=stem(p,X.reshape(-1,60)).reshape(3,n,64)
 a=stem(p,v);ins=np.vstack([h.reshape(-1,64),lens_edges(p,h,L[0]).reshape(-1,64)])
 z=tail(p,a);real,art=gaptest(tail(p,ins),Y)
 def measure(q):
  b=tail(q,a);direct,code=gaptest(tail(q,ins),Y)
  return dict(drift=rel(centered(b),centered(z)),flip=(b.argmax(1)!=z.argmax(1)).mean(),actual=rel(direct,real),transplant=rel(code,art))
 return measure
def check(r):return r['drift']<=.16 and r['flip']<=.04 and r['actual']<=.20 and r['transplant']<=.25
def switch(s,p,m,u,rule,ix,data,fees,grid,fixed=64):
 natural,edges,_=data
 x=natural[0][0][ix[:448]]
 if rule=='C':blocks,L=prepare(p,x,s,'C',fees=fees)
 else:
  sel=np.random.default_rng(s+700).choice(edges[0][1].shape[1],256,replace=False)
  blocks,L=make_blocks(p,x,edges[0][0][:,sel],edges[0][1][:,sel],'T' if rule in 'TG' else 'J',fees)
 begin=now()
 if rule=='A':
  val=ruler(p,natural[1][0],*edges[1][:2],L)
  for k in [32,48,64,80,96,128,160,192]:
   q=project(p,blocks,k);a=val(q);grid.append(dict(seed=s,k=k,passed=int(check(a)),**a))
   if check(a):break
  assert check(a)
 else:k=fixed;q=project(p,blocks,k)
 ids=np.array([np.sort(a[0][:k]) for a in blocks])
 if k!=192:
  for state in [m,u]:
   for l,ii in enumerate(ids):
    j=2+l*3;state[j]=state[j][:,ii].copy();state[j+1]=state[j+1][ii];state[j+2]=np.zeros_like(q[j+2])
 fees['solve']=now()-begin
 return q,ids
def one(s,arm,data,fixed=64):
 natural,edges,_=data;x,y,_=natural[0]
 k=fixed if arm in 'SR' else 192
 if arm=='D':k=int(readrows('fit',seed=s,arm='A')[0]['k'])
 if arm=='Y':k=int(readrows('fit',seed=s,arm='W')[0]['k'])
 replay=arm in 'BRGHY'
 gc.collect();up=uptime();cpu=time.process_time();tic=now()
 p=init(60,10,k,s);m=[np.zeros_like(a) for a in p];u=[np.zeros_like(a) for a in p]
 rng=np.random.default_rng(s+130);rv=np.random.default_rng(s+10009)
 grid=[];times=[];store0={};ex=fee=draw=0.;step=visits=repeat=0
 costs=dict(lens=0.,cone=0.,build=0.,solve=0.)
 def snap(tag):
  nonlocal ex
  a=now();times.append(dict(seed=s,arm=arm,step=step,tag=tag,sec=a-tic-ex,k=p[2].shape[1]))
  pack(store0,tag,p);ex+=now()-a
 for e in range(6):
  order=rng.permutation(len(x))
  if e==1 and replay:
   b=now();exx=edges[0][0].reshape(-1,60);ey=edges[0][1].reshape(-1);draw+=now()-b
  for j in range(0,len(x),256):
   idx=order[j:j+256];a=x[idx];b=y[idx];step+=1;visits+=len(idx)
   if e and replay:
    d=now();size=len(idx)//8;which=rv.integers(len(ey),size=size)
    a[-size:]=exx[which];b[-size:]=ey[which];repeat+=size;draw+=now()-d
   adam(p,m,u,gradient(p,a,b,len(idx)),step)
  snap('e'+str(e+1))
  if e==0 and arm in 'CTJAGH':
   b=now();p,ids=switch(s,p,m,u,arm,order,data,costs,grid,fixed);fee=now()-b
   store0['ids']=ids;snap('post')
 wall=now()-tic;awake=uptime()-up;cpu=time.process_time()-cpu
 assert abs(wall-awake)<.6 and step==1410 and visits==360000
 assert repeat==(37500 if replay else 0)
 return dict(seed=s,arm=arm,k=p[2].shape[1],params=sum(a.size for a in p),step=step,visits=visits,replaced=repeat,sec=wall-ex,cpu=cpu,copy=ex,wall=wall,handoff=fee,draw=draw,**costs),store0,times,grid
def run_all():
 data=data_split()
 for j,s in enumerate(SEEDS):
  cycle=ARMS[j*3:]+ARMS[:j*3]+''
  for k in cycle+'D':
   if readrows('fit',seed=s,arm=k):continue
   if k=='D' and int(readrows('fit',seed=s,arm='A')[0]['k']) in (64,192):continue
   row,z,times,grid=one(s,k,data)
   np.savez(file(s,k),**z);write('times',times);write('gate',grid);write('fit',[row])
   print(s,k,row['k'],round(row['sec'],3),round(row['handoff'],3),flush=True)
if __name__=='__main__':
 with threadpool_limits(1):run_all()
