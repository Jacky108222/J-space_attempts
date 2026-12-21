from tri_pulse import *
import tri_flex_search as cpu
import ctypes as ct,csv,statistics as st
from tri_self_eval import triple
arms=arms+extension
def write(n,rows):
 with (D/(n+'.csv')).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def data(n):
 with (D/(n+'.csv')).open(encoding='utf8') as f:
  def num(v):
   try:return float(v)
   except ValueError:return v
  return [{k:num(v) for k,v in r.items()} for r in csv.DictReader(f)]
def ready():
 assert all(path(s,k).exists() and path(s,k,'.npz').exists() for s in seeds for k in arms)
 previous=set().union(*[set(src.backgrounds(s)[2]) for s in src.SEEDS[:4]])
 for s in seeds:
  tr,val,test=map(set,src.backgrounds(s));assert not tr&val and not tr&test and not val&test and not test&previous
  previous|=test
  for k in arms:
   rec=read(s,k)
   assert rec['step']==1410 and rec['params']==4554+129*sum(rec['widths'])
   if k not in 'FTC':assert rec['widths']==read(s,'N')['widths']
   else:assert rec['widths']==[192]*6
   if k in review:assert {a:b for a,b in rec['replay'].items() if a!='group'}==read(s,'T')['replay']
   if k in extension:assert rec['replay']==read(s,'C')['replay']
   for l,r in zip(load(s,'F','e1'),load(s,k,'e1')):assert np.array_equal(l,r)
   if k in 'BQASUH':
    for l,r in zip(load(s,k,'post'),load(s,review[k],'post')):assert np.array_equal(l,r)
def infer(p,x,skip):
 n=len(x);ws=np.asarray(src.widths(p),dtype='i');ptr=(cpu.V*22)(*[a.ctypes.data for a in p])
 z=np.empty((n,10),'f');cnt=np.empty((n,6),'i')
 assert x.flags.c_contiguous and all(a.dtype==np.float32 and a.flags.c_contiguous for a in [x]+p)
 t=now();rc=cpu.fn(ptr,n,60,ws.ctypes.data,skip,x.ctypes.data,z.ctypes.data,cnt.ctypes.data)
 us=(now()-t)*1.e6/n
 assert rc==0 and (cnt<=ws).all() and (cnt>=0).all()
 if not skip:assert (cnt==ws).all()
 return us,z,cnt
def timeit():
 rows=[]
 for s in seeds:
  x,y,_=src.natural(s,2)
  ps={k:load(s,k) for k in arms};ref={};err={}
  for k,p in ps.items():
   _,v,cnt=infer(p,x,0);z=src.predict(p,x)
   np.testing.assert_allclose(v,z,atol=.0008,rtol=.00006);ref[k]=v
   assert np.array_equal(v,infer(p,x,1)[1]);err[k]=(float(abs(v-z).max()),int((v.argmax(1)!=z.argmax(1)).sum()))
  for rep in range(8):
   seq=np.random.default_rng(s+20210+rep//2).permutation(len(arms)*2)[::1-2*(rep%2)]
   for j,t in enumerate(seq):
    k=arms[t//2];skip=int(t%2);us,z,cnt=infer(ps[k],x,skip);assert np.array_equal(z,ref[k])
    rows.append(dict(seed=s,k=k,rep=rep,order=j,skip=skip,us=us,rows=cnt.sum(1).mean(),error=err[k][0],changes=err[k][1],**{'block'+str(i+1):v for i,v in enumerate(cnt.mean(0))}))
  print('time verified',s,flush=True)
 write('clock',rows)
def acc(z,y,v,t):
 a=z.argmax(1);b=v.argmax(1).reshape(t.shape)
 return dict(acc=(a==y).mean(),joint=(b==t).all(0).mean(),stable=(b[0]==b[1]).mean(),switch=(b[1]!=b[2]).mean(),third=(b[2]==t[2]).mean())
def tabulate():
 rows=[];curve=[];tt=data('clock')
 for s in seeds:
  x,y,_=src.natural(s,2);xt,t,pairs=triple(s)
  print('score',s,'triples',t.shape[1],flush=True)
  for k in arms:
   r=read(s,k);w=sum(r['widths'])
   for event in r['hist']:
    tag=event['tag'];p=load(s,k,tag);z=src.predict(p,x);v=src.predict(p,xt);v0=acc(z,y,v,t)
    curve.append(dict(seed=s,k=k,tag=tag,sec=event['sec'],**v0))
   assert tag=='e6'
   def metric(l,field):
    a=[r[field] for r in tt if r['seed']==s and r['k']==k and r['skip']==l];assert len(a)==8
    return st.median(a)
   active=metric(1,'rows')
   rows.append(dict(seed=s,k=k,sec=r['sec'],sel=r['sel'],replay_sec=r['replay_sec'],params=r['params'],n=len(t[0]),**v0,us=metric(0,'us'),skip_us=metric(1,'us'),active=active,width=w,mac=4480+128*w,skip_mac=4480+64*w+64*active))
 write('scores',rows);write('curve',curve)
def cut(p,x,l,ii):
 h=src.stem(p,x)
 for j in range(6):
  u,b,w=p[2+j*3:5+j*3]
  act=(h@u+b).clip(min=0)
  if j==l:act[:,ii]=0
  h=h+act@w
 return h@p[-2]+p[-1]
def diagnose():
 rows=[];freq=[]
 for s in seeds:
  x,y,ab=src.natural(s,0);xt,t,questions=triple(s);p=load(s,'F','e1')
  cal=x[np.random.default_rng(s+130).permutation(len(x))[:448]]
  cache=[];src.tail(p,src.stem(p,cal),cache=cache)
  ids={k:read(s,k)['choice']['ids'] for k in 'NJPGFR' if k!='F'}
  def measure(l=-1,ii=[]):
   z=cut(p,xt,l,ii).reshape(3,-1,10);idx=np.arange(t.shape[1])
   g=z[:,idx,t[2]]-z[:,idx,t[1]]
   return g[[0,2]]-g[1],(z.argmax(-1)==t).all(0).mean()
  base,ok=measure()
  for l in range(6):
   rate=(cache[l][1]>0).mean(0);rare=np.argsort(rate,kind='stable')[:48]
   for k in ids:
    a=ids[k][l]
    freq.append(dict(seed=s,layer=l+1,k=k,n=len(a),rare=len(set(a)&set(rare)),freq=rate[a].mean(),allfreq=rate.mean()))
   for o in 'PNR':
    for k,pair in [('G',o),(o,'G')]:
     ii=sorted(set(ids[k][l])-set(ids[pair][l]));g,acc0=measure(l,ii)
     rows.append(dict(seed=s,layer=l+1,vs=o,k=k,n=len(ii),rare=len(set(ii)&set(rare)),err=np.linalg.norm(g-base)/np.linalg.norm(base),original=ok,loss=ok-acc0))
  print('deletion',s,flush=True)
 write('deletion',rows);write('frequency',freq)
if __name__=='__main__':
 with threadpool_limits(1):
  ready()
  if not (D/'clock.csv').exists():timeit()
  tabulate();diagnose()
