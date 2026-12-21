"""Held-out data split and probe code. Evaluate only after all fits have frozen."""
from tri_self_select import *
from tri_tasks import rel
import csv,statistics as st
def write(n,rows):
 with (ROOT/(n+'.csv')).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def triple(s):
 ids=backgrounds(s)[2]
 hi=np.column_stack([ids//100,ids%100]);hi=hi[hi[:,0]%10+hi[:,1]%10==9]
 v=np.vstack([hi,hi[:,::-1]]);d=np.tile(np.arange(1,9),len(v));v=np.repeat(v,8,axis=0)
 pairs=np.stack([10*v+np.column_stack([d,total-d]) for total in [8,9,10]])
 x,y=addition(pairs.reshape(-1,2));y=y.reshape(3,-1)
 assert np.all(y[0]==y[1]) and np.all((y[1]+1)%10==y[2])
 assert np.isin(groupid(pairs.reshape(-1,2)),ids).all()
 return x,y,pairs
def frozen():
 assert all((location(name(s,k))/(name(s,k)+'.json')).exists() and (location(name(s,k))/(name(s,k)+'.npz')).exists() for s in SEEDS for k in ARMS)
def timing():
 frozen();rows=[]
 for r in (0,1):
  for s in SEEDS[::1-2*r]:
   x,y,_=natural(s,2);models={k:load(s,k) for k in ARMS};truth={}
   for k,p in models.items():
    v=infer(p,x)[1];z=predict(p,x)
    np.testing.assert_allclose(v,z,atol=.0008,rtol=.00006)
    truth[k]=(v,int((z.argmax(1)!=v.argmax(1)).sum()),float(abs(z-v).max()))
   for rep in range(7):
    ks=np.random.default_rng(s+7817+rep).permutation(list(ARMS))[::1-2*r]
    for i,k in enumerate(ks):
     us,v=infer(models[k],x);ref,changes,err=truth[k]
     assert np.array_equal(ref,v)
     rows.append(dict(seed=s,arm=k,round=r,rep=rep,order=i,us=us,error=err,different=changes))
   print('timed',s,r,flush=True)
 write('time',rows)
def probe(p,h,a,b,d):
 return tail(p,h+d)
def test_model(p,x,y,xt,yt):
 z=predict(p,x);v=predict(p,xt).argmax(1).reshape(yt.shape);ok=v==yt
 return dict(total=len(yt[0]),acc=(z.argmax(1)==y).mean(),loss=np.mean(np.logaddexp.reduce(z,1)-z[np.arange(len(y)),y]),joint=ok.all(0).mean(),pair=ok[1:].all(0).mean(),false_flip=(v[0]!=v[1]).mean(),direct=(v[2]==yt[2]).mean())
def audits(s,x,xc,xt,yt):
 plan=read(name(s,'J'));e=plan['epoch'];models={k:load(s,k) for k in ARMS}
 if e:
  old=load(s,'F','e'+str(e));models['pre']=old;models['post']=load(s,'J','post')
 rows=[];drops=[]
 for k,p in models.items():
  z=predict(p,x);h=stem(p,x);L=lens(p,stem(p,xc))[0][0]
  for typ in ['second','new']:
   rank=np.argsort(-z,axis=1);b0=None if typ=='second' else rank[np.arange(len(x)),np.random.default_rng(927+s).integers(2,10,len(x))]
   a,b,c,d,r=edit(h,z,L,np.random.default_rng(800+s),b0);g=gap(z,a,b)
   yj=tail(p,h+d);yr=tail(p,h+r)
   rj=gap(yj,a,b)-g;rr=gap(yr,a,b)-g
   rows.append(dict(seed=s,arm=k,test=typ,n=len(a),active=(sq(d)>0).mean(),swap=rj.mean(),random=rr.mean(),target=(yj.argmax(1)==b).mean(),chance=(yr.argmax(1)==b).mean(),positive=(rj>rr).mean(),norm=np.sqrt(sq(d)).mean()))
   if e and k=='pre' and typ=='new':
    # Hold the direction fixed across models, remove only the disagreeing units, one block at a time.
    ids=plan['choice']['ids'];cache=[];tail(old,np.vstack([h,h+d]),cache=cache)
    tr=[];zt=tail(old,stem(old,xt),cache=tr).reshape(3,-1,10)
    i=np.arange(yt.shape[1])
    def task(q):
     v=q[:,i,yt[2]]-q[:,i,yt[1]]
     return v[[0,2]]-v[1]
    base=task(zt)
    for other in 'NRL':
     comp=read(name(s,other))['choice']['ids']
     for l in range(6):
      for tag,u0,v0 in [('J',ids,comp),(other,comp,ids)]:
       ix=np.setdiff1d(u0[l],v0[l]);w=p[4+l*3][ix]
       def drop(cache):
        after=cache[l+1][0] if l<5 else cache[-1]
        return tail(old,after-cache[l][1][:,ix]@w,l+1)
       q=drop(cache).reshape(2,-1,10);t=drop(tr).reshape(3,-1,10)
       gg=gap(q,a,b)
       drops.append(dict(seed=s,vs=other,arm=tag,layer=l+1,n=len(ix),swap=rel(gg[1]-gg[0],rj),carry=rel(task(t),base),w2=sq(w).sum()))
 return rows,drops
def evaluate():
 frozen();rows=[];ledger=[];diag=[];drop=[]
 with (ROOT/'time.csv').open() as f:ts=list(csv.DictReader(f))
 assert len(ts)==336
 for s in SEEDS:
  x,y,_=natural(s,2);xt,yt,_=triple(s)
  train=natural(s,0)[0];first=np.random.default_rng(s+130).permutation(60000)
  plan=read(name(s,'J'))
  for k in ARMS:
   r=read(name(s,k))
   for entry in r['history']:
    tag=entry['tag'];p=load(s,k,tag)
    metrics=test_model(p,x,y,xt,yt)
    rows.append(dict(seed=s,arm=k,tag=tag,step=entry['step'],sec=entry['sec'],**metrics))
   assert tag=='e6' and widths(p)==r['widths']
   if k!='F':assert r['widths']==plan['widths']
   if r['epoch']:
    e=r['epoch'];assert e==plan['epoch']
    p0=load(s,'F','e'+str(e));pre=load(s,k,'e'+str(e));q=load(s,k,'post')
    assert all(np.array_equal(a,b) for a,b in zip(p0,pre))
    for l,ix in enumerate(r['choice']['ids']):
     assert np.array_equal(q[2+3*l],p0[2+3*l][:,ix])
     assert np.array_equal(q[3+3*l],p0[3+3*l][ix])
   times=[]
   for rep in (0,1):
    v=[float(t['us']) for t in ts if int(t['round'])==rep and t['arm']==k and int(t['seed'])==s]
    assert len(v)==7;times.append(st.median(v))
   ledger.append(dict(seed=s,arm=k,epoch=r['epoch'],widths=' '.join(map(str,r['widths'])),params=r['params'],sec=r['time'],selector=r['selector'],us=times[0],us2=times[1],**metrics))
  print('scored',s,len(yt[0]),flush=True)
  h,b=audits(s,x[:512],train[first[:448]],xt,yt)
  diag+=h;drop+=b
 write('scores',ledger);write('curve',rows);write('swap',diag)
 if drop:write('drop',drop)
 for k in ARMS:
  print(k,[(col,round(st.mean(float(r[col]) for r in ledger if r['arm']==k),5)) for col in ['acc','joint','sec','selector','us','us2','params']],flush=True)
if __name__=='__main__':
 with threadpool_limits(1):
  if not (ROOT/'time.csv').exists():timing()
  evaluate()

