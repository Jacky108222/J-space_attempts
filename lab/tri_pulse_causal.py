"""Post-training interventions. The list of directions uses labels solely in this diagnostic."""
from tri_pulse_eval import *
from tri_cones import matched
def states(p,x):
 c=[];z=src.tail(p,src.stem(p,x),cache=c)
 return [a[0] for a in c[:-1]]+[c[-1]],z
def causal():
 ready();out=[];demos=[];examples={}
 for s in seeds:
  x,y,ab=src.natural(s,0);xt,t,pairs=triple(s)
  n=t.shape[1];a,b=t[1],t[2];i=np.arange(n)
  cal=x[np.random.default_rng(s+130).permutation(len(x))[:448]]
  correct={};nets={};info={}
  for k in 'FCPGSH':
   p=load(s,k);arr,z=states(p,xt);z=z.reshape(3,n,10)
   correct[k]=(z.argmax(-1)==t).all(0);nets[k]=(p,arr,z)
  index={}
  for first,second in [('H','G'),('G','H')]:
   mask=correct[first]&~correct[second]&(nets['H'][-1][1].argmax(1)==a)
   if mask.any():index[first]=int(np.flatnonzero(mask)[0])
  if 'H' not in index:index['H']=int(np.flatnonzero(correct['H'])[0])
  for k,(p,arr,z) in nets.items():
   L=lens(p,src.stem(p,cal))[0];eligible=z[1].argmax(1)==a
   assert eligible.sum()>0
   if k=='H':
    for desc,r in index.items():
     pred={v:f[2][:,r].argmax(1) for v,f in nets.items()}
     info[desc]=dict(seed=s,index=r+1,pairs=pairs[:,r],truth=t[:,r],pred=pred,detail=[])
   for j in range(7):
    old=arr[j][n:2*n].astype(float);new=arr[j][2*n:].astype(float)
    basis=np.stack((L[j][:,a].T,L[j][:,b].T),-1).astype(float)
    pinv=np.linalg.pinv(basis)
    def coordinates(x):return (pinv@x[:,:,None])[:,:,0]
    def vec(c):return (basis@c[:,:,None])[:,:,0]
    u,v=coordinates(old),coordinates(new)
    swap=vec(u[:,::-1]-u);proj=vec(v-u);perp=new-old-proj
    np.testing.assert_allclose(coordinates(old+swap),u[:,::-1],atol=1.e-8)
    np.testing.assert_allclose(coordinates(old+proj),v,atol=1.e-8)
    np.testing.assert_allclose(coordinates(perp),0,atol=1.e-8)
    def readout(d):return src.tail(p,np.asarray(old+d,dtype='f',order='C'),start=j)
    np.testing.assert_allclose(readout(proj+perp),z[2],atol=.0005,rtol=.00004)
    def margin(z):return z[i,b]-z[i,a]
    values=dict(source=z[1],swap=readout(swap),project=readout(proj),rest=readout(perp),whole=z[2])
    rng=np.random.default_rng(30717+s+j)
    rnd=np.array([readout(-matched(old,-proj,rng)) for _ in range(8)])
    def metrics(logits):
     zz=logits.reshape(-1,n,10)
     gains=np.array([margin(a1)-margin(z[1]) for a1 in zz])
     return ((zz.argmax(-1)==b)[:,eligible].mean(),gains[:,eligible].mean())
    record=dict(seed=s,k=k,layer=j,eligible=eligible.sum(),total=n,energy=(np.sum(proj**2,1)/np.sum((new-old)**2,1))[eligible].mean())
    for name,res in list(values.items())+[('random',rnd)]:record[name],record[name+'_gain']=metrics(res)
    out.append(record)
    if k=='H':
     for desc,r in index.items():
      info[desc]['detail'].append(dict(layer=j,c0=u[r],c1=v[r],energy=(proj[r]@proj[r])/((new[r]-old[r])@(new[r]-old[r])),pred={name:int(v0[r].argmax()) for name,v0 in values.items()},gap={name:margin(v0)[r] for name,v0 in values.items()}))
  examples[s]=info
  print('interventions',s,flush=True)
 write('causal',out);store(D/'examples.json',examples)
def trace():
 allrows={}
 for s in seeds:
  x,y,ab=src.natural(s,0);p=load(s,'F','e1');g=read(s,'G')['choice'];p0=read(s,'P')['choice']
  cal=x[np.random.default_rng(s+130).permutation(len(x))[:448]]
  cc,_=states(p,cal);L=lens(p,cc[0])[0]
  ix=np.asarray(g['sample']);batch=x[ix];arr,z=states(p,batch)
  assert (batch[:448]!=batch[448:]).sum()==896
  rank=np.argsort(-(z[:448]+z[448:]),axis=1);a,b=rank[:,0],rank[:,1]
  layers=[]
  for j in range(6):
   U,d,W=p[2+j*3:5+j*3]
   v=np.maximum(arr[j]@U+d,0);freq=(np.maximum(cc[j]@U+d,0)>0).mean(0)
   raw=(v[448:]-v[:448])*((W@(L[j+1][:,b]-L[j+1][:,a])).T)
   measure=norm((raw.astype(float)**2).mean(0))
   np.testing.assert_allclose(measure,g['terms'][j]['extra'],atol=1.e-7)
   flag=np.zeros(192,int);flag[g['ids'][j]]=1;flag[p0['ids'][j]]+=2
   candidates=np.flatnonzero(flag==1)
   if not len(candidates):candidates=np.flatnonzero((flag&1)>0)
   unit=int(candidates[np.argmax(measure[candidates])]);r=int(np.argmax(abs(raw[:,unit])))
   # Two original inputs, and exact finite ablation in the frozen parent.
   idx=[r,r+448];zc=z[idx];features=v[idx].copy();features[:,unit]=0
   z0=src.tail(p,arr[j][idx]+features@W,start=j+1)
   def resp(log):
    h=log[:,b[r]]-log[:,a[r]]
    return float(h[1]-h[0])
   span=np.stack([v[r],v[r+448]])
   direction=W[unit]@(L[j+1][:,b[r]]-L[j+1][:,a[r]])
   layers.append(dict(n=len(g['ids'][j]),flag=flag,unit=unit,ix=r,first=ab[ix[r]],second=ab[ix[r+448]],values=span.round(5),freq=freq,act=span[:,unit],a=a[r],b=b[r],direction=direction,approx=raw[r,unit],pre=resp(zc),cut=resp(z0),actual=resp(zc)-resp(z0),energy=g['terms'][j]['natural'][unit],extra=measure[unit],pos=int(np.flatnonzero(np.asarray(g['ids'][j])==unit)[0])))
  allrows[s]=layers
 store(D/'units.json',allrows)
if __name__=='__main__':
 with threadpool_limits(1):causal();trace()
