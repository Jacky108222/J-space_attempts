"""Adaptive transfer of a 6-block model. See tri_flex_plan.txt."""
from tri_edge import *
import math
from scipy.stats import binom
BASE=Path('tri_space/auto');BASE.mkdir(parents=True,exist_ok=True)
RUNS=[211,257,307,353]
ARMS0='FBHJGPD'
def dataset_new(seed):
 fold=RUNS.index(seed);rng=np.random.default_rng(771261);i,j=np.triu_indices(100);ids=i*100+j
 flag=i%10+j%10==9
 subsets=[]
 for mask in (flag,~flag):
  parts=np.roll(rng.permutation(ids[mask]).reshape(10,-1),-fold,axis=0)
  subsets.append([parts[2:].ravel(),parts[1],parts[0]])
 tags=np.full(10000,-1,dtype='i')
 for s,(hard,easy) in enumerate(zip(*subsets)):tags[hard]=s;tags[easy]=s
 a,b=np.triu_indices(1000);pool=np.column_stack([a,b]);where=tags[groupid(pool)]
 natural=[];edges=[];rng=np.random.default_rng(seed+61003)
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
def putjson(name,d):
 (BASE/(name+'.json')).write_text(json.dumps(d,default=lambda x:x.tolist(),ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
def getjson(name):return json.loads((BASE/(name+'.json')).read_text(encoding='utf8'))
def key(s,k):return f'run_{s}_{k}'
def get(s,k,tag='e6'):
 with np.load(BASE/(key(s,k)+'.npz')) as z:return [z[tag+'_'+str(i)] for i in range(22)]
def widths(p):return [p[2+i*3].shape[1] for i in range(6)]
def initialize(ws,s):
 if len(set(ws))==1:return init(60,10,ws[0],s)
 rng=np.random.default_rng(s)
 def w(a,b,scale=1):return (rng.normal(size=(a,b))*scale/np.sqrt(a)).astype('f')
 p=[w(60,64,1.35),np.zeros(64,'f')]
 for k in ws:p.extend([w(64,k),np.zeros(k,'f'),w(k,64,.35)])
 return p+[w(64,10),np.zeros(10,'f')]
def train(s,k,data):
 nat,ed,tags=data;x,y,_=nat[0]
 cfg=getjson(key(s,'J')) if k in 'PDM' else None
 if k in 'JG':from tri_flex_search import trigger,choose
 if k=='P':from tri_flex_search import refit
 if k=='M':from tri_flex_mix import mix
 gc.collect();cpu=time.process_time();tic=now()
 p=initialize(cfg['widths'] if k=='D' else [192]*6,s);m=[np.zeros_like(v) for v in p];u=[np.zeros_like(v) for v in p]
 rng=np.random.default_rng(s+130);rv=np.random.default_rng(s+10009)
 snaps={};history=[];extra=cost=draw=0.;step=repeat=0;epoch=0;attempt=False;events=[];details={}
 def snap(tag):
  nonlocal extra
  a=now();history.append(dict(tag=tag,step=step,sec=a-tic-extra,widths=widths(p)));pack(snaps,tag,p);extra+=now()-a
 for e in range(1,7):
  order=rng.permutation(len(x))
  if e==1:first=order
  if e==2 and k!='F':
   q=now();ex=ed[0][0].reshape(-1,60);ey=ed[0][1].reshape(-1);draw+=now()-q
  for j in range(0,len(x),256):
   idx=order[j:j+256];a=x[idx];b=y[idx];step+=1
   if e>1 and k!='F':
    q=now();n=len(idx)//8;ix=rv.integers(len(ey),size=n)
    a[-n:]=ex[ix];b[-n:]=ey[ix];repeat+=n;draw+=now()-q
   adam(p,m,u,gradient(p,a,b,len(idx)),step)
  snap('e'+str(e))
  if not attempt and e<6 and k in 'HJGPM':
   start=now();go=False
   if k=='H':go=True
   elif k in 'PM':go=e==cfg['epoch']
   else:
    ev=trigger(p,ed[1],e);events.append(ev);go=ev['go']
   if go:
    attempt=True
    if k=='H':
     fees={};p,ids=switch(s,p,m,u,k,first,data,fees,[],40)
     details=dict(fees=fees,ids=ids)
    elif k=='M':
     p,details=mix(p,m,u,nat,ed,first,s,cfg['widths'])
    elif k=='P':
     p,details=refit(p,m,u,nat,ed,first,s,'T',cfg['widths'])
    else:p,details=choose(p,m,u,nat,ed,first,s,k)
    if sum(widths(p))<1152:epoch=e
   cost+=now()-start
   if go:snap('post')
 wall=now()-tic;cpu=time.process_time()-cpu
 assert repeat==(0 if k=='F' else 37500) and step==1410
 ws=widths(p);num=sum(w.size for w in p);assert num==4554+129*sum(ws)
 result=dict(seed=s,arm=k,widths=ws,epoch=epoch,params=num,step=step,repeat=repeat,sec=wall-extra,wall=wall,cpu=cpu,copy=extra,select=cost,draw=draw,history=history,events=events,details=details)
 np.savez(BASE/(key(s,k)+'.npz'),**snaps);putjson(key(s,k),result)
 print(s,k,'six epochs',round(wall-extra,3),'select',round(cost,3),'at',epoch,'widths',ws,flush=True)
def main():
 for i,s in enumerate(RUNS):
  data=dataset_new(s)
  order=['FJBGHPD','GJHFBPD','JBGDPHF','HFGJDBP'][i]
  assert sorted(order)==sorted(ARMS0)
  for k in order:
   if len(sys.argv)>1 and k not in sys.argv[1]:continue
   if (BASE/(key(s,k)+'.json')).exists():continue
   train(s,k,data)
if __name__=='__main__':
 with threadpool_limits(1):main()
