"""Independent data enumeration and FP64 forward without training or C code."""
import tri_verify_math as m
from pathlib import Path
import statistics as st,json,numpy as np
from threadpoolctl import threadpool_limits
D=Path('tri_space/pulse')
m.S=[401,443,487,541,613,659,701,761]
original_split=m.subsets
def split(s):
 if m.S.index(s)!=9:return original_split(s)
 keys=[i*100+j for i in range(100) for j in range(i,100)]
 folds=np.random.default_rng(312811).permutation(keys).reshape(10,505)
 val=set(folds[0]);test=set(folds[-1])
 return set(keys)-val-test,val,test
m.subsets=split
def check(extended=False):
 stem='follow_' if extended else ''
 rows=m.read(D/(stem+'scores.csv'));ts=m.read(D/(stem+'clock.csv'))
 assert len(rows)==(12 if extended else 56) and len(ts)==len(rows)*16
 checked=[]
 for s in (m.S[8:] if extended else m.S[4:8]):
  test=m.subsets(s)[2];x=m.sample(s,2);xt=m.stress(test);y=m.answer(x);yt=m.answer(xt)
  assert (yt[:,0]==yt[:,1]).all() and ((yt[:,1]+1)%10==yt[:,2]).all()
  for r in rows:
   if int(r['seed'])!=s:continue
   k=r['k'];t=[a for a in ts if int(a['seed'])==s and a['k']==k]
   assert len(t)==16
   for key,v in [('us',0),('skip_us',1)]:
    sliced=[a for a in t if int(a['skip'])==v]
    assert sorted(int(a['rep']) for a in sliced)==list(range(8))
    assert st.median(float(a['us']) for a in sliced)==float(r[key])
   with np.load(D/f'{s}_{k}.npz') as f:
    w=[f['e6_'+str(j)].astype(float) for j in range(22)]
   assert sum(a.size for a in w)==int(r['params'])
   a=m.pred(w,x);v=m.pred(w,xt.reshape(-1,2)).reshape(yt.shape)
   assert len(v)==int(r['n'])
   checked.append(dict(seed=s,k=k,acc_diff=(a==y).mean()-float(r['acc']),joint_diff=(v==yt).all(1).mean()-float(r['joint'])))
  print('cross-check',s,flush=True)
 m.O=D;m.write(stem+'check',checked)
 print('maximum differences',max(abs(r['acc_diff']) for r in checked),max(abs(r['joint_diff']) for r in checked))
if __name__=='__main__':
 import sys
 m.S+=[821,887]
 with threadpool_limits(1):check('--follow' in sys.argv)
