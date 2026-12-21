"""Separate, larger confirmation corpus. New seeds. No candidate tuning."""
from tri_train import *
LSEEDS=[101,137,191]
def bigger():
 home=Path(sysconfig.get_path('stdlib'))
 train='annotationlib bdb cmd code codecs compileall configparser contextlib csv difflib dis filecmp fileinput gettext glob heapq imaplib lzma mailbox mimetypes modulefinder ntpath numbers operator optparse os pkgutil platform plistlib poplib pprint profile'.split()
 test='pdb subprocess socketserver threading types wave zipimport tempfile'.split()
 previous={q['file'] for q in json.loads((ROOT/'manifest.json').read_text())}|{q['name']+'.py' for q in json.loads((OUT/'newfiles.json').read_text())}
 assert len(set(train+test))==40 and all(k+'.py' not in previous for k in train+test)
 out=[];manifest=[]
 for split,files,n in [('train',train,4096),('test',test,8192)]:
  X=[];Y=[];U=[]
  for name in files:
   file=home/(name+'.py');text=file.read_text(encoding='utf8');i=(len(text)-n-1)//2;assert i>=0
   tok=encode(text[i:i+n+1]);x,y=features(tok)
   X.append(x);Y.append(y);U.append(tok[:-1])
   manifest.append(dict(split=split,name=name,sha=hashlib.sha256(file.read_bytes()).hexdigest(),start=i,n=n))
  out.extend([np.vstack(X),np.concatenate(Y)])
  if split=='test':out.append(np.concatenate(U))
 save('large_files',manifest)
 return out
def largefit():
 x,y,t,v,_=bigger()
 assert len(x)==131072 and len(t)==65536
 for seed,order in zip(LSEEDS,['FRS','RSF','SFR']):
  for key in order:
   path=OUT/f'wide{key}{seed}.npz'
   if path.exists():continue
   # Direct control fixed to 128 before the new data are evaluated.
   p,row,times,grid,_=fit(seed,key,x,y,128 if key=='S' else None)
   row.update(**test(p,t,v));np.savez(path,*p)
   put('large',row)
   for q in grid:put('large_search',q)
   for j,tm in enumerate(times):put('large_curve',dict(seed=seed,mode=key,ep=j+1,sec=tm))
   print('large',seed,key,row,flush=True)
def speed():
 from tri_stream import stream,calibrate,ENTRY
 x,y,t,v,c=bigger()
 for seed in LSEEDS:
  variants=[('F','F',0,0),('S','S',0,0),('R','R',0,0),('RZ','R',1,0),('linear','R',1,2),('guard','R',1,3)]
  params={m:restore2('wide'+m,seed) for m in 'FSR'}
  tic=clock();a=calibrate(params['R'],x[np.random.default_rng(seed+314).choice(len(x),256,replace=False)]);cost=clock()-tic
  ref=stream(params['R'],c,a,0,0,1,8192)[0]
  for rep in range(3):
   for j in np.random.default_rng(610+rep+seed).permutation(len(variants)):
    tag,mode,l,k=variants[j];p=params[mode]
    z,tr,r,us=stream(p,c,a,l,k,128,8192)
    if mode=='R' and k==0:assert np.array_equal(z,ref)
    acc=evaluate(z,v)
    if not k:
     orig=next(row for row in load('large') if row['mode']==mode and row['seed']==seed)
     assert abs(acc['acc']-orig['acc'])<.0002 and abs(acc['bpc']-orig['bpc'])<.0002
    put('large_time',dict(seed=seed,tag=tag,rep=rep,sec=us*len(c)*1e-6,us=us,hit=(tr[:,0]==1).mean(),fallback=(tr[:,0]==2).mean(),build=cost if k else 0,flip=(z.argmax(1)!=ref.argmax(1)).mean() if mode=='R' else 0,**acc))
   print('large stream',seed,rep,flush=True)
if __name__=='__main__':
 with threadpool_limits(1):
  if '--time' in sys.argv:speed()
  elif '--check' in sys.argv:print([q.shape for q in bigger()])
  else:largefit()
