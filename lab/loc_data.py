from pathlib import Path
import sysconfig,hashlib,json
import numpy as np
from scipy.signal import lfilter
ROOT=Path('local_space')
C=48
chars='abcdefghijklmnopqrstuvwxyz0 '+chr(10)+'''()[]{}.+-*/=,:_#'"@'''
assert len(chars)==48,len(chars)
def encode(text):
 lut={s:i for i,s in enumerate(chars)}
 def one(c):return 26 if c.isdigit() else lut.get(c.lower(),47)
 return np.fromiter((one(c) for c in text),dtype=np.int32)
def features(ids):
 # At t, only consume ids[0:t+1], to predict ids[t+1].
 o=np.eye(C,dtype='f')[ids[:-1]]
 lag=[np.pad(o,((i,0),(0,0)))[:len(o)] for i in range(4)]
 hist=[lfilter([a],[1,a-1],o,axis=0).astype('f') for a in (.125,.005)]
 return np.hstack(lag+hist),ids[1:]
def build():
 home=Path(sysconfig.get_path('stdlib'))
 test=['calendar','fractions','textwrap','selectors']
 train=['argparse','enum','ipaddress','pickle','socket','dataclasses','ast','datetime','doctest','ftplib','gzip','inspect','copy','functools','shutil','traceback','zipfile','pathlib','random','tokenize','typing','platform','tarfile','threading']
 train=[n for n in train if (home/(n+'.py')).is_file() and (home/(n+'.py')).stat().st_size>5000][:16]
 assert len(train)==16 and not set(test)&set(train)
 manifest=[];arr={}
 for key,fls,n in [('train',train,2048),('test',test,4096)]:
  xx=[];yy=[];tt=[]
  for name in fls:
   p=home/(name+'.py');s=p.read_text(encoding='utf8')
   # Fixed, contiguous middle portion. No information passes between files.
   start=(len(s)-n-1)//2;assert start>=0
   row=s[start:start+n+1];ids=encode(row);x,y=features(ids);xx.append(x);yy.append(y);tt.append(ids[:-1])
   manifest.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),split=key,start=start,N=n))
  arr[key+'X']=np.vstack(xx);arr[key+'y']=np.concatenate(yy);arr[key+'ids']=np.concatenate(tt)
 np.savez(ROOT/'context.npz',**arr)
 (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2))
 print(len(arr['trainy']),len(arr['testy']),repr(chars),train)
def read():
 with np.load(ROOT/'context.npz') as o:return [o[k] for k in ['trainX','trainy','testX','testy','testids']]
if __name__=='__main__':build()
