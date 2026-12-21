"""Resume by completed paired seed. Use --fresh only to rerun owned benchmarks."""
from vector_j import *
import argparse,hashlib,sys
from statistics import median
SEEDS=(181,193,211,227,239)
LONG=(269,283,307)
CASES={}
for d in (16,32,64):
    def add(tag,k,m,neg=0,stop=0,engines=('v',)):
        for eng in engines:CASES[f'{tag}{d}{eng}']=[eng,(k,d,m,neg,stop)]
    add('base',1,0,engines=('v','pool'))
    add('single',1,0,.25,engines=('v','pool'))
    add('blend',8,1,engines=('m','v'))
    add('gentle',8,6,.25,.045,('m','v','pool'))
    add('three',3,5,.25,0,('m','v','pool'))
    if d==16:
        add('pure',8,0,engines=('m','v'))
        add('soft',8,7,.25,.045,('m','v'))
        add('full',8,6,.25,0,('m','v'))
        add('wideStep',8,2,.25,.045,('m','v'))
        add('res',4,3,engines=('m','v'))
        add('off',3,4,.25,engines=('v','pool'))
    if d==32:add('res',4,3,engines=('m','v'))
LONGSET=['base16v','single16v','gentle16m','gentle16v','gentle16pool','single16pool','three16v','three16pool',
         'base32v','single32v','single32pool','base32pool','gentle32pool','gentle32v','gentle32m','three32pool','three32v']
def config(long):
    return {n:CASES[n] for n in LONGSET} if long else CASES
def stream2(pool,seed,n):
    ids=np.random.default_rng(700+seed).permutation(len(pool[1]))[:n]
    return pool[0][ids],pool[1][ids]
def stored(seed,nm):
    with np.load(OUT/f'{seed}-{nm}.npz') as f:return tuple(f[a] for a in f.files)
def measured_depth(steps):
    return np.bincount(steps).tolist()
def warm(train):
    for name in ['gentle16v','gentle16pool','gentle16m']:
        eng,c=CASES[name];p=start(1,c,eng)
        for flag in (True,False):call(p,tuple(a[:32] for a in train),c,flag,eng)

def verify_pool(train):
    for n in ['single16pool','gentle32pool','three64pool']:
        eng,c=CASES[n];p=start(9,c,eng);r=tuple(w.copy() for w in p)
        X,Y=[a[:32] for a in train]
        a=X.reshape(-1,14,2,14,2)
        pooled=((a[:,:,0,:,0]+a[:,:,0,:,1]+a[:,:,1,:,0]+a[:,:,1,:,1])*F(.5)).reshape(len(Y),196)
        cols=np.zeros_like(X);cols[:,:196]=pooled
        pp=(np.pad(r[0],((0,588),(0,0))),*r[1:])
        assert np.array_equal(call(p,(X,Y),c,True,'pool'),call(pp,(cols,Y),c,True,'v'))
        for x,y in zip(p,pp):np.testing.assert_array_equal(x,y[:len(x)])

def run(pool,val,test,seed,long=False):
    cases=config(long)
    n=16384 if long else N
    train=stream2(pool,seed,n)
    rng=random.Random(seed)
    warm(train)
    if seed==SEEDS[0]:verify_pool(train)
    models={};rows={};online={}
    for rep in range(3):
        for name in rng.sample(list(cases),len(cases)):
            eng,c=cases[name];p=start(seed,c,eng)
            t=tick();pred,steps=call(p,train,c,True,eng);sec=tick()-t
            if rep==0:
                assert all(np.isfinite(a).all() for a in p)
                path=OUT/f'{seed}-{name}.npz'
                np.savez(path,*p)
                rows[name]=dict(train=[],test_us=[],calls=[],bytes=sum(w.nbytes for w in p),npz=path.stat().st_size,
                    hits={i:int(np.sum(pred[:i]==train[1][:i])) for i in (64,256,1024,4096,n)},
                    online=float(np.mean(pred==train[1])),train_depth=measured_depth(steps))
                models[name]=p
                online[name]=(pred,steps)
            else:assert all(np.array_equal(a,b) for a,b in zip(p,models[name]))
            rows[name]['train'].append(sec)
    # Run one complete paired evaluation, then randomized latency trials.
    single=[(test[0][j:j+1],test[1][j:j+1]) for j in range(256)]
    block=tuple(v[:2048] for v in test)
    for name,(eng,c) in cases.items():
        r=rows[name];p=models[name]
        pred,steps=call(p,test,c,False,eng)
        r['test']=float(np.mean(pred==test[1]));r['infer_depth']=measured_depth(steps)
        r['val']=float(np.mean(call(p,val,c,False,eng)[0]==val[1]))
        if eng=='v' and name[:-1]+'m' in cases:
            ref=name[:-1]+'m'
            v=call(models[ref],test,c,False,'v')
            z=call(models[ref],test,c,False,'m')
            disagree=np.flatnonzero(online[ref][0]!=online[name][0])
            r['compare']=dict(frozenPred=int(np.sum(v[0]!=z[0])),frozenDepth=int(np.sum(v[1]!=z[1])),
                firstOnlineDifference=int(disagree[0]+1) if len(disagree) else None,
                onlineDifferences=len(disagree),trainedTestDifferences=int(np.sum(z[0]!=pred)))
    for rep in range(5):
        for name in rng.sample(list(cases),len(cases)):
            eng,c=cases[name];p=models[name]
            t=tick();call(p,block,c,False,eng)
            rows[name]['test_us'].append((tick()-t)*1e6/2048)
            t=tick()
            for item in single:call(p,item,c,False,eng)
            rows[name]['calls'].append((tick()-t)*1e6/len(single))
    obj=dict(seed=seed,n=n,rows=rows)
    save(str(seed),obj)
    print('done',seed,n,len(rows),'cases',flush=True)
    for name in ('base16v','gentle16m','gentle16v','three16v','base32v','gentle32m','gentle32v','gentle32pool','single32pool'):
        r=rows[name];print(name,round(median(r['train'])*1000,2),round(median(r['test_us']),2),round(r['test']*100,2),flush=True)
if __name__=='__main__':
    flags=argparse.ArgumentParser()
    flags.add_argument('--fresh',action='store_true')
    args=flags.parse_args()
    checks()
    pool,val,test=sets()
    for seed in SEEDS+LONG:
        file=OUT/f'{seed}.json'
        if not args.fresh and file.exists():
            obj=json.loads(file.read_text())
            if set(obj['rows'])==set(config(seed in LONG)) and all((OUT/f'{seed}-{n}.npz').exists() for n in obj['rows']):
                print('verified checkpoint present',seed);continue
        run(pool,val,test,seed,seed in LONG)
