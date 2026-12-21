"""Tabulate paired seed outcomes. No interpolation across widths."""
from vector_workflow import *
from statistics import mean
def read(key): return json.loads((OUT/(str(key)+'.json')).read_text())
def groups(seeds,prefix=''):
    a=[read(prefix+str(s))['rows'] for s in seeds]
    assert all(r.keys()==a[0].keys() for r in a)
    return {n:[r[n] for r in a] for n in sorted(a[0])}
def value(rows,key):
    if key in ('train','calls','test_us'):return median(median(r[key]) for r in rows)*(1000 if key=='train' else 1)
    if key=='bytes':return rows[0]['bytes']/1024
    if key.endswith('depth'):return mean(float(np.average(np.arange(len(r[key])),weights=r[key])) for r in rows)
    return 100*mean(r[key] for r in rows)
def ratio(a,b,key):
    return [median(x[key])/median(y[key]) for x,y in zip(a,b)]
def paired(g,base,n):
    a,b=g[base],g[n]
    diff=[round((y['test']-x['test'])*100,3) for x,y in zip(a,b)]
    times=[ratio(a,b,k) for k in ('train','test_us','calls')]
    wins=sum(all(r>1 for r in row[:3]) and row[3]>=0 for row in zip(*times,diff))
    return [base,n,*[round(median(r),3) for r in times],round(mean(diff),3),str(wins)+'/'+str(len(a))]
def mk(row):return '|'+'|'.join(map(str,row))+'|'
def build():
    mem=read('memory')
    text=['# 双向量递推实测记录','', '精度为均值。时间先取种子内重复中位数，再取种子间中位数。训练时间覆盖整条输入流；推理为微秒每张。独立调用包含 Python 接口。峰值为权重加单张调用可追踪的分配峰值，不是进程 RSS。','']
    for name,g in [('4096 张',groups(SEEDS)),('16384 张',groups(LONG)),('16384 张同宽对角复测',groups(LONG,'diag'))]:
        cols=['online','val','test','train','test_us','calls','bytes']
        diag=name.endswith('复测')
        headers=['方法','在线 %','验证 %','测试 %','训练 ms','均摊 μs','独立 μs','FP32 KiB']
        if not diag:headers+=['NPZ KiB','训练峰 KiB','推理峰 KiB','训练段','推理段']
        text+=['','## '+name,'',mk(headers),mk(['---']+['---:']*(len(headers)-1))]
        for n,rs in g.items():
            vals=[value(rs,k) for k in cols]
            if not diag:
                m=mem[n]
                vals+=[rs[0]['npz']/1024]+[(m['weight']+v)/1024 for v in m['peak']]+[value(rs,k) for k in ('train_depth','infer_depth')]
                assert all(sum(r['infer_depth'])==10000 and sum(r['train_depth'])==(4096 if len(rs)==5 else 16384) for r in rs)
            line=mk([n]+[f'{v:.3f}' for v in vals]);text.append(line)
        pairs=[]
        if diag:
            for d in ['32','64']:
                for t in ['diag1','diag3','diag8']:
                    for b in ['direct','base','gentle']:pairs.append((b+d,t+d))
        else:
            for n in g:
                if n.endswith('m') and n[:-1]+'v' in g:pairs.append((n,n[:-1]+'v'))
                for d in ['16','32','64']:
                    if n.endswith(d+'v') and not n.startswith('base'):pairs.append(('base'+d+'v',n))
                    if n.endswith(d+'pool') and not n.startswith('single'):
                        pairs.append(('single'+d+'pool',n))
        text+=['','### 按种子配对，速度比大于 1 表示新方法更快','',
             '|参照|新方法|训练倍数|均摊倍数|独立倍数|测试差 pp|三项时间均胜且测试不降|','|---|---|---:|---:|---:|---:|---:|']
        for b,t in pairs:text.append(mk(paired(g,b,t)))
        if not diag:
            text+=['','### 有限精度差异，按所有配对种子累计样本数','','|配置|同权重预测差|同权重深度差|各自训练在线预测差|各自训练测试预测差|','|---|---:|---:|---:|---:|']
            for n,rs in g.items():
                if 'compare' in rs[0]:text.append(mk([n]+[sum(r['compare'][k] for r in rs) for k in ['frozenPred','frozenDepth','onlineDifferences','trainedTestDifferences']]))
    (ROOT/'VECTOR_TABLES.md').write_text('\n'.join(text)+'\n',encoding='utf8')
if __name__=='__main__':build()
def cut_table():
    rows=read('cut')
    assert len(rows)==60
    result=['','## 只在推理中跳过后段矩阵乘法','',
            '同一推理专用内核，起始段 9 表示不切断。精度为 5 种子均值，时间为轮次再种子中位数，预测改变数为 5 组累计。','',
            '|配置|起始段|测试 %|改变数|均摊 μs|独立 μs|','|---|---:|---:|---:|---:|---:|']
    for name,k in sorted(set((r['name'],r['cut']) for r in rows)):
        g=[r for r in rows if r['name']==name and r['cut']==k]
        assert sorted(r['seed'] for r in g)==list(SEEDS)
        result.append(mk([name,k,round(mean(r['accuracy'] for r in g)*100,4),sum(r['flips'] for r in g),
                          round(median(median(r['us']) for r in g),3),round(median(median(r['single']) for r in g),3)]))
    with (ROOT/'VECTOR_TABLES.md').open('a',encoding='utf8') as f:f.write('\n'.join(result)+'\n')
if __name__=='__main__' and (OUT/'cut.json').exists():cut_table()
