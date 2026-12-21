from tri_pulse_eval import *
def only(a,**where):return [r for r in a if all(r[k]==v for k,v in where.items())]
def pick(a,**where):
 r=only(a,**where);assert len(r)==1
 return r[0]
def mean(a,col):return st.mean(r[col] for r in a)
def means(a):return {k:mean(a,k) for k,v in a[0].items() if isinstance(v,(float,int))}
def process():
 sc=data('scores');cu=data('curve');dele=data('deletion');freq=data('frequency');ca=data('causal')
 assert len(sc)==56 and len(ca)==168 and len(data('clock'))==896
 def group(rows):
  agg={k:means(only(rows,k=k)) for k in arms}
  for k,v in agg.items():
   v['passF']=v['acc']>=agg['F']['acc']-.01 and v['joint']>=agg['F']['joint']-.02 and v['us']<=.2*agg['F']['us']
   v['passT']=v['acc']>=agg['T']['acc']-.01 and v['joint']>=agg['T']['joint']-.02 and v['us']<=.2*agg['T']['us']
  return agg
 groups={str(s):group(only(sc,seed=s)) for s in seeds};groups['avg']=group(sc)
 curve={k:[means(only(cu,k=k,tag=t)) for t in ['e1',('e1' if k in 'FTC' else 'post'),'e2','e3','e4','e5','e6']] for k in arms}
 fst={s:dict(widths=read(s,'G')['widths'],slots=read(s,'G')['choice']['chosen_by_slot'],**read(s,'H')['replay']) for s in seeds}
 caavg={k:[means(only(ca,k=k,layer=i)) for i in range(7)] for k in 'FCPGSH'}
 de={}
 for k in 'PNR':
  contrasts=[]
  for s in seeds:
   for j in range(1,7):
    a,b=[pick(dele,vs=k,k=v,seed=s,layer=j) for v in ['G',k]]
    assert a['n']==b['n']
    contrasts.append(dict(seed=s,layer=j,n=a['n'],lowG=a['rare'],lowV=b['rare'],gapG=a['err'],gapV=b['err'],err=a['err']-b['err'],loss=a['loss']-b['loss']))
  de[k]=dict(contrasts=contrasts,avg=means(contrasts),loss=sum(r['loss']>1.e-9 for r in contrasts),err=sum(r['err']>1.e-9 for r in contrasts),zero=sum(r['n']==0 for r in contrasts))
 f={k:dict(mean=mean(only(freq,k=k),'freq'),rare=sum(r['rare'] for r in only(freq,k=k)),n=sum(r['n'] for r in only(freq,k=k))) for k in 'JNPRG'}
 d=dict(group=groups,curve=curve,selection=fst,causal=caavg,drop=de,frequency=f,seeds=seeds,examples=json.loads((D/'examples.json').read_text()),units=json.loads((D/'units.json').read_text()))
 print('model train sel replay acc joint us ratio skip_us active winsF winsT')
 for k,t in groups['avg'].items():
  print(k,*[round(t[c],4) for c in 'sec sel replay_sec acc joint us'.split()],round(t['us']/groups['avg']['F']['us'],4),round(t['skip_us'],4),round(t['active'],2),*[int(sum(groups[str(s)][k]['pass'+v] for s in seeds)) for v in 'FT'])
 print('drop',[(k,v['err'],v['loss'],v['avg']['err']) for k,v in de.items()]);print('freq',f)
 print('H',[(t['layer'],*[round(t[v],3) for v in 'energy swap project rest random whole'.split()]) for t in caavg['H']])
 for s in seeds:print(s,fst[s]['group'],list(d['examples'][str(s)]))
 if (D/'follow_causal.csv').exists():
  news=data('follow_scores');later=data('follow_causal')
  assert len(news)==12 and len(later)==14
  d['follow']={str(s):{k:pick(news,k=k,seed=s) for k in 'FCUHKV'} for s in [821,887]}
  d['followC']={str(s):[pick(later,seed=s,layer=i) for i in range(7)] for s in [821,887]}
 if (D/'evolution.csv').exists():
  e=data('evolution')
  assert len(e)==294
  d['evolution']={str(s):[[pick(e,seed=s,tag=t,layer=j) for j in range(7)] for t in ['e1','post','e2','e3','e4','e5','e6']] for s in seeds+[821,887]}
 store(D/'summary.json',d)
 source=Path('tri_pulse_view.html')
 if source.exists():(D.parent/'pulse.html').write_text(source.read_text(encoding='utf-8-sig').replace('__DATA__',json.dumps(d,ensure_ascii=False,allow_nan=False)),encoding='utf8')
if __name__=='__main__':process()
