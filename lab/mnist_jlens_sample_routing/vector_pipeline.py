"""Local sequential workflow. Re-running resumes after complete benchmark seeds."""
from pathlib import Path
import subprocess,sys,hashlib,json
HERE=Path(__file__).resolve().parent
out=HERE/'vector_runs'
out.mkdir(exist_ok=True)
stages=['vector_workflow','vector_diag','vector_audit','vector_intervene','vector_cut','vector_summary','vector_figures']
sources=['vector_j','adaptive','adaptive_probe','chain','segment_j']+stages
fingerprint={s:hashlib.sha256((HERE/(s+'.py')).read_bytes()).hexdigest() for s in sources}
manifest=out/'pipeline_manifest.json'
if manifest.exists():
    old=json.loads(manifest.read_text())['sources']
    for s in ['vector_j','adaptive','chain','segment_j','vector_workflow','vector_diag']:
        if old[s]!=fingerprint[s]:
            raise RuntimeError('Benchmark source changed. Archive vector_runs before resuming: '+s)
report_only='--report-only' in sys.argv
if report_only:
    for path,length in [('layers',150),('intervention',280),('cut',60),('memory',50)]:
        assert len(json.loads((out/(path+'.json')).read_text()))==length
    stages=['vector_summary','vector_figures']
for i,s in enumerate(stages):
    print(f'[{i+1}/{len(stages)}] {s}',flush=True)
    manifest.write_text(json.dumps(dict(sources=fingerprint,stage=s,complete=False,report_only=report_only),indent=1))
    subprocess.run([sys.executable,'-B','-u',s+'.py'],cwd=HERE,check=True)
manifest.write_text(json.dumps(dict(sources=fingerprint,stage='finished',complete=True,report_only=report_only),indent=1))
print('All stages completed.')


