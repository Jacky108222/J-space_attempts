from pathlib import Path
import sys, hashlib,zipfile,json,re
D=Path('tri_space/pulse');out=D/'evidence.zip';manifest=D/'SHA256SUMS.txt'
def sha(b):return hashlib.sha256(b).hexdigest()
def check():
 sums={n:h for h,n in (line.split('  ',1) for line in manifest.read_text(encoding='utf8').splitlines())}
 for name,h in sums.items():assert sha(Path(name).read_bytes())==h,name
 print('verified files',len(sums))
def pack():
 base='tri_self tri_self_select tri_self_eval tri_verify_math tri_tasks tri_edge tri_flex tri_flex_search tri_pair tri_large tri_train tri_core tri_cones tri_export loc_train loc_data'.split()
 files=[Path(n+'.py') for n in base]+[Path('tri_flex_cpu.c'),Path('tri_space/pulse.html')]+[f for f in Path('.').glob('tri_pulse*') if f.suffix in {'.md','.py','.html'}]
 files+=sorted(f for f in D.iterdir() if f.suffix in {'.npz','.json','.csv','.md','.png','.gif'})
 assert len(set(files))==len(files)
 assert len([f for f in files if f.suffix=='.npz'])==68
 for href in re.findall('href="([^"]+)"',Path('tri_space/pulse.html').read_text(encoding='utf8')):
  if not href.startswith(('#','https:')) and href not in ['recheck.html','pulse/evidence.zip']:assert Path('tri_space')/href in files
 manifest.write_bytes(''.join(sha(f.read_bytes())+'  '+f.as_posix()+'\n' for f in files).encode())
 files.append(manifest)
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for f in files:z.write(f)
 with zipfile.ZipFile(out) as z:
  assert z.testzip() is None
  for f in files:assert z.read(f.as_posix())==f.read_bytes()
 (D/'evidence.zip.sha256').write_bytes((sha(out.read_bytes())+'  '+out.as_posix()+'\n').encode())
 print('verified archive',out.stat().st_size)
if __name__=='__main__':
 if '--check' not in sys.argv:pack()
 check()
