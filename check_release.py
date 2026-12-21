"""Check the local release using only Python's standard library."""
import hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
def check():
 files=(root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
 failed=[]
 for row in files:
  h,n=row.split('  ',1)
  p=root/n
  if not p.resolve().is_relative_to(root) or not p.is_file():failed.append(n);continue
  with p.open('rb') as fh:
   if hashlib.file_digest(fh,'sha256').hexdigest()!=h:failed.append(n)
 if failed:raise SystemExit('Changed or missing: '+str(failed))
 print('Verified',len(files),'files in',root)
if __name__=='__main__':check()
