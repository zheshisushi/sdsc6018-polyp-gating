"""Fetch the author-hosted backbone and verify the full experiment hash."""
import argparse,hashlib,urllib.request
from pathlib import Path
URL='https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/res2net50_v1b_26w_4s-3cf99910.pth'
SHA='3cf99910a0f1a4c9c43e707958179bf928b9cc81ed9297dc960fe07d1c46139c'
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('weights/res2net50_v1b_26w_4s-3cf99910.pth'));a=p.parse_args()
if a.output.exists():
 if hashlib.sha256(a.output.read_bytes()).hexdigest()!=SHA:raise SystemExit('Existing file hash mismatch; not overwriting')
 print('Already present and verified');raise SystemExit(0)
a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.download')
with urllib.request.urlopen(URL,timeout=60) as r,tmp.open('xb') as w:
 while True:
  b=r.read(1024*1024)
  if not b:break
  w.write(b)
if hashlib.sha256(tmp.read_bytes()).hexdigest()!=SHA:raise SystemExit('Download hash mismatch; retained .download for inspection')
tmp.rename(a.output);print('Downloaded and verified',a.output)
