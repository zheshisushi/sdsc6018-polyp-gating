import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--weights-root',type=Path,required=True);a=p.parse_args()
rows=json.loads((Path(__file__).parent/'trained_weights_manifest.json').read_text());bad=[]
for r in rows:
 f=a.weights_root/r['filename'];ok=f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256'];print(r['filename'],'OK' if ok else 'MISSING OR MISMATCH')
 if not ok:bad.append(r['filename'])
raise SystemExit(1 if bad else 0)
