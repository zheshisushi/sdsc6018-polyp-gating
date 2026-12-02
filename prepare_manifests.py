"""Bind exact original split filenames to a data root without reshuffling."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--train-root',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parent;out=root/'experiment_data';prepared={}
for name in ['pilot_train','pilot_val']:
 target=out/f'{name}.json'
 if target.exists():raise FileExistsError(str(target)+' already exists; not overwriting')
 rows=json.loads((root/'splits'/f'{name}.json').read_text())
 for r in rows:
  for field,folder in [('image','images'),('mask','masks')]:
   path=(a.train_root/folder/r[field]).resolve()
   if not path.is_file():raise FileNotFoundError(path)
   r[field]=str(path)
 prepared[name]=rows
assert len(prepared['pilot_train'])==1160 and len(prepared['pilot_val'])==290
assert not ({r['id'] for r in prepared['pilot_train']}&{r['id'] for r in prepared['pilot_val']})
out.mkdir(exist_ok=True)
for name,rows in prepared.items():(out/f'{name}.json').write_text(json.dumps(rows,indent=2));print(name,len(rows))
