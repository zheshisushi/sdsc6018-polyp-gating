"""Compare training RGB content with separately obtained source references."""
import argparse,json,zipfile,io
from pathlib import Path
import numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('--train-root',type=Path,required=True);p.add_argument('--kvasir-zip',type=Path,required=True);p.add_argument('--clinic-images',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
z=zipfile.ZipFile(a.kvasir_zip);refs={Path(n).stem:n for n in z.namelist() if '/images/' in n and not n.endswith('/')};clinic={f.stem:f for f in a.clinic_images.iterdir() if f.is_file()};rows=[]
for f in sorted((a.train_root/'images').iterdir()):
 if not f.is_file():continue
 name=f.stem;ds='ClinicDB' if name.isdigit() else 'Kvasir';ref=clinic.get(name) if name.isdigit() else (io.BytesIO(z.read(refs[name])) if name in refs else None)
 status='reference_missing'
 if ref is not None:
  with Image.open(f) as im:src=np.array(im.convert('RGB'))
  with Image.open(ref) as im:dst=np.array(im.convert('RGB'))
  status='exact_rgb_match' if np.array_equal(src,dst) else 'rgb_different'
 rows.append(dict(id=name,dataset=ds,status=status))
(a.output/'source_rgb_comparison.json').write_text(json.dumps(rows,indent=2));print({ds:sum(r['dataset']==ds and r['status']=='exact_rgb_match' for r in rows) for ds in ['Kvasir','ClinicDB']});print('RGB matching does not verify masks or patient independence.')
