"""Portable evaluation adapter using the original location-experiment metric definitions."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageFilter
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from train_abc import PilotDataset
from baseline_lib.model import Baseline
def boundary(x):
    p=np.pad(x,1,constant_values=False)
    interior=np.logical_and.reduce([p[y:y+x.shape[0],z:z+x.shape[1]] for y in range(3) for z in range(3)])
    return x & ~interior

def dilate(x):
    return np.array(Image.fromarray(x.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(5)))>0

def bf1(pred,truth):
    a,b=boundary(pred),boundary(truth)
    if not a.any() or not b.any():return float(not a.any() and not b.any())
    precision=(a&dilate(b)).sum()/a.sum()
    recall=(b&dilate(a)).sum()/b.sum()
    return float(2*precision*recall/(precision+recall)) if precision+recall else 0.

def mean_rows(rows):
    return {k:float(np.mean([r[k] for r in rows])) if rows else None for k in ['dice','iou','mae','boundary_f1_352']}


def main():
 p=argparse.ArgumentParser();p.add_argument('--test-root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--variant',choices=['A','B','C','B2','C2'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA required to match the recorded BF16 protocol')
 if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 GPU required for the recorded protocol')
 a.output.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 records=[]
 root=Path(__file__).resolve().parent
 from workflow import digest
 fingerprints={(r['dataset'],r['id']):r for r in json.loads((root/'splits/content_fingerprints.json').read_text()) if r['set']=='test'}
 for r in json.loads((root/'splits/test_reference.json').read_text()):
  image=a.test_root/r['dataset']/'images'/r['image'];mask=a.test_root/r['dataset']/'masks'/r['mask'];ref=fingerprints[r['dataset'],r['id']]
  if digest(image)!=ref['rgb_sha256'] or digest(mask,True)!=ref['binary_mask_sha256']:raise ValueError('Test content mismatch: '+r['dataset']+'/'+r['id'])
  records.append(dict(id=r['id'],dataset=r['dataset'],image=str(image),mask=str(mask)))
 model=Baseline(a.variant).cuda().eval();model.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True),strict=True)
 rows=[]
 with torch.inference_mode():
  for x,_,indices in DataLoader(PilotDataset(records),batch_size=2,shuffle=False,num_workers=0):
   with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x.cuda())[0]
   if not torch.isfinite(logits).all():raise RuntimeError('Non-finite prediction')
   for k,i in enumerate(indices.tolist()):
    r=records[i]
    with Image.open(r['mask']) as im:t=np.array(im.convert('L'))>127
    small=np.array(Image.fromarray(t.astype(np.uint8)*255).resize((352,352),Image.Resampling.NEAREST))>0
    prob=F.interpolate(logits[k:k+1].float(),size=t.shape,mode='bilinear',align_corners=False).sigmoid()[0,0].cpu().numpy();q=prob>.5;inter=(q&t).sum();union=(q|t).sum()
    rows.append(dict(dataset=r['dataset'],id=r['id'],dice=float((2*inter+1e-7)/(q.sum()+t.sum()+1e-7)),iou=float((inter+1e-7)/(union+1e-7)),mae=float(np.abs(prob-t).mean()),boundary_f1_352=bf1(logits[k,0].float().sigmoid().cpu().numpy()>.5,small)))
 (a.output/'per_image.json').write_text(json.dumps(rows,indent=2))
 summary={ds:mean_rows([r for r in rows if r['dataset']==ds]) for ds in sorted({r['dataset'] for r in rows})}
 (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
 (a.output/'protocol.json').write_text(json.dumps(dict(variant=a.variant,checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),torch=str(torch.__version__),note='CVC-300 is overlapping diagnostic data, not an independent fifth test set'),indent=2))
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
