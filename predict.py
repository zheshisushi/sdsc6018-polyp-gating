"""Regenerate selected cases and all decoder-stage outputs without retraining."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
import torch
from torch.nn import functional as F
from baseline_lib.model import Baseline
from train_abc import PilotDataset
ROOT=Path(__file__).parent
p=argparse.ArgumentParser();p.add_argument('--test-root',type=Path,required=True);p.add_argument('--weights-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise SystemExit('BF16 CUDA required for the recorded inference protocol')
torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
selection=json.loads((ROOT/'evidence/case_selection.json').read_text())['cases'];records=[]
manifest={(r['dataset'],r['id']):r for r in json.loads((ROOT/'splits/test_reference.json').read_text())}
for case in selection:
 ds,k=case['key'];r=manifest[(ds,k)];records.append(dict(id=k,image=str(a.test_root/ds/'images'/r['image']),mask=str(a.test_root/ds/'masks'/r['mask'])))
dataset=PilotDataset(records);metrics=[]
for variant in ['A','B2','C2']:
 ck=a.weights_root/f'{variant}_seed6018.pth';model=Baseline(variant).cuda().eval();model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
 expected={(r['dataset'],r['id']):r for r in json.loads((ROOT/'evidence/test_scores'/f'{variant}_seed6018.json').read_text())}
 with torch.inference_mode():
  for start in [0,2]:
   x=torch.stack([dataset[i][0] for i in range(start,start+2)]).cuda()
   with torch.autocast('cuda',dtype=torch.bfloat16):outputs=model(x)
   for j,i in enumerate(range(start,start+2)):
    r=records[i];folder=a.output/f'case_{i+1}';folder.mkdir(exist_ok=True)
    with Image.open(r['image']) as im:im.convert('RGB').save(folder/'image.png')
    with Image.open(r['mask']) as im:gt=np.array(im.convert('L'))>127
    Image.fromarray(gt.astype('uint8')*255).save(folder/'truth.png')
    for name,index in [('a5',3),('a4',2),('a3',1),('a2',0)]:
     prob=F.interpolate(outputs[index][j:j+1].float(),size=gt.shape,mode='bilinear',align_corners=False).sigmoid()[0,0].cpu().numpy();pred=prob>.5
     dice=float((2*(pred & gt).sum()+1e-7)/(pred.sum()+gt.sum()+1e-7))
     Image.fromarray(pred.astype('uint8')*255).save(folder/f'{variant}_{name}_mask.png');np.save(folder/f'{variant}_{name}_probability.npy',prob)
     row=dict(variant=variant,seed=6018,case=i+1,dataset=selection[i]['key'][0],id=r['id'],stage=name,dice=dice,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
     if name=='a2':row['difference_from_recorded']=dice-expected[tuple(selection[i]['key'])]['dice']
     metrics.append(row)
 del model;torch.cuda.empty_cache()
(a.output/'metrics.json').write_text(json.dumps(metrics,indent=2))
def panel(filename,columns):
 canvas=Image.new('RGB',(1500,1050),'white');d=ImageDraw.Draw(canvas);font=ImageFont.load_default(size=20);cw=1500//len(columns)
 for j,(label,key) in enumerate(columns):d.text((j*cw+15,8),label,fill='black',font=font)
 for i in range(4):
  folder=a.output/f'case_{i+1}'
  for j,(label,key) in enumerate(columns):
   tile=ImageOps.contain(Image.open(folder/key).convert('RGB'),(cw-10,220));canvas.paste(tile,(j*cw+(cw-tile.width)//2,45+i*250+(220-tile.height)//2))
 canvas.save(a.output/filename)
panel('cases.png',[('Image','image.png'),('Ground truth','truth.png')]+[(v,v+'_a2_mask.png') for v in ['A','B2','C2']])
panel('C2_stages.png',[('Image','image.png'),('Ground truth','truth.png')]+[(s,'C2_'+s+'_mask.png') for s in ['a5','a4','a3','a2']])
print('Saved case and stage outputs. Check metrics.json for differences; examples are purposefully selected, not representative.')
