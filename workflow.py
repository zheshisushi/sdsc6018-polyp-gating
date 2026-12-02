"""CPU-only evidence reproduction, data verification and report plots."""
from pathlib import Path
import argparse,json,hashlib,statistics,csv
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def digest(path,mask=False):
 with Image.open(path) as im:a=np.array(im.convert('L' if mask else 'RGB'))
 if mask:a=(a>127).astype(np.uint8)
 return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
def stats(x):return dict(mean=statistics.mean(x),sample_sd=statistics.stdev(x) if len(x)>1 else None,n=len(x))
def summarize(out):
 scores={f.stem:load(f) for f in (ROOT/'evidence/test_scores').glob('*.json')};rows=[]
 for ds in ['Kvasir','CVC-ClinicDB','CVC-ColonDB','ETIS-LaribPolypDB','CVC-300']:
  for v in ['A','B','C','B2','C2']:
   row=dict(dataset=ds,variant=v,diagnostic_only=ds=='CVC-300')
   for metric in ['dice','iou','mae','boundary_f1_352']:
    means=[statistics.mean(r[metric] for r in scores[f'{v}_seed{s}'] if r['dataset']==ds) for s in [6018,6019,6020]]
    row[metric]=stats(means)
   rows.append(row)
 save(out/'test_aggregate.json',rows)
 with (out/'test_aggregate.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['dataset','variant','metric','mean_percent','sample_sd_percent','diagnostic_only'])
  for r in rows:
   for m in ['dice','iou','mae','boundary_f1_352']:w.writerow([r['dataset'],r['variant'],m,100*r[m]['mean'],100*r[m]['sample_sd'],r['diagnostic_only']])
 allrows=load(ROOT/'evidence/etis_per_image.json');runs=[]
 for v in ['A','C2']:
  for s in [6018,6019,6020]:
   rr=[r for r in allrows if r['variant']==v and r['seed']==s]
   assert len(rr)==196
   runs.append(dict(variant=v,seed=s,dice=statistics.mean(r['dice'] for r in rr),recall=statistics.mean(r['recall'] for r in rr),empty=sum(r['empty'] for r in rr),empty_rate=statistics.mean(r['empty'] for r in rr)))
 c=[r for r in allrows if r['variant']=='C2'];bins={}
 for label,low,high in [('at_most_1pct',-1,.01),('1_to_5pct',.01,.05),('5_to_20pct',.05,.2),('over_20pct',.2,1)]:
  rr=[r for r in c if low<r['area_fraction']<=high];bins[label]=dict(image_seed_observations=len(rr),mean_dice=statistics.mean(r['dice'] for r in rr) if rr else None)
 geom=load(ROOT/'evidence/dataset_geometry.json');sizes={k:dict(count=len(v),at_most_1pct=sum(r['area_fraction']<=.01 for r in v)) for k,v in geom.items()}
 save(out/'etis_analysis.json',dict(runs=runs,by_model={v:{m:stats([r[m] for r in runs if r['variant']==v]) for m in ['dice','recall','empty_rate']} for v in ['A','C2']},near_zero_dice=sum(r['dice']<=.1 for r in c),near_zero_with_low_recall=sum(r['dice']<=.1 and r['recall']<=.1 for r in c),empty_in_all_seeds=sorted(set.intersection(*[{r['id'] for r in c if r['seed']==s and r['empty']} for s in [6018,6019,6020]])),size_bins=bins,geometry=sizes,note='588 repeated image-seed observations are not 588 independent images; associations are not causal effects.'))
 # Ranked low-score IDs for all five models, keeping the original three seeds.
 rankings=[]
 for v in ['A','B','C','B2','C2']:
  ids=sorted({r['id'] for r in scores[v+'_seed6018'] if r['dataset']=='ETIS-LaribPolypDB'})
  for image_id in ids:
   values=[next(r['dice'] for r in scores[f'{v}_seed{s}'] if r['dataset']=='ETIS-LaribPolypDB' and r['id']==image_id) for s in [6018,6019,6020]]
   rankings.append(dict(variant=v,id=image_id,mean_dice=statistics.mean(values),seed_dice=values))
 save(out/'etis_ranked_images.json',sorted(rankings,key=lambda r:(r['variant'],r['mean_dice'])))
def audit(args,out):
 expected=load(ROOT/'splits/content_fingerprints.json');issues=[];actual=[]
 for r in expected:
  base=args.train_root if r['set']=='pool' else args.test_root/r['dataset']
  image=base/'images'/r['image'];mask=base/'masks'/r['mask']
  if not image.is_file() or not mask.is_file():issues.append(dict(id=r['id'],dataset=r['dataset'],error='missing image or mask'));continue
  ih,mh=digest(image),digest(mask,True)
  if ih!=r['rgb_sha256'] or mh!=r['binary_mask_sha256']:issues.append(dict(id=r['id'],dataset=r['dataset'],rgb_matches=ih==r['rgb_sha256'],mask_matches=mh==r['binary_mask_sha256']))
  actual.append(dict(r,rgb_sha256=ih,binary_mask_sha256=mh))
 pool={r['rgb_sha256'] for r in actual if r['set']=='pool'};test={r['rgb_sha256'] for r in actual if r['set']=='test'}
 c300={r['rgb_sha256'] for r in actual if r['dataset']=='CVC-300'};colon={r['rgb_sha256'] for r in actual if r['dataset']=='CVC-ColonDB'}
 save(out/'data_audit.json',dict(checked=len(actual),expected=len(expected),issues=issues,pool_test_exact_rgb_overlap=len(pool&test),cvc300_colondb_overlapping_records=sum(r['dataset']=='CVC-300' and r['rgb_sha256'] in colon for r in actual),cvc300_colondb_unique_overlapping_rgb=len(c300&colon),note='Decoded RGB and binary masks, not file compression bytes; does not establish patient independence. Historical near-similarity screening is in evidence/split_similarity_audit.json.'))
 if issues:raise SystemExit('Dataset differs from recorded experiment; see data_audit.json. Do not silently treat it as identical.')
def plot(out):
 from PIL import ImageDraw,ImageFont
 font=lambda n:ImageFont.load_default(size=n)
 im=Image.new('RGB',(1800,640),'white');d=ImageDraw.Draw(im)
 for panel in range(2):
  x0=90+panel*900;y0=70;w=740;hh=450;lo=45 if panel==0 else 84;hi=92 if panel==0 else 89.5;start=1 if panel==0 else 20
  def curve(points,fill,width):
   # Clip each segment to the displayed y range without creating a false plateau.
   for (xa,ya),(xb,yb) in zip(points,points[1:]):
    dy=yb-ya;t0,t1=0.,1.
    if dy==0:
     if not y0<=ya<=y0+hh:continue
    else:
     aa=(y0-ya)/dy;bb=(y0+hh-ya)/dy;t0=max(0.,min(aa,bb));t1=min(1.,max(aa,bb))
     if t0>t1:continue
    d.line((xa+(xb-xa)*t0,ya+dy*t0,xa+(xb-xa)*t1,ya+dy*t1),fill=fill,width=width)
  xx=lambda ep:x0+(ep-start)/(60-start)*w
  yy=lambda val:y0+hh-(val-lo)/(hi-lo)*hh
  d.text((x0,10),['Per-epoch validation Dice (%)','Best-so-far validation Dice (%)'][panel],font=font(25),fill='black')
  for val in ([50,60,70,80,90] if panel==0 else [84,85,86,87,88,89]):
   y=yy(val);d.line((x0,y,x0+w,y),fill='#dbe1e6',width=2);d.text((x0-50,y-13),str(val),font=font(22),fill='black')
  for ep in ([1,10,20,30,40,50,60] if panel==0 else [20,30,40,50,60]):d.text((xx(ep)-14,y0+hh+10),str(ep),font=font(22),fill='black')
  d.line((x0,y0,x0,y0+hh,x0+w,y0+hh),fill='black',width=2);d.line((xx(30),y0,xx(30),y0+hh),fill='#9ca9b5',width=2)
  for vi,(v,col) in enumerate(zip('ABC',['#243746','#d18316','#00889a'])):
   vals=np.array([[z['val_dice']*100 for z in load(ROOT/'results'/f'{v}_seed{seed}_history.json')] for seed in [6018,6019,6020]])
   if panel:vals=np.maximum.accumulate(vals,axis=1)
   for row in vals:
    points=[(xx(ep),yy(row[ep-1])) for ep in range(start,61)]
    curve(points,fill=tuple((int(col[k:k+2],16)+510)//3 for k in [1,3,5]),width=2)
   curve([(xx(ep),yy(vals.mean(0)[ep-1])) for ep in range(start,61)],fill=col,width=5)
   d.line((x0+vi*130,600,x0+vi*130+45,600),fill=col,width=5);d.text((x0+vi*130+55,580),v,font=font(26),fill='black')
  d.text((x0+560,580),'Epoch',font=font(25),fill='black')
 im.save(out/'training_budget.png')
 geom=load(ROOT/'evidence/dataset_geometry.json');im=Image.new('RGB',(1000,650),'white');d=ImageDraw.Draw(im)
 d.text((70,25),'Very small targets: mask area / image area <= 1%',font=font(28),fill='black')
 for y in [0,10,20,30,40]:
  yy=540-y*10;d.line((100,yy,930,yy),fill='#dbe1e6',width=2);d.text((45,yy-12),str(y)+'%',font=font(22),fill='black')
 for i,(name,rows) in enumerate(geom.items()):
  n=sum(r['area_fraction']<=.01 for r in rows);v=100*n/len(rows);x=180+i*260;top=540-v*10
  d.rectangle((x,top,x+120,540),fill='#c97c40' if name=='ETIS' else '#708a9d');d.text((x,top-52),f'{v:.2f}%',font=font(24),fill='black');d.text((x,top-27),f'{n}/{len(rows)}',font=font(22),fill='black');d.text((x,558),name,font=font(25),fill='black')
 d.text((75,610),'Apparent image area, not clinical size; association is not causation.',font=font(22),fill='black');im.save(out/'small_target_distribution.png')
def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['summarize','audit','plot']);p.add_argument('--output',type=Path,required=True);p.add_argument('--train-root',type=Path);p.add_argument('--test-root',type=Path);a=p.parse_args()
 if a.command=='audit' and (a.train_root is None or a.test_root is None):p.error('audit requires --train-root and --test-root')
 a.output.mkdir(parents=True,exist_ok=False)
 if a.command=='summarize':summarize(a.output)
 elif a.command=='audit':audit(a,a.output)
 else:plot(a.output)
 print('Saved',a.output)
if __name__=='__main__':main()
