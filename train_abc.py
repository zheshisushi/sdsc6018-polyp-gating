"""Five-variant training with a fixed image-level validation set.

Copy beside baseline_lib and experiment_data. Uses fresh segmentation weights,
not the debug checkpoint. Validation is image-level, not verified patient-level.
"""
import os
# Must be configured before CUDA is initialized.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def read_manifest(path):
    records=json.loads(path.read_text(encoding='utf-8'))
    if not records:
        raise ValueError('Empty manifest: '+str(path))
    for field in ('image','mask'):
        paths=[str(Path(r[field]).resolve()).casefold() for r in records]
        if len(paths)!=len(set(paths)):
            raise ValueError('Repeated '+field+' paths in '+str(path))
        for r in records:
            if not Path(r[field]).is_file():
                raise FileNotFoundError(r[field])
    return records


class PilotDataset(Dataset):
    def __init__(self,records,augment=False):
        self.records=records
        self.augment=augment
        self.mean=torch.tensor([.485,.456,.406])[:,None,None]
        self.std=torch.tensor([.229,.224,.225])[:,None,None]

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        r=self.records[index]
        with Image.open(r['image']) as im:
            image=im.convert('RGB')
        with Image.open(r['mask']) as im:
            mask=im.convert('L').point(lambda v:255 if v>127 else 0)
        if image.size!=mask.size:
            raise ValueError('Image/mask size mismatch: '+r['id'])
        image=image.resize((352,352),Image.Resampling.BILINEAR)
        mask=mask.resize((352,352),Image.Resampling.NEAREST)
        if self.augment:
            for flip in (Image.Transpose.FLIP_LEFT_RIGHT,Image.Transpose.FLIP_TOP_BOTTOM):
                if random.random()<.5:
                    image=image.transpose(flip)
                    mask=mask.transpose(flip)
        x=torch.from_numpy(np.array(image)).permute(2,0,1).float()/255
        x=(x-self.mean)/self.std
        y=torch.from_numpy((np.array(mask)>127).astype(np.float32))[None]
        return x,y,index


def preview_tile(record,pred,dice):
    with Image.open(record['image']) as im:
        rgb=np.array(im.convert('RGB'))
    with Image.open(record['mask']) as im:
        truth=(np.array(im.convert('L'))>127).astype(np.uint8)*255
    overlay=rgb.copy()
    overlay[pred]=(overlay[pred]*.6+np.array([0,255,70])*.4).astype(np.uint8)
    row=Image.new('RGB',(4*224,245),'white')
    draw=ImageDraw.Draw(row)
    draw.text((8,4),record['id']+' | val Dice '+f'{dice:.3f}',fill='black')
    for col,arr in enumerate((rgb,truth,pred.astype(np.uint8)*255,overlay)):
        im=Image.fromarray(arr).convert('RGB')
        method=Image.Resampling.NEAREST if col in (1,2) else Image.Resampling.BILINEAR
        im=ImageOps.contain(im,(216,216),method=method)
        row.paste(im,(col*224+(224-im.width)//2,25+(216-im.height)//2))
    return row


@torch.inference_mode()
def validate(model,loader,records,dtype,selected,preview_path):
    model.eval()
    per_image=[]
    tiles={}
    for x,_,indices in loader:
        with torch.autocast('cuda',dtype=dtype):
            batch_logits=model(x.cuda())[0]
        if not torch.isfinite(batch_logits).all():
            raise RuntimeError('Non-finite validation logits.')
        for k,index in enumerate(indices.tolist()):
            r=records[index]
            with Image.open(r['mask']) as im:
                truth_array=np.array(im.convert('L'))>127
            truth=torch.from_numpy(truth_array).cuda()
            # Restore logits to native annotation resolution before sigmoid.
            logits=F.interpolate(batch_logits[k:k+1].float(),size=truth.shape,
                                 mode='bilinear',align_corners=False)[0,0]
            probability=logits.sigmoid()
            pred=probability>.5
            intersection=(pred & truth).sum().float()
            total=pred.sum()+truth.sum()
            union=(pred | truth).sum()
            dice=float((2*intersection+1e-7)/(total+1e-7))
            iou=float((intersection+1e-7)/(union+1e-7))
            mae=float((probability-truth.float()).abs().mean())
            per_image.append(dict(id=r['id'],image=r['image'],dice=dice,iou=iou,mae=mae))
            if index in selected:
                tiles[index]=preview_tile(r,pred.cpu().numpy(),dice)
        if len(per_image)%100==0 or len(per_image)==len(records):
            print(f'  Validation: {len(per_image)}/{len(records)}',flush=True)
    if len(per_image)!=len(records):
        raise RuntimeError('Validation did not cover all samples.')
    canvas=Image.new('RGB',(896,50+245*len(selected)),'white')
    draw=ImageDraw.Draw(canvas)
    draw.text((8,7),'Fixed validation examples - native-resolution evaluation',fill='black')
    for col,label in enumerate(('Image','Ground truth','Prediction','Prediction overlay')):
        draw.text((col*224+8,28),label,fill='black')
    for row,index in enumerate(selected):
        canvas.paste(tiles[index],(0,50+245*row))
    canvas.save(preview_path)
    means={metric:float(np.mean([r[metric] for r in per_image])) for metric in ('dice','iou','mae')}
    return means,per_image


def save_weights(model,path):
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--variant',choices=['A','B','C','B2','C2'],required=True)
    parser.add_argument('--seed',type=int,default=6018)
    parser.add_argument('--smoke',action='store_true',help='64 train and 32 validation samples; engineering check only')
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--output-dir',type=Path,default=None)
    parser.add_argument('--backbone',type=Path,default=Path('weights/res2net50_v1b_26w_4s-3cf99910.pth'))
    args=parser.parse_args()
    root=args.project_root.resolve()
    code_root=Path(__file__).resolve().parent
    sys.path.insert(0,str(code_root))
    from baseline_lib.model import Baseline, segmentation_loss
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use the polyp environment.')
    if args.epochs<1 or args.batch_size<1:
        raise ValueError('Epochs and batch size must be positive.')
    train_path=root/'experiment_data'/'pilot_train.json'
    val_path=root/'experiment_data'/'pilot_val.json'
    train_records=read_manifest(train_path)
    val_records=read_manifest(val_path)
    if args.smoke:
        train_records=train_records[:64]
        val_records=val_records[:32]
    for field in ('image','mask'):
        train_paths={str(Path(r[field]).resolve()).casefold() for r in train_records}
        val_paths={str(Path(r[field]).resolve()).casefold() for r in val_records}
        if train_paths & val_paths:
            raise ValueError('Training/validation path overlap detected.')
    if not args.backbone.is_file():
        raise FileNotFoundError(str(args.backbone))
    output=args.output_dir or root/'runs'/(('smoke_' if args.smoke else 'location_')+args.variant+'_seed'+str(args.seed)+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    generator=torch.Generator().manual_seed(args.seed)
    train_loader=DataLoader(PilotDataset(train_records,augment=True),batch_size=args.batch_size,
                            shuffle=True,num_workers=0,drop_last=False,generator=generator)
    val_loader=DataLoader(PilotDataset(val_records),batch_size=args.batch_size,
                          shuffle=False,num_workers=0)
    # Fixed selection determined by names before seeing any predictions.
    selected=[]
    for numeric in (True,False):
        candidates=sorted([i for i,r in enumerate(val_records) if r['id'].isdigit()==numeric],
                          key=lambda i:val_records[i]['id'])
        selected.extend(candidates[:4])
    model=Baseline(args.variant)
    model.resnet.load_state_dict(torch.load(args.backbone,map_location='cpu',weights_only=True),strict=True)
    for p in model.resnet.parameters():
        p.requires_grad_(False)
    torch.manual_seed(args.seed+10000);torch.cuda.manual_seed_all(args.seed+10000)
    model.cuda()
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(trainable,lr=1e-4,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    config=dict(purpose='Engineering smoke check' if args.smoke else 'ABC comparison, image-level validation',variant=args.variant,smoke=args.smoke,gate_locations=[2] if args.variant.endswith('2') else ([2,3,4] if args.variant!='A' else []),
        model='Adapted UACANet small; matched gates: B2/C2 after context2 only; B/C after context2/3/4',
        parameter_count=sum(p.numel() for p in model.parameters()),trainable_parameter_count=sum(p.numel() for p in trainable),
        gate='B: mean abs feature; C: mean Sobel magnitude; mean normalization; 2*sigmoid(3x3 conv); identity init',
        initialization='Fresh segmentation layers; local inherited backbone, provenance not yet verified',
        deterministic_algorithms=True,cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
        cudnn_benchmark=False,cudnn_deterministic=True,tf32=False,
        seed=args.seed,epochs=args.epochs,batch_size=args.batch_size,input_size=352,
        train_count=len(train_records),val_count=len(val_records),augmentation='Paired horizontal/vertical flips p=0.5 each, training only',
        optimizer='AdamW',learning_rate=1e-4,weight_decay=1e-4,
        loss='Mean of 4 outputs: BCE plus spatial soft IoU',
        backbone_frozen=True,backbone_bn_statistics_frozen=True,head_bn_statistics_frozen=False,
        checkpoint_selection='Highest mean per-image validation Dice; ties keep earlier epoch',
        evaluation='Native-resolution logits interpolation then sigmoid; threshold >0.5; macro per-image Dice/IoU; MAE on probabilities',
        preview_ids=[val_records[i]['id'] for i in selected],
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,gpu=torch.cuda.get_device_name(0),amp_dtype=str(dtype),
        backbone=str(args.backbone),backbone_sha256=hashlib.sha256(args.backbone.read_bytes()).hexdigest(),
        train_manifest_sha256=hashlib.sha256(train_path.read_bytes()).hexdigest(),
        val_manifest_sha256=hashlib.sha256(val_path.read_bytes()).hexdigest(),
        limitations='Image-level split has near-similar cross-split candidates; not patient-independent. Official data/checkpoint provenance and test annotation conflicts unresolved.')
    code_files=[Path(__file__).resolve()]+sorted((code_root/'baseline_lib').rglob('*.py'))
    code_snapshot=output/'code_snapshot'
    code_snapshot.mkdir()
    code_hashes={}
    for f in code_files:
        relative=Path('train_abc.py') if f==Path(__file__).resolve() else f.relative_to(code_root)
        target=code_snapshot/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,target)
        code_hashes[str(relative)]=hashlib.sha256(f.read_bytes()).hexdigest()
    config['code_sha256']=code_hashes
    for p in (train_path,val_path):
        used=train_records if p==train_path else val_records
        (output/p.name).write_text(json.dumps(used,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    print('GPU:',config['gpu'],flush=True)
    print('Training:',len(train_records),'| Validation:',len(val_records),'| Epochs:',args.epochs,flush=True)
    print('Fresh initialization. No debug checkpoint or test set is used.',flush=True)
    print('Output:',output,flush=True)
    history=[];best_score=-1.;best_epoch=0;best_metrics=None
    for epoch in range(1,args.epochs+1):
        model.train();model.resnet.eval()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize();start=time.perf_counter()
        loss_sum=0.;count=0
        for step,(x,y,_) in enumerate(train_loader,1):
            x,y=x.cuda(),y.cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=dtype):
                predictions=model(x)
                loss=segmentation_loss(predictions,y)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch}, batch {step}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
            scaler.step(optimizer);scaler.update()
            loss_sum+=float(loss.detach())*len(x);count+=len(x)
            if step==1 or step%100==0 or step==len(train_loader):
                print(f'Epoch {epoch}/{args.epochs} | batch {step}/{len(train_loader)} | mean train loss {loss_sum/count:.4f}',flush=True)
        torch.cuda.synchronize();train_seconds=time.perf_counter()-start
        peak_train_alloc=torch.cuda.max_memory_allocated()/1024**3
        peak_train_reserved=torch.cuda.max_memory_reserved()/1024**3
        val_start=time.perf_counter()
        preview=output/f'val_epoch_{epoch:02d}.png'
        metrics,per_image=validate(model,val_loader,val_records,dtype,selected,preview)
        torch.cuda.synchronize();val_seconds=time.perf_counter()-val_start
        row=dict(epoch=epoch,train_loss=loss_sum/count,val_dice=metrics['dice'],
                 val_iou=metrics['iou'],val_mae=metrics['mae'],train_seconds=train_seconds,
                 validation_seconds=val_seconds,peak_training_allocated_gb=peak_train_alloc,
                 peak_training_reserved_gb=peak_train_reserved)
        history.append(row)
        (output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        (output/f'val_metrics_epoch_{epoch:02d}.json').write_text(json.dumps(per_image,ensure_ascii=False,indent=2),encoding='utf-8')
        if metrics['dice']>best_score:
            best_score=metrics['dice'];best_epoch=epoch;best_metrics=metrics
            save_weights(model,output/'best_model.pth')
            shutil.copyfile(preview,output/'val_best.png')
            shutil.copyfile(output/f'val_metrics_epoch_{epoch:02d}.json',output/'val_metrics_best.json')
        save_weights(model,output/'last_model.pth')
        summary=dict(status='in_progress',completed_epochs=epoch,best_epoch=best_epoch,
                     best_val_dice=best_score,best_val_metrics=best_metrics,
                     interpretation='Image-level PILOT validation, not independent-patient or final test performance.')
        (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(f'Epoch {epoch} done | train loss {row["train_loss"]:.4f} | val Dice {metrics["dice"]:.4f} | val IoU {metrics["iou"]:.4f} | val MAE {metrics["mae"]:.4f}',flush=True)
        print(f'  Train {train_seconds:.1f}s | validation {val_seconds:.1f}s | best epoch {best_epoch}',flush=True)
    # Verify best saved weights against the stored validation outputs and metrics.
    model.load_state_dict(torch.load(output/'best_model.pth',map_location='cpu',weights_only=True),strict=True)
    reloaded_metrics,_=validate(model,val_loader,val_records,dtype,selected,output/'val_best_reloaded.png')
    reload_difference=max(abs(reloaded_metrics[k]-best_metrics[k]) for k in best_metrics)
    if reload_difference>1e-5:
        raise RuntimeError('Best checkpoint reload metrics mismatch: '+str(reload_difference))
    summary.update(status='complete',best_checkpoint_reload_max_metric_difference=reload_difference)
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Best checkpoint reload check: PASSED',flush=True)
    print(f'Pilot complete. Best epoch: {best_epoch} | best validation Dice: {best_score:.4f}',flush=True)
    print('Open val_best.png, history.json and summary.json in:',output,flush=True)
    print('Do not compare this validation score directly with the 16-image training Dice.',flush=True)


if __name__=='__main__':
    main()
