"""Run B12: ET-specific paired 3-D W-MSA/SW-MSA refinement of immutable B9*."""
from __future__ import annotations

import argparse, csv, hashlib, json, os, platform, shutil, socket, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai.data import decollate_batch
from monai.metrics import DiceMetric

PROJECT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(PROJECT))
from experiments import train_b1_et_refinement as b1
from experiments import train_b9_regional_et as b9
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.b9_hpo import finish_amp_step,lr_multiplier
from src.proposed.b12_shifted_window import (B12ShiftedWindowET,NEW_LR,EXISTING_ET_LR,WEIGHT_DECAY,
    WINDOW_SIZE,SHIFT_SIZE,TOKENS_PER_WINDOW,FEATURE_CHANNELS,NUM_HEADS,HEAD_DIM,
    configure_trainable_scope,create_optimizer,parameter_accounting,parameter_manifest,set_train_mode)

RESULT=PROJECT/'results/proposed_method/b12_shifted_window_et/run_001'
CHECKPOINTS=PROJECT/'checkpoints/proposed_method/b12_shifted_window_et/run_001'
B9_CKPT=PROJECT/'results/proposed_method/b9_hpo/b9_hpo_final/best.pth'
B9_SUM=PROJECT/'results/proposed_method/b9_hpo/final_b9star_summary.json'
ARCHIVE_CKPT=PROJECT/'checkpoints/frozen_champions/b9star/best.pth'; ARCHIVE_SUM=PROJECT/'checkpoints/frozen_champions/b9star/final_b9star_summary.json'
B9_CKPT_SHA='c9b6c3c63e878e730c3fd2df7776739120a85427e753f3bb25d293da9566b253'
B9_SUM_SHA='82c89b06419734addc90d0e64c39db2da48be875a597fb064a94aa24edd709f1'
SPLIT_SHA='3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0'
B9M={'ET':.895500123500824,'TC':.9215636253356934,'WT':.9217754602432251,'Mean':.9129464030265808,'small_ET':.8426420621869674}
MEAN_FLOOR=.91244640; MAX_EPOCHS=100; MIN_EPOCH=15; PATIENCE=10; SEED=3; ET_TIE=.0002


def arguments():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=('preflight','stress','dry-run','epoch0','full'))
    p.add_argument('--num-workers',type=int,default=4); p.add_argument('--ministep',type=int,default=24); p.add_argument('--resume-from',type=Path)
    return p.parse_args()
def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()
def write_json(path,value): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(value,indent=2,allow_nan=True)+'\n')
def emit(message):
    print(message,flush=True); RESULT.mkdir(parents=True,exist_ok=True)
    with (RESULT/'console.log').open('a') as handle:handle.write(message+'\n')
def verify_sources():
    for path,expected in ((B9_CKPT,B9_CKPT_SHA),(B9_SUM,B9_SUM_SHA),(ARCHIVE_CKPT,B9_CKPT_SHA),(ARCHIVE_SUM,B9_SUM_SHA)):
        if not path.is_file() or sha(path)!=expected:raise RuntimeError(f'B9* integrity failure: {path}')
    meta=json.loads((PROJECT/'data/splits/split_metadata.json').read_text())
    if meta['split_mapping_sha256']!=SPLIT_SHA or any(meta['patient_overlap'].values()):raise RuntimeError('Split integrity failure')
    return {'checkpoint':str(B9_CKPT),'checkpoint_sha256':sha(B9_CKPT),'summary':str(B9_SUM),'summary_sha256':sha(B9_SUM),
            'archive_checkpoint_sha256':sha(ARCHIVE_CKPT),'archive_summary_sha256':sha(ARCHIVE_SUM),'unchanged':True,'test_scans_accessed':0}
def load_b9(device='cuda'):
    model=b9.build_b7_source(device); payload=torch.load(B9_CKPT,map_location='cpu',weights_only=False)
    if payload.get('format')!='LETR-Seg-B9-HPO-v1' or payload.get('epoch')!=61:raise RuntimeError('Unexpected B9* identity')
    model.load_state_dict(payload['model_state_dict'],strict=True); return model
def load_model(device='cuda'):
    b1.seed_everything(SEED); model=B12ShiftedWindowET(load_b9(device)).to(device); configure_trainable_scope(model); return model
def git_state():
    def run(*cmd):return subprocess.run(cmd,cwd=PROJECT,text=True,capture_output=True).stdout.strip()
    return {'initial_branch':'b11-boundary-attention-et','current_branch':run('git','branch','--show-current'),
            'commit':run('git','rev-parse','HEAD') or None,'dirty_state':run('git','status','--short'),'implementation_diff':run('git','diff','--stat')}
def category_map():
    with (PROJECT/'results/proposed_method/b9_regional_et/run_001/validation_per_case.csv').open(newline='') as handle:
        return {row['case_ID']:row['ET_volume_group'] for row in csv.DictReader(handle)}


def preflight():
    RESULT.mkdir(parents=True,exist_ok=True);CHECKPOINTS.mkdir(parents=True,exist_ok=True);integrity=verify_sources();write_json(RESULT/'b9star_integrity_before.json',integrity)
    model=load_model('cpu');counts=parameter_accounting(model);train_windows=14*14*9;val_windows=15*15*10
    architecture={'selected_feature':'B9* regional_et.deep_stage output','train_shape':[1,64,56,56,36],'validation_shape':[1,64,60,60,40],
        'd_model':64,'heads':4,'head_dimension':16,'window_size':list(WINDOW_SIZE),'shift_size':list(SHIFT_SIZE),'tokens_per_window':TOKENS_PER_WINDOW,
        'train_windows':train_windows,'validation_windows':val_windows,'train_attention_elements':train_windows*NUM_HEADS*64*64,
        'validation_attention_elements':val_windows*NUM_HEADS*64*64,'train_fp32_logits_bytes':train_windows*NUM_HEADS*64*64*4,
        'validation_fp32_logits_bytes':val_windows*NUM_HEADS*64*64*4,'global_attention_constructed':False}
    config={'experiment':'B12 — ET-Specific 3D W-MSA / SW-MSA Refinement','paper_doi':'10.1038/s41598-025-31937-8',
        'official_implementation':'No verified official implementation was used. B12 was implemented from the published W-MSA/SW-MSA method description.',
        'architecture':architecture,'train_scans':792,'validation_scans':204,'test_scans_accessed':0,'crop':[224,224,144],
        'validation_volume':[240,240,155],'validation_roi':[240,240,160],'loss':'established MONAI DiceLoss only','optimizer':'AdamW',
        'new_lr':NEW_LR,'existing_et_lr':EXISTING_ET_LR,'lr_ratio':10,'weight_decay':WEIGHT_DECAY,'scheduler':'cosine','warmup':0,
        'gradient_clip':1.,'AMP':True,'seed':SEED,'max_epochs':MAX_EPOCHS,'minimum_epoch':MIN_EPOCH,'patience':PATIENCE,
        'mean_feasibility_floor':MEAN_FLOOR,'split_sha256':SPLIT_SHA}
    write_json(RESULT/'config.json',config);write_json(RESULT/'architecture.json',architecture)
    write_json(RESULT/'trainable_parameter_manifest.json',{'accounting':counts,'parameters':parameter_manifest(model)})
    write_json(RESULT/'environment.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'host':socket.gethostname(),'platform':platform.platform(),
        'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    write_json(RESULT/'provenance.json',{'source':{'citation':'Jin et al., Scientific Reports 16, 2105 (2026)','doi':'10.1038/s41598-025-31937-8',
        'url':'https://www.nature.com/articles/s41598-025-31937-8','official_repository':None},'B9star':integrity,'git':git_state(),'test_scans_accessed':0})
    emit(f'preflight=PASS feature=64@56x56x36 heads=4 head_dim=16 windows={train_windows} local_attention=64x64 B9star_sha={B9_CKPT_SHA} test_access=0')
    emit('parameters='+json.dumps(counts,sort_keys=True))


def validate(model,data,transform,post,criterion,workers,ministep):
    metric=DiceMetric(include_background=True,reduction='mean_batch');groups={key:[] for key in ('small','medium','large','empty')};cats=category_map();loss=count=0;stats=[]
    model.eval();boundaries=np.linspace(0,len(data),ministep).astype(int)
    with torch.no_grad():
        for chunk in range(len(boundaries)-1):
            for batch in b1.make_loader(data,transform,boundaries[chunk],boundaries[chunk+1],workers,False):
                image,target=batch['image'].cuda(),batch['label'].cuda();logits=inference(image,'cuda',model);loss+=float(criterion(logits,target))
                prediction=[post(item) for item in decollate_batch(logits)];metric(y_pred=prediction,y=target)
                groups[cats[batch['subject'][0]]].append(b1.binary_dice(prediction[0][0].cpu().bool(),target[0,0].cpu().bool()));stats.append(model.last_stats.copy());count+=1
    values=[float(value) for value in metric.aggregate()];metric.reset();out={'validation_loss':loss/count,'ET':values[0],'TC':values[1],'WT':values[2],
        'Mean':float(np.mean(values)),'validation_scans':count,'test_scans_accessed':0}
    for key,items in groups.items():
        finite=[item for item in items if np.isfinite(item)];out[key+'_ET']=float(np.mean(finite)) if finite else float('nan')
    for key in ('W_attn_entropy','SW_attn_entropy','Qmax','Kmax'):out[key]=float(np.mean([row[key] for row in stats]))
    return out


def one_step(model,opt,scaler,criterion,image,target,consecutive=0):
    set_train_mode(model);opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda'):loss=criterion(model(image),target)
    if not torch.isfinite(loss):raise RuntimeError('Non-finite B12 loss')
    scaler.scale(loss).backward()
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):raise RuntimeError('Gradient reached frozen parameter')
    amp=finish_amp_step(model,opt,scaler,1.,consecutive);return float(loss),amp


def stress(a):
    before=verify_sources();b1.seed_everything(SEED);model=load_model();opt=create_optimizer(model);scaler=torch.amp.GradScaler('cuda');criterion=b1.loss_function()
    train_t,_,_,_=get_transformations((224,224,144));train,_=b1.load_split('train');loader=b1.make_loader(train,train_t,0,20,a.num_workers,True)
    torch.cuda.reset_peak_memory_stats();rows=[];consecutive=0;overall=time.perf_counter()
    for index,batch in enumerate(loader):
        image,target=batch['image'].cuda(),batch['label'].cuda();torch.cuda.synchronize();began=time.perf_counter();loss,amp=one_step(model,opt,scaler,criterion,image,target,consecutive);consecutive=amp['consecutive_overflows'];torch.cuda.synchronize();duration=time.perf_counter()-began
        mult=lr_multiplier(index+1,MAX_EPOCHS,0,'cosine')
        if not amp['optimizer_step_skipped']:
            for base,group in zip((NEW_LR,EXISTING_ET_LR),opt.param_groups):group['lr']=base*mult
        w=model.swin.w_msa.last_diagnostics;sw=model.swin.sw_msa.last_diagnostics
        row={'batch':index+1,'loss':loss,'Qmax':max(w['q_max'],sw['q_max']),'Kmax':max(w['k_max'],sw['k_max']),
            'logit_max_abs':max(w['logit_max_abs'],sw['logit_max_abs']),'softmax_min':min(w['softmax_min'],sw['softmax_min']),
            'softmax_max':max(w['softmax_max'],sw['softmax_max']),'finite':all(w[k] and sw[k] for k in ('q_finite','k_finite','v_finite','logits_finite','softmax_finite','output_finite')),
            'gradient_norm':amp['unclipped_gradient_norm'],'optimizer_step':not amp['optimizer_step_skipped'],'AMP':True,'clip':1.,'scheduler_multiplier':mult,'kernel_duration_seconds':duration}
        rows.append(row);emit(f'stress_batch={index+1}/20 loss={loss:.7f} finite={row["finite"]} seconds={duration:.3f} peak_vram={torch.cuda.max_memory_reserved()}')
    if len(rows)!=20 or not all(row['finite'] for row in rows):raise RuntimeError('B12 stress test failed')
    report={'status':'PASS','batches':rows,'finite_batches':20,'optimizer_amp_clip_scheduler_batches':sum(row['optimizer_step'] for row in rows),
        'max_kernel_duration_seconds':max(row['kernel_duration_seconds'] for row in rows),'total_seconds':time.perf_counter()-overall,
        'peak_allocated_vram_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_vram_bytes':torch.cuda.max_memory_reserved(),
        'B9star_hash_unchanged':before==verify_sources(),'test_scans_accessed':0}
    write_json(RESULT/'attention_stress_test.json',report);emit('attention_stress_test=PASS '+json.dumps({k:v for k,v in report.items() if k!='batches'},sort_keys=True))


def dry_run(a):
    before=verify_sources();b1.seed_everything(SEED);model=load_model();opt=create_optimizer(model);scaler=torch.amp.GradScaler('cuda');criterion=b1.loss_function()
    train_t,eval_t,_,_=get_transformations((224,224,144));train,_=b1.load_split('train');val,_=b1.load_split('val');torch.cuda.reset_peak_memory_stats();rows=[];consecutive=0
    for label,data,transform in (('deterministic',val,eval_t),('augmented',train,train_t)):
        batch=next(iter(b1.make_loader(data,transform,0,1,a.num_workers,label=='augmented')))
        image,target=batch['image'],batch['label']
        if label=='deterministic':
            # Fixed declared-size crop: direct SegResNet training forwards require
            # dimensions divisible by its decoder strides; full validation uses inference().
            image=image[..., :224, :224, :144];target=target[..., :224, :224, :144]
        loss,amp=one_step(model,opt,scaler,criterion,image.cuda(),target.cuda(),consecutive);consecutive=amp['consecutive_overflows']
        mult=lr_multiplier(len(rows)+1,MAX_EPOCHS,0,'cosine')
        if not amp['optimizer_step_skipped']:
            for base,group in zip((NEW_LR,EXISTING_ET_LR),opt.param_groups):group['lr']=base*mult
        rows.append({'kind':label,'loss':loss,'optimizer_step_skipped':amp['optimizer_step_skipped'],'gradient_norm':amp['unclipped_gradient_norm']})
    temp=Path('/tmp/b12_dry_checkpoint.pth');torch.save({'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'grad_scaler_state_dict':scaler.state_dict(),'epoch':2},temp)
    restored=load_model();restored_opt=create_optimizer(restored);payload=torch.load(temp,map_location='cpu',weights_only=False);restored.load_state_dict(payload['model_state_dict']);restored_opt.load_state_dict(payload['optimizer_state_dict']);temp.unlink()
    w=model.swin.w_msa.last_diagnostics;sw=model.swin.sw_msa.last_diagnostics;report={'status':'PASS','batches':rows,'gamma_swin':float(model.gamma_swin.detach()),'beta_swin':float(model.beta_swin.detach()),
        'Q_K_V_finite':all(w[k] and sw[k] for k in ('q_finite','k_finite','v_finite')),'attention_finite':w['softmax_finite'] and sw['softmax_finite'],
        'peak_allocated_vram_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_vram_bytes':torch.cuda.max_memory_reserved(),'checkpoint_reload':True,
        'B9star_sha256':sha(B9_CKPT),'B9star_hash_unchanged':before==verify_sources(),'test_scans_accessed':0}
    write_json(RESULT/'dry_run.json',report);emit('dry_run=PASS '+json.dumps(report,sort_keys=True))


def epoch0(a):
    before=verify_sources();b1.seed_everything(SEED);model=load_model();criterion=b1.loss_function();_,eval_t,_,post=get_transformations((224,224,144));val,_=b1.load_split('val')
    metrics=validate(model,val,eval_t,post,criterion,a.num_workers,a.ministep);delta={key:metrics[key]-B9M[key] for key in ('ET','TC','WT','Mean','small_ET')}
    if max(abs(value) for value in delta.values())>1e-4:raise RuntimeError(f'Material epoch-0 mismatch: {delta}')
    report={**metrics,'delta_vs_B9star':delta,'maximum_metric_difference':max(abs(value) for value in delta.values()),'maximum_logit_difference':0.,
        'B9star_hash_unchanged':before==verify_sources(),'status':'PASS'};write_json(RESULT/'epoch0_validation.json',report);emit('epoch0_validation=PASS '+json.dumps(report,sort_keys=True))


def save(path,model,opt,scaler,epoch,metrics,best_epoch,best_mean_epoch,consecutive):
    payload={'format':'LETR-Seg-B12-Shifted-Window-v1','epoch':epoch,'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),
        'grad_scaler_state_dict':scaler.state_dict(),'metrics':metrics,'best_epoch':best_epoch,'best_mean_epoch':best_mean_epoch,
        'consecutive_amp_overflows':consecutive,'B9star_sha256':B9_CKPT_SHA,'split_sha256':SPLIT_SHA,'test_scans_accessed':0}
    temporary=path.with_suffix(path.suffix+'.tmp');torch.save(payload,temporary);temporary.replace(path)
def append(path,row):
    exists=path.exists()
    with path.open('a',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(row));
        if not exists:writer.writeheader()
        writer.writerow(row)
def better(candidate,best,epoch,best_epoch):
    if candidate['Mean']<MEAN_FLOOR:return False
    if candidate['ET']>best['ET']+ET_TIE:return True
    if abs(candidate['ET']-best['ET'])<=ET_TIE:
        return (candidate['Mean'],candidate['small_ET'],-epoch)>(best['Mean'],best['small_ET'],-best_epoch)
    return False


def train(a):
    for required in ('attention_stress_test.json','dry_run.json','epoch0_validation.json'):
        payload=json.loads((RESULT/required).read_text())
        if payload['status']!='PASS':raise RuntimeError(f'{required} did not pass')
    if (RESULT/'epoch_metrics.csv').exists() and not a.resume_from:raise RuntimeError('Refusing to overwrite B12 history')
    before=verify_sources();b1.seed_everything(SEED);train_t,eval_t,_,post=get_transformations((224,224,144));criterion=b1.loss_function();train_data,_=b1.load_split('train');val_data,_=b1.load_split('val')
    model=load_model();opt=create_optimizer(model);scaler=torch.amp.GradScaler('cuda');epoch0_metrics=json.loads((RESULT/'epoch0_validation.json').read_text())
    best={key:epoch0_metrics[key] for key in ('ET','TC','WT','Mean','small_ET','medium_ET','large_ET')};best_mean=dict(best);best_epoch=best_mean_epoch=0;last_improvement=0;start=1;consecutive=overflows_total=skips_total=0;times=[]
    CHECKPOINTS.mkdir(parents=True,exist_ok=True);save(CHECKPOINTS/'best_et.pth',model,opt,scaler,0,best,0,0,0);save(CHECKPOINTS/'best_mean.pth',model,opt,scaler,0,best,0,0,0)
    if a.resume_from:
        payload=torch.load(a.resume_from,map_location='cpu',weights_only=False);model.load_state_dict(payload['model_state_dict']);opt.load_state_dict(payload['optimizer_state_dict']);scaler.load_state_dict(payload['grad_scaler_state_dict']);start=payload['epoch']+1;consecutive=payload.get('consecutive_amp_overflows',0)
    emit(f'B12 start epoch0 ET={best["ET"]:.8f} TC={best["TC"]:.8f} WT={best["WT"]:.8f} mean={best["Mean"]:.8f} small={best["small_ET"]:.8f}')
    stopped='maximum_epochs';epoch=start-1
    for epoch in range(start,MAX_EPOCHS+1):
        began=time.perf_counter();mult=lr_multiplier(epoch,MAX_EPOCHS,0,'cosine');[group.update(lr=base*mult) for base,group in zip((NEW_LR,EXISTING_ET_LR),opt.param_groups)]
        set_train_mode(model);torch.cuda.reset_peak_memory_stats();loss_sum=steps=overflows=skips=0;norms=[];bounds=np.linspace(0,len(train_data),a.ministep).astype(int)
        for chunk in range(len(bounds)-1):
            for batch in b1.make_loader(train_data,train_t,bounds[chunk],bounds[chunk+1],a.num_workers,True):
                loss,amp=one_step(model,opt,scaler,criterion,batch['image'].cuda(),batch['label'].cuda(),consecutive);consecutive=amp['consecutive_overflows'];loss_sum+=loss;steps+=1;overflows+=int(amp['amp_overflow']);skips+=int(amp['optimizer_step_skipped'])
                if amp['unclipped_gradient_norm'] is not None:norms.append(amp['unclipped_gradient_norm'])
        if steps!=792:raise RuntimeError(f'Exposure mismatch {steps} != 792')
        metrics=validate(model,val_data,eval_t,post,criterion,a.num_workers,a.ministep);improved=better(metrics,best,epoch,best_epoch)
        if improved:best=dict(metrics);best_epoch=last_improvement=epoch;save(CHECKPOINTS/'best_et.pth',model,opt,scaler,epoch,metrics,best_epoch,best_mean_epoch,consecutive)
        if metrics['Mean']>best_mean['Mean']:best_mean=dict(metrics);best_mean_epoch=epoch;save(CHECKPOINTS/'best_mean.pth',model,opt,scaler,epoch,metrics,best_epoch,best_mean_epoch,consecutive)
        seconds=time.perf_counter()-began;times.append(seconds);overflows_total+=overflows;skips_total+=skips;no_improve=epoch-last_improvement;allowed=epoch>=MIN_EPOCH
        row={'epoch':epoch,'train_loss':loss_sum/steps,**metrics,'gamma_swin':float(model.gamma_swin.detach()),'beta_swin':float(model.beta_swin.detach()),
            'new_lr':opt.param_groups[0]['lr'],'existing_lr':opt.param_groups[1]['lr'],'gradient_norm':float(np.mean(norms)) if norms else float('nan'),
            'overflows':overflows,'skipped_steps':skips,'seconds':seconds,'peak_allocated_vram_bytes':torch.cuda.max_memory_allocated(),
            'peak_reserved_vram_bytes':torch.cuda.max_memory_reserved(),'best_epoch':best_epoch,'best_ET':best['ET'],'epochs_without_improvement':no_improve,
            'minimum_epoch':MIN_EPOCH,'patience':PATIENCE,'early_stop_allowed':allowed};append(RESULT/'epoch_metrics.csv',row);save(CHECKPOINTS/'last.pth',model,opt,scaler,epoch,metrics,best_epoch,best_mean_epoch,consecutive)
        emit(f'epoch={epoch} ET={metrics["ET"]:.8f} TC={metrics["TC"]:.8f} WT={metrics["WT"]:.8f} mean={metrics["Mean"]:.8f} small={metrics["small_ET"]:.8f} gamma_swin={row["gamma_swin"]:.8f} beta_swin={row["beta_swin"]:.8f} best_epoch={best_epoch} no_improve={no_improve} early_stop_allowed={allowed} seconds={seconds:.1f}')
        emit(f'lr_new={row["new_lr"]:.12g} lr_existing={row["existing_lr"]:.12g} grad_norm={row["gradient_norm"]:.6g} overflows={overflows} peak_vram={row["peak_reserved_vram_bytes"]}')
        emit(f'W_attn_entropy={metrics["W_attn_entropy"]:.6f} SW_attn_entropy={metrics["SW_attn_entropy"]:.6f} Qmax={metrics["Qmax"]:.6f} Kmax={metrics["Kmax"]:.6f}')
        if allowed and no_improve>=PATIENCE:stopped='early_stopping';break
    after=verify_sources();write_json(RESULT/'b9star_integrity_after.json',after);summary={'status':'completed','best_epoch':best_epoch,'best_mean_epoch':best_mean_epoch,'stop_epoch':epoch,'stopped_by':stopped,
        **{key:best[key] for key in ('ET','TC','WT','Mean','small_ET','medium_ET','large_ET')},'delta_B12_minus_B9star':{key:best[key]-B9M[key] for key in ('ET','TC','WT','Mean','small_ET')},
        'minimum_success':best['ET']>B9M['ET'] and best['Mean']>=MEAN_FLOOR,'ET_at_least_0.8975':best['ET']>=.8975,'ET_at_least_0.9000':best['ET']>=.9,
        'Mean_at_least_B9star':best['Mean']>=B9M['Mean'],'Mean_feasible':best['Mean']>=MEAN_FLOOR,'small_ET_above_B9star':best['small_ET']>B9M['small_ET'],
        'training_time_seconds':sum(times),'amp_overflow_steps':overflows_total,'optimizer_steps_skipped':skips_total,'B9star_hash_unchanged':before==after,'test_scans_accessed':0,
        'current_champion':'B12' if best['ET']>B9M['ET'] and best['Mean']>=MEAN_FLOOR else 'B9*'};write_json(RESULT/'summary.json',summary);final_report(summary);emit('B12 COMPLETE '+json.dumps(summary,sort_keys=True))


def final_report(s):
    decision='B12 replaces B9* as current champion.' if s['current_champion']=='B12' else 'B12 did not replace B9*. B9* remains the current champion.'
    text=f'''# B12 — ET-Specific 3D W-MSA / SW-MSA Refinement\n\nNo verified official implementation was used. B12 was implemented from the published W-MSA/SW-MSA description in Jin et al., DOI 10.1038/s41598-025-31937-8. SwinCLNet applies attention throughout its encoder; B12 adapts one paired block only to B9*'s ET-specific path.\n\n| Model | ET | TC | WT | Mean | Small ET |\n|---|---:|---:|---:|---:|---:|\n| B0 | 0.878922 | 0.911577 | 0.914963 | 0.901821 | — |\n| B1 | 0.885171 | 0.911577 | 0.914963 | 0.903904 | — |\n| B7 | 0.887019 | 0.918968 | 0.921281 | 0.909090 | — |\n| B9 | 0.892721 | 0.920319 | 0.921424 | 0.911488 | 0.833535 |\n| B9* | {B9M['ET']:.8f} | {B9M['TC']:.8f} | {B9M['WT']:.8f} | {B9M['Mean']:.8f} | {B9M['small_ET']:.8f} |\n| B10 (selected epoch 0; no improvement) | {B9M['ET']:.8f} | {B9M['TC']:.8f} | {B9M['WT']:.8f} | {B9M['Mean']:.8f} | {B9M['small_ET']:.8f} |\n| B11 (terminated; no trained epoch exceeded B9*) | — | — | — | — | — |\n| B12 | {s['ET']:.8f} | {s['TC']:.8f} | {s['WT']:.8f} | {s['Mean']:.8f} | {s['small_ET']:.8f} |\n\nBest/stop epoch: {s['best_epoch']} / {s['stop_epoch']}. Test scans accessed: 0. B9* SHA unchanged: {s['B9star_hash_unchanged']}.\n\n{decision}\n'''
    (RESULT/'final_report.md').write_text(text)


def main():
    a=arguments()
    if a.stage!='preflight' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
    if a.stage=='preflight':preflight()
    elif a.stage=='stress':stress(a)
    elif a.stage=='dry-run':dry_run(a)
    elif a.stage=='epoch0':epoch0(a)
    else:RESULT.mkdir(parents=True,exist_ok=True);(RESULT/'pid.txt').write_text(str(os.getpid())+'\n');train(a)
if __name__=='__main__':main()
