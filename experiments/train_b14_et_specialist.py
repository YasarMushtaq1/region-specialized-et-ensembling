"""Train B14: B9*-initialized standalone binary ET SegResNet specialist."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,platform,socket,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
from typing import Any
import numpy as np
import torch
from monai.losses import DiceLoss
from monai.metrics import DiceMetric

PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from experiments import train_b1_et_refinement as b1
from experiments import train_b9_regional_et as b9
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.b9_hpo import finish_amp_step,lr_multiplier
from src.proposed.b14_et_specialist import (BACKBONE_LR,HEAD_LR,THRESHOLD,WEIGHT_DECAY,BinaryETSpecialist,
    build_from_b9star,create_optimizer,parameter_accounting,tensor_hash)

RESULT=PROJECT/'results/proposed_method/b14_et_specialist/run_001';CHECKPOINTS=PROJECT/'checkpoints/proposed_method/b14_et_specialist/run_001'
B9_CKPT=PROJECT/'results/proposed_method/b9_hpo/b9_hpo_final/best.pth';B9_SUM=PROJECT/'results/proposed_method/b9_hpo/final_b9star_summary.json'
B9_SHA='c9b6c3c63e878e730c3fd2df7776739120a85427e753f3bb25d293da9566b253';B9_SUM_SHA='82c89b06419734addc90d0e64c39db2da48be875a597fb064a94aa24edd709f1';SPLIT_SHA='3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0'
B9M={'ET':.895500123500824,'TC':.9215636253356934,'WT':.9217754602432251,'Mean':.9129464030265808,'small_ET':.8426420621869674,'precision':.9154942173109509,'recall':.918197890561901}
MAX_EPOCHS=100;MIN_EPOCH=15;PATIENCE=10;SEED=3;TIE=.0002
AMP_INITIAL_SCALE=4096.0

def arguments():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('preflight','stress','epoch0','full'));p.add_argument('--num-workers',type=int,default=4);p.add_argument('--ministep',type=int,default=24);p.add_argument('--resume-from',type=Path);return p.parse_args()
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def write_json(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=True)+'\n')
def emit(message):
    print(message,flush=True);RESULT.mkdir(parents=True,exist_ok=True)
    with (RESULT/'console.log').open('a') as f:f.write(message+'\n')
def integrity():
    if sha(B9_CKPT)!=B9_SHA or sha(B9_SUM)!=B9_SUM_SHA:raise RuntimeError('B9* integrity failure')
    meta=json.loads((PROJECT/'data/splits/split_metadata.json').read_text())
    if meta['split_mapping_sha256']!=SPLIT_SHA or any(meta['patient_overlap'].values()):raise RuntimeError('split integrity failure')
    return {'B9star_checkpoint_sha256':sha(B9_CKPT),'B9star_summary_sha256':sha(B9_SUM),'split_mapping_sha256':SPLIT_SHA,'test_scans_accessed':0}
def b9_payload():return torch.load(B9_CKPT,map_location='cpu',weights_only=False)
def fresh_specialist(device='cuda'):
    b1.seed_everything(SEED);payload=b9_payload()
    if payload.get('format')!='LETR-Seg-B9-HPO-v1' or payload.get('epoch')!=61:raise RuntimeError('unexpected B9* identity')
    return build_from_b9star(payload['model_state_dict'],device)
def frozen_b9(device='cuda'):
    model=b9.build_b7_source(device);model.load_state_dict(b9_payload()['model_state_dict'],strict=True);model.eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    return model
def criterion():return DiceLoss(smooth_nr=0,smooth_dr=1e-5,squared_pred=True,to_onehot_y=False,sigmoid=True)
def category_map():
    with (PROJECT/'results/proposed_method/b9_regional_et/run_001/validation_per_case.csv').open(newline='') as f:return {row['case_ID']:row['ET_volume_group'] for row in csv.DictReader(f)}
def git_state():
    def run(*cmd):return subprocess.run(cmd,cwd=PROJECT,text=True,capture_output=True).stdout.strip()
    return {'initial_branch':'b13-et-confidence-filter','current_branch':run('git','branch','--show-current'),'commit':run('git','rev-parse','HEAD') or None,'dirty_state':run('git','status','--short')}

def preflight():
    RESULT.mkdir(parents=True,exist_ok=True);CHECKPOINTS.mkdir(parents=True,exist_ok=True);before=integrity();write_json(RESULT/'b9star_integrity_before.json',before)
    model,manifest=fresh_specialist('cpu');counts=parameter_accounting(model);copied=sum(row['parameter_count'] for row in manifest);percent=100*copied/counts['total_parameters']
    if not all(row['copied'] and row['hash_verified'] for row in manifest) or copied!=counts['total_parameters']:raise RuntimeError('incomplete B9* transfer')
    write_json(RESULT/'b14_weight_transfer_manifest.json',{'source_checkpoint':str(B9_CKPT),'source_sha256':B9_SHA,'copied_parameters':copied,'total_specialist_parameters':counts['total_parameters'],'initialized_percent':percent,'parameters':manifest})
    write_json(RESULT/'trainable_parameter_manifest.json',{'accounting':counts,'parameters':[{'name':name,'shape':list(p.shape),'count':p.numel(),'trainable':p.requires_grad,'lr':HEAD_LR if name.startswith('backbone.conv_final.2.') else BACKBONE_LR} for name,p in model.named_parameters()]})
    config={'experiment':'B14 — B9*-Initialized Standalone Binary ET Specialist','architecture':'same project SegResNet; in_channels=4, out_channels=1','target':'ET raw label 3 only','train_scans':792,'validation_scans':204,'test_scans_accessed':0,
        'crop':[224,224,144],'validation_volume':[240,240,155],'validation_roi':[240,240,160],'augmentations':'unchanged B9*','loss':'MONAI DiceLoss(sigmoid=True,squared_pred=True,smooth_nr=0,smooth_dr=1e-5), binary ET only',
        'optimizer':'AdamW','backbone_lr':BACKBONE_LR,'head_lr':HEAD_LR,'weight_decay':WEIGHT_DECAY,'scheduler':'cosine','warmup':0,'gradient_clip':1.,'AMP':True,'AMP_initial_scale':AMP_INITIAL_SCALE,'AMP_initial_scale_rationale':'full-network stress test overflowed at default 65536 before launch; 4096 is a numerical-only stabilization','seed':SEED,'max_epochs':MAX_EPOCHS,'minimum_epoch':MIN_EPOCH,'patience':PATIENCE,
        'threshold':THRESHOLD,'all_specialist_parameters_trainable':True,'B9star_frozen':True,'parameter_search':False,'postprocessing':False,'TTA_change':False}
    write_json(RESULT/'config.json',config);write_json(RESULT/'provenance.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'host':socket.gethostname(),'platform':platform.platform(),'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,
        'source':{'Maani_arXiv':'2403.09262','interpretation':'standalone ET specialist motivation only; B14 preserves local B9* data/training contract'},'B9star':before,'git':git_state(),'test_scans_accessed':0})
    emit(f'preflight=PASS architecture=SegResNet(4->1) parameters={counts["total_parameters"]} initialized_percent={percent:.6f} all_trainable={counts["all_parameters_trainable"]} threshold=0.5 test_access=0')

def validate(model,val,transform,workers,ministep):
    metric=DiceMetric(include_background=True,reduction='mean_batch');cats=category_map();groups={key:[] for key in ('small','medium','large','empty')};tp=fp=fn=count=0;loss_sum=0.;hd=[];surface=[];model.eval();bounds=np.linspace(0,len(val),ministep).astype(int);loss_fn=criterion()
    with torch.inference_mode():
        for chunk in range(len(bounds)-1):
            for batch in b1.make_loader(val,transform,bounds[chunk],bounds[chunk+1],workers,False):
                target=batch['label'][:,0:1].cuda();logits=inference(batch['image'].cuda(),'cuda',model);loss_sum+=float(loss_fn(logits,target));pred=(torch.sigmoid(logits)>=THRESHOLD);metric(y_pred=pred,y=target)
                p=pred[0,0].cpu();truth=target[0,0].cpu().bool();tp+=int((p&truth).sum());fp+=int((p&~truth).sum());fn+=int((~p&truth).sum());dice=b1.binary_dice(p,truth);groups[cats[batch['subject'][0]]].append(dice);h,s=b9.b9_surface_metrics(p,truth);hd.append(h);surface.append(s);count+=1
    et=float(metric.aggregate()[0]);metric.reset();finite_hd=[x for x in hd if np.isfinite(x)]
    return {'ET':et,'precision':tp/(tp+fp) if tp+fp else float('nan'),'recall':tp/(tp+fn) if tp+fn else float('nan'),'small_ET':float(np.mean([x for x in groups['small'] if np.isfinite(x)])),
        'medium_ET':float(np.mean([x for x in groups['medium'] if np.isfinite(x)])),'large_ET':float(np.mean([x for x in groups['large'] if np.isfinite(x)])),'empty_ET':float(np.mean([x for x in groups['empty'] if np.isfinite(x)])) if any(np.isfinite(x) for x in groups['empty']) else float('nan'),
        'SurfaceDice2mm':float(np.mean(surface)),'HD95':float(np.mean(finite_hd)),'HD95_nonfinite_cases':len(hd)-len(finite_hd),'validation_loss':loss_sum/count,'TP':tp,'FP':fp,'FN':fn,'validation_scans':count,'test_scans_accessed':0}

def train_step(model,opt,scaler,loss_fn,image,target,consecutive=0):
    model.train();opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda'):loss=loss_fn(model(image),target[:,0:1])
    if not torch.isfinite(loss):raise RuntimeError('non-finite B14 loss')
    scaler.scale(loss).backward();amp=finish_amp_step(model,opt,scaler,1.,consecutive);return float(loss),amp

def stress(a):
    before=integrity();model,_=fresh_specialist();opt=create_optimizer(model);scaler=torch.amp.GradScaler('cuda',init_scale=AMP_INITIAL_SCALE);loss_fn=criterion();train_t,_,_,_=get_transformations((224,224,144));train,_=b1.load_split('train');torch.cuda.reset_peak_memory_stats();rows=[];consecutive=0
    for index,batch in enumerate(b1.make_loader(train,train_t,0,10,a.num_workers,True)):
        began=time.perf_counter();loss,amp=train_step(model,opt,scaler,loss_fn,batch['image'].cuda(),batch['label'].cuda(),consecutive);consecutive=amp['consecutive_overflows'];row={'batch':index+1,'loss':loss,'finite':bool(np.isfinite(loss)),'gradients_finite':not amp['amp_overflow'],'gradient_norm':amp['unclipped_gradient_norm'],'optimizer_step':not amp['optimizer_step_skipped'],'seconds':time.perf_counter()-began};rows.append(row);norm='skipped' if row['gradient_norm'] is None else f'{row["gradient_norm"]:.6g}';emit(f'stress_batch={index+1}/10 loss={loss:.7f} finite={row["finite"]} gradients_finite={row["gradients_finite"]} grad_norm={norm} seconds={row["seconds"]:.3f}')
    report={'status':'PASS' if len(rows)==10 and all(row['finite'] and row['gradients_finite'] for row in rows) and sum(row['optimizer_step'] for row in rows)>=2 else 'FAIL','batches':rows,'optimizer_steps':sum(row['optimizer_step'] for row in rows),'AMP_initial_scale':AMP_INITIAL_SCALE,'peak_allocated_vram_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_vram_bytes':torch.cuda.max_memory_reserved(),'B9star_hash_unchanged':before==integrity(),'test_scans_accessed':0}
    write_json(RESULT/'stress_test.json',report)
    if report['status']!='PASS':raise RuntimeError('B14 stress test failed')
    emit('stress_test=PASS '+json.dumps({k:v for k,v in report.items() if k!='batches'},sort_keys=True))

def epoch0(a):
    before=integrity();model,_=fresh_specialist();_,eval_t,_,_=get_transformations((224,224,144));val,_=b1.load_split('val');metrics=validate(model,val,eval_t,a.num_workers,a.ministep);report={'status':'PASS',**metrics,'delta_vs_B9star_ET':metrics['ET']-B9M['ET'],'B9star_hash_unchanged':before==integrity()};write_json(RESULT/'epoch0_validation.json',report);emit('epoch0=PASS '+json.dumps(report,sort_keys=True))

def save(path,model,opt,scaler,epoch,metrics,best_epoch,consecutive):
    payload={'format':'LETR-Seg-B14-ET-Specialist-v1','epoch':epoch,'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'grad_scaler_state_dict':scaler.state_dict(),'metrics':metrics,'best_epoch':best_epoch,'consecutive_amp_overflows':consecutive,'B9star_sha256':B9_SHA,'split_sha256':SPLIT_SHA,'test_scans_accessed':0};temporary=path.with_suffix(path.suffix+'.tmp');torch.save(payload,temporary);temporary.replace(path)
def append(path,row):
    exists=path.exists()
    with path.open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(row));
        if not exists:writer.writeheader()
        writer.writerow(row)
def better(candidate,best,epoch,best_epoch):
    if candidate['ET']>best['ET']+TIE:return True
    if abs(candidate['ET']-best['ET'])<=TIE:return (candidate['small_ET'],candidate['SurfaceDice2mm'],-candidate['HD95'],-epoch)>(best['small_ET'],best['SurfaceDice2mm'],-best['HD95'],-best_epoch)
    return False

def detailed(model,val,transform,workers,ministep):
    reference=frozen_b9();cats=category_map();rows=[];outside_cases=outside_voxels=total_et=0;bounds=np.linspace(0,len(val),ministep).astype(int)
    with torch.inference_mode():
        for chunk in range(len(bounds)-1):
            for batch in b1.make_loader(val,transform,bounds[chunk],bounds[chunk+1],workers,False):
                image=batch['image'].cuda();truth=batch['label'][0,0].cpu().bool();specialist=(torch.sigmoid(inference(image,'cuda',model))[0,0]>=THRESHOLD).cpu();base=(torch.sigmoid(inference(image,'cuda',reference))[0]>=THRESHOLD).cpu();final_masks=torch.stack((specialist,base[1],base[2]))
                if not torch.equal(final_masks[1],base[1]) or not torch.equal(final_masks[2],base[2]):raise RuntimeError('B14 changed frozen B9* TC/WT')
                outside=final_masks[0]&~base[1];outside_count=int(outside.sum());outside_cases+=int(outside_count>0);outside_voxels+=outside_count;total_et+=int(specialist.sum())
                def stats(pred):
                    tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum());return b1.binary_dice(pred,truth),fp,fn,tp/(tp+fp) if tp+fp else float('nan'),tp/(tp+fn) if tp+fn else float('nan')
                old=stats(base[0]);new=stats(specialist);rows.append({'case_ID':batch['subject'][0],'ET_volume':int(truth.sum()),'ET_volume_group':cats[batch['subject'][0]],'B9star_ET_Dice':old[0],'B14_ET_Dice':new[0],'delta_ET':new[0]-old[0] if np.isfinite(new[0]) and np.isfinite(old[0]) else float('nan'),'B9star_FP':old[1],'B9star_FN':old[2],'B14_FP':new[1],'B14_FN':new[2],'B9star_precision':old[3],'B9star_recall':old[4],'B14_precision':new[3],'B14_recall':new[4]})
    with (RESULT/'per_case_metrics.csv').open('w',newline='') as f:writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    finite=[row for row in rows if np.isfinite(row['delta_ET'])];small=[row for row in finite if row['ET_volume_group']=='small'];hardest=sorted([row for row in rows if np.isfinite(row['B9star_ET_Dice'])],key=lambda row:row['B9star_ET_Dice'])[:len(finite)//4]
    return {'wins':sum(row['delta_ET']>1e-12 for row in finite),'ties':sum(abs(row['delta_ET'])<=1e-12 for row in finite),'losses':sum(row['delta_ET']< -1e-12 for row in finite),
        'small_wins':sum(row['delta_ET']>1e-12 for row in small),'small_ties':sum(abs(row['delta_ET'])<=1e-12 for row in small),'small_losses':sum(row['delta_ET']< -1e-12 for row in small),
        'hardest_quartile_cases':len(hardest),'hardest_quartile_B9star_ET':float(np.mean([row['B9star_ET_Dice'] for row in hardest])),'hardest_quartile_B14_ET':float(np.mean([row['B14_ET_Dice'] for row in hardest])),
        'ET_outside_B9star_TC_cases':outside_cases,'ET_outside_B9star_TC_voxels':outside_voxels,'ET_outside_TC_percentage':100*outside_voxels/total_et if total_et else 0.,'test_scans_accessed':0}

def train(a):
    for required in ('stress_test.json','epoch0_validation.json'):
        if json.loads((RESULT/required).read_text())['status']!='PASS':raise RuntimeError(f'{required} must pass')
    if (RESULT/'epoch_metrics.csv').exists() and not a.resume_from:raise RuntimeError('refusing to overwrite B14 history')
    before=integrity();model,_=fresh_specialist();opt=create_optimizer(model);scaler=torch.amp.GradScaler('cuda',init_scale=AMP_INITIAL_SCALE);loss_fn=criterion();train_t,eval_t,_,_=get_transformations((224,224,144));train_data,_=b1.load_split('train');val_data,_=b1.load_split('val');best=json.loads((RESULT/'epoch0_validation.json').read_text());best_epoch=0;last_improvement=0;start=1;consecutive=overflows_total=skips_total=0;times=[];CHECKPOINTS.mkdir(parents=True,exist_ok=True);save(CHECKPOINTS/'best_et.pth',model,opt,scaler,0,best,0,0)
    if a.resume_from:
        payload=torch.load(a.resume_from,map_location='cpu',weights_only=False);model.load_state_dict(payload['model_state_dict']);opt.load_state_dict(payload['optimizer_state_dict']);scaler.load_state_dict(payload['grad_scaler_state_dict']);start=payload['epoch']+1;consecutive=payload.get('consecutive_amp_overflows',0);best_epoch=payload.get('best_epoch',0)
    emit(f'B14 start epoch0 ET={best["ET"]:.8f} precision={best["precision"]:.8f} recall={best["recall"]:.8f} small={best["small_ET"]:.8f}');stopped='maximum_epochs';epoch=start-1
    for epoch in range(start,MAX_EPOCHS+1):
        began=time.perf_counter();mult=lr_multiplier(epoch,MAX_EPOCHS,0,'cosine');opt.param_groups[0]['lr']=BACKBONE_LR*mult;opt.param_groups[1]['lr']=HEAD_LR*mult;model.train();torch.cuda.reset_peak_memory_stats();loss_sum=steps=overflows=skips=0;norms=[];bounds=np.linspace(0,len(train_data),a.ministep).astype(int)
        for chunk in range(len(bounds)-1):
            for batch in b1.make_loader(train_data,train_t,bounds[chunk],bounds[chunk+1],a.num_workers,True):
                loss,amp=train_step(model,opt,scaler,loss_fn,batch['image'].cuda(),batch['label'].cuda(),consecutive);consecutive=amp['consecutive_overflows'];loss_sum+=loss;steps+=1;overflows+=int(amp['amp_overflow']);skips+=int(amp['optimizer_step_skipped']);
                if amp['unclipped_gradient_norm'] is not None:norms.append(amp['unclipped_gradient_norm'])
        if steps!=792:raise RuntimeError(f'exposure mismatch {steps}')
        metrics=validate(model,val_data,eval_t,a.num_workers,a.ministep);improved=better(metrics,best,epoch,best_epoch)
        if improved:best=dict(metrics);best_epoch=last_improvement=epoch;save(CHECKPOINTS/'best_et.pth',model,opt,scaler,epoch,metrics,best_epoch,consecutive)
        seconds=time.perf_counter()-began;times.append(seconds);overflows_total+=overflows;skips_total+=skips;no_improve=epoch-last_improvement;allowed=epoch>=MIN_EPOCH
        row={'epoch':epoch,'train_loss':loss_sum/steps,**metrics,'best_epoch':best_epoch,'no_improve':no_improve,'early_stop_allowed':allowed,'seconds':seconds,'lr_backbone':opt.param_groups[0]['lr'],'lr_head':opt.param_groups[1]['lr'],'grad_norm':float(np.mean(norms)) if norms else float('nan'),'overflows':overflows,'skipped_steps':skips,'peak_vram':torch.cuda.max_memory_reserved()};append(RESULT/'epoch_metrics.csv',row);save(CHECKPOINTS/'last.pth',model,opt,scaler,epoch,metrics,best_epoch,consecutive)
        emit(f'epoch={epoch} ET={metrics["ET"]:.8f} precision={metrics["precision"]:.8f} recall={metrics["recall"]:.8f} small={metrics["small_ET"]:.8f} medium={metrics["medium_ET"]:.8f} large={metrics["large_ET"]:.8f} surface2mm={metrics["SurfaceDice2mm"]:.8f} hd95={metrics["HD95"]:.6f} best_epoch={best_epoch} no_improve={no_improve} early_stop_allowed={allowed} seconds={seconds:.1f}')
        emit(f'lr_backbone={row["lr_backbone"]:.12g} lr_head={row["lr_head"]:.12g} grad_norm={row["grad_norm"]:.6g} overflows={overflows} peak_vram={row["peak_vram"]}')
        if allowed and no_improve>=PATIENCE:stopped='early_stopping';break
    payload=torch.load(CHECKPOINTS/'best_et.pth',map_location='cpu',weights_only=False);model.load_state_dict(payload['model_state_dict']);analysis=detailed(model,val_data,eval_t,a.num_workers,a.ministep);analysis['hardest_quartile_delta']=analysis['hardest_quartile_B14_ET']-analysis['hardest_quartile_B9star_ET'];after=integrity();write_json(RESULT/'b9star_integrity_after.json',after);mean=(best['ET']+B9M['TC']+B9M['WT'])/3;gain=best['ET']-B9M['ET'];summary={'status':'completed','best_epoch':best_epoch,'stop_epoch':epoch,'stopped_by':stopped,**{key:best[key] for key in ('ET','precision','recall','small_ET','medium_ET','large_ET','SurfaceDice2mm','HD95')},'TC':B9M['TC'],'WT':B9M['WT'],'Mean':mean,'delta_ET':gain,'delta_precision':best['precision']-B9M['precision'],'delta_recall':best['recall']-B9M['recall'],'delta_small_ET':best['small_ET']-B9M['small_ET'],'meaningful_improvement':gain>=.001,'ET_at_least_0.8975':best['ET']>=.8975,'ET_at_least_0.9000':best['ET']>=.9,'excellent':best['ET']>=.9025,'analysis':analysis,'amp_overflow_steps':overflows_total,'optimizer_steps_skipped':skips_total,'training_time_seconds':sum(times),'B9star_hash_unchanged':before==after,'test_scans_accessed':0,'current_meaningful_champion':'B14' if gain>=.001 else 'B9*'};write_json(RESULT/'summary.json',summary);final_report(summary);console_summary(summary)

def final_report(s):
    decision='B14 meaningfully replaces B9*.' if s['meaningful_improvement'] else 'B14 DID NOT MEANINGFULLY REPLACE B9*. B9* REMAINS THE REFERENCE CHAMPION.'
    text=f'''# B14 — B9*-Initialized Standalone Binary ET Specialist\n\nMaani et al. (arXiv:2403.09262) motivates a separately trained ET model. B14 tests this mechanism alone using the project's SegResNet, full B9* backbone transfer, unchanged data/augmentation, binary Dice loss, and threshold 0.5.\n\n| Model | ET | TC | WT | Mean | Small ET |\n|---|---:|---:|---:|---:|---:|\n| B0 | 0.878922 | 0.911577 | 0.914963 | 0.901821 | — |\n| B9 | 0.892721 | 0.920319 | 0.921424 | 0.911488 | 0.833535 |\n| B9* | {B9M['ET']:.8f} | {B9M['TC']:.8f} | {B9M['WT']:.8f} | {B9M['Mean']:.8f} | {B9M['small_ET']:.8f} |\n| B12 | 0.89556313 | 0.92156363 | 0.92177546 | 0.91296740 | 0.84178648 |\n| B13 | 0.89549446 | 0.92156363 | 0.92177546 | 0.91294452 | 0.84476874 |\n| B14 | {s['ET']:.8f} | {s['TC']:.8f} | {s['WT']:.8f} | {s['Mean']:.8f} | {s['small_ET']:.8f} |\n\nPrecision/recall: B9* {B9M['precision']:.8f}/{B9M['recall']:.8f}; B14 {s['precision']:.8f}/{s['recall']:.8f}. Hardest-quartile delta: {s['analysis']['hardest_quartile_delta']:+.8f}. ET outside B9* TC: {s['analysis']['ET_outside_B9star_TC_voxels']} voxels across {s['analysis']['ET_outside_B9star_TC_cases']} cases (diagnostic only).\n\n{decision}\n''';(RESULT/'final_report.md').write_text(text)
def console_summary(s):
    counts=json.loads((RESULT/'trainable_parameter_manifest.json').read_text())['accounting'];transfer=json.loads((RESULT/'b14_weight_transfer_manifest.json').read_text());a=s['analysis'];emit(f'''B14 COMPLETE\nSOURCE: Maani et al. standalone ET-specialist strategy; arXiv=2403.09262\nSPECIALIST: architecture=SegResNet(4->1) parameters={counts['total_parameters']} B9star_initialized_percent={transfer['initialized_percent']:.6f} threshold=0.5\nB9*: ET={B9M['ET']:.8f} Precision={B9M['precision']:.8f} Recall={B9M['recall']:.8f} Small={B9M['small_ET']:.8f}\nB14: ET={s['ET']:.8f} Precision={s['precision']:.8f} Recall={s['recall']:.8f} Small={s['small_ET']:.8f}\nDELTA: ET={s['delta_ET']:+.8f} Precision={s['delta_precision']:+.8f} Recall={s['delta_recall']:+.8f} Small={s['delta_small_ET']:+.8f}\nHardest B9* quartile: B9* ET={a['hardest_quartile_B9star_ET']:.8f} B14 ET={a['hardest_quartile_B14_ET']:.8f} Delta={a['hardest_quartile_delta']:+.8f}\nBest epoch={s['best_epoch']} Stop epoch={s['stop_epoch']} Test scans accessed=0\nET >= 0.8975={'YES' if s['ET_at_least_0.8975'] else 'NO'} ET >= 0.9000={'YES' if s['ET_at_least_0.9000'] else 'NO'} Meaningful improvement >=0.001={'YES' if s['meaningful_improvement'] else 'NO'}\nB9* SHA before={B9_SHA} after={sha(B9_CKPT)} unchanged={'YES' if s['B9star_hash_unchanged'] else 'NO'}\nCURRENT MEANINGFUL CHAMPION={s['current_meaningful_champion']}''')
    if not s['meaningful_improvement']:emit('B14 DID NOT MEANINGFULLY REPLACE B9*. B9* REMAINS THE REFERENCE CHAMPION.')
def main():
    a=arguments()
    if a.stage!='preflight' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
    if a.stage=='preflight':preflight()
    elif a.stage=='stress':stress(a)
    elif a.stage=='epoch0':epoch0(a)
    else:RESULT.mkdir(parents=True,exist_ok=True);(RESULT/'pid.txt').write_text(str(os.getpid())+'\n');train(a)
if __name__=='__main__':main()
