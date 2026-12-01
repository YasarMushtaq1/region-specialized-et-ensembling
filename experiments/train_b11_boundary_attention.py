"""Train B11: ET-only learnable Sobel boundary-aware global attention."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,platform,shutil,socket,subprocess,sys,time
from datetime import datetime,timezone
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
from src.proposed.b11_boundary_attention import (B11BoundaryAttentionET,NEW_LR,EXISTING_ET_LR,WEIGHT_DECAY,
    NUM_HEADS,FEATURE_CHANNELS,FEATURE_SPATIAL,TOKEN_COUNT,QUERY_CHUNK,configure_trainable_scope,
    create_optimizer,parameter_accounting,parameter_manifest,set_train_mode)

RESULT=PROJECT/'results/proposed_method/b11_boundary_attention_et/run_001'
CHECKPOINTS=PROJECT/'checkpoints/proposed_method/b11_boundary_attention_et/run_001'
B9_CKPT=PROJECT/'results/proposed_method/b9_hpo/b9_hpo_final/best.pth'; B9_SUM=PROJECT/'results/proposed_method/b9_hpo/final_b9star_summary.json'
ARCHIVE_CKPT=PROJECT/'checkpoints/frozen_champions/b9star/best.pth'; ARCHIVE_SUM=PROJECT/'checkpoints/frozen_champions/b9star/final_b9star_summary.json'
B9_CKPT_SHA='c9b6c3c63e878e730c3fd2df7776739120a85427e753f3bb25d293da9566b253'; B9_SUM_SHA='82c89b06419734addc90d0e64c39db2da48be875a597fb064a94aa24edd709f1'
SPLIT_SHA='3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0'
B9M={'ET':.895500123500824,'TC':.9215636253356934,'WT':.9217754602432251,'Mean':.9129464030265808,'small_ET':.8426420621869674}
MEAN_FLOOR=B9M['Mean']-.0005; MAX_EPOCHS=100; MIN_EPOCH=15; PATIENCE=10; SEED=3; TIE_TOLERANCE=1e-6

def args():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=('preflight','diagnose','dry-run','repair-validate','full')); p.add_argument('--num-workers',type=int,default=4); p.add_argument('--ministep',type=int,default=24); p.add_argument('--resume-from',type=Path); return p.parse_args()
def sha(path):
 d=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''): d.update(block)
 return d.hexdigest()
def write_json(path,value): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(value,indent=2,allow_nan=True)+'\n')
def emit(message):
 print(message,flush=True); RESULT.mkdir(parents=True,exist_ok=True)
 with (RESULT/'console.log').open('a') as f: f.write(message+'\n')
def verify_sources():
 for path,expected in ((B9_CKPT,B9_CKPT_SHA),(B9_SUM,B9_SUM_SHA)):
  if not path.is_file() or sha(path)!=expected: raise RuntimeError(f'B9* integrity failure: {path}')
 ARCHIVE_CKPT.parent.mkdir(parents=True,exist_ok=True)
 if not ARCHIVE_CKPT.exists(): shutil.copy2(B9_CKPT,ARCHIVE_CKPT)
 if not ARCHIVE_SUM.exists(): shutil.copy2(B9_SUM,ARCHIVE_SUM)
 if sha(ARCHIVE_CKPT)!=B9_CKPT_SHA or sha(ARCHIVE_SUM)!=B9_SUM_SHA: raise RuntimeError('B9* archive mismatch')
 meta=json.loads((PROJECT/'data/splits/split_metadata.json').read_text())
 if meta['split_mapping_sha256']!=SPLIT_SHA or any(meta['patient_overlap'].values()): raise RuntimeError('Split integrity failure')
 return {'checkpoint_path':str(B9_CKPT),'checkpoint_sha256':B9_CKPT_SHA,'summary_path':str(B9_SUM),'summary_sha256':B9_SUM_SHA,
         'archive_checkpoint':str(ARCHIVE_CKPT),'archive_checkpoint_sha256':sha(ARCHIVE_CKPT),'archive_summary_sha256':sha(ARCHIVE_SUM),'unchanged':True,'test_scans_accessed':0}
def load_b9(device='cuda'):
 m=b9.build_b7_source(device); payload=torch.load(B9_CKPT,map_location='cpu',weights_only=False)
 if payload.get('format')!='LETR-Seg-B9-HPO-v1' or payload.get('epoch')!=61: raise RuntimeError('Unexpected B9* identity')
 m.load_state_dict(payload['model_state_dict'],strict=True); return m
def load_model(device='cuda'):
 b1.seed_everything(SEED); m=B11BoundaryAttentionET(load_b9(device)).to(device); configure_trainable_scope(m); return m
def git_state():
 def run(*cmd): return subprocess.run(cmd,cwd=PROJECT,text=True,capture_output=True).stdout.strip()
 return {'branch':run('git','branch','--show-current'),'commit':run('git','rev-parse','HEAD') or None,'initial_dirty_state':run('git','status','--short'),'diff_summary':run('git','diff','--stat')}
def category_map():
 with (PROJECT/'results/proposed_method/b9_regional_et/run_001/validation_per_case.csv').open(newline='') as f: return {r['case_ID']:r['ET_volume_group'] for r in csv.DictReader(f)}
def preflight():
 RESULT.mkdir(parents=True,exist_ok=True); CHECKPOINTS.mkdir(parents=True,exist_ok=True); integrity=verify_sources(); write_json(RESULT/'b9star_integrity_before.json',integrity)
 model=load_model('cpu'); counts=parameter_accounting(model); sobel=model.boundary_attention.boundary
 torch.save({'x':sobel.conv_sobel_x.weight.detach(),'y':sobel.conv_sobel_y.weight.detach(),'z':sobel.conv_sobel_z.weight.detach()},RESULT/'sobel_initial_tensors.pth')
 validation_n=30*30*20
 memory={'selected_feature':'B9* regional deep_stage input','shape':[1,FEATURE_CHANNELS,*FEATURE_SPATIAL],'tokens_N':TOKEN_COUNT,
 'full_attention_shape':[1,NUM_HEADS,TOKEN_COUNT,TOKEN_COUNT],'full_elements':NUM_HEADS*TOKEN_COUNT*TOKEN_COUNT,
 'full_fp16_bytes':2*NUM_HEADS*TOKEN_COUNT*TOKEN_COUNT,'full_fp32_bytes':4*NUM_HEADS*TOKEN_COUNT*TOKEN_COUNT,
 'query_chunk':QUERY_CHUNK,'chunk_shape':[1,NUM_HEADS,QUERY_CHUNK,TOKEN_COUNT],'chunk_fp16_bytes':2*NUM_HEADS*QUERY_CHUNK*TOKEN_COUNT,
 'validation_padded_feature_shape':[1,FEATURE_CHANNELS,30,30,20],'validation_tokens_N':validation_n,
 'validation_full_fp16_bytes':2*NUM_HEADS*validation_n*validation_n,'validation_chunk_fp16_bytes':2*NUM_HEADS*QUERY_CHUNK*validation_n,
 'semantics':'exact global key set for every query; query-axis evaluation is chunked'}
 config={'experiment':'B11 — ET-Specific Learnable Boundary-Aware Attention','paper_doi':'10.3390/biomedinformatics6040046','official_code':'none verified',
 'feature':memory,'heads':4,'head_dimension':32,'beta_initial':.1,'alpha_initial':0.,'gamma_initial':0.,'train_scans':792,'validation_scans':204,'test_scans_accessed':0,
 'crop':[224,224,144],'validation_volume':[240,240,155],'optimizer':'AdamW','new_lr':NEW_LR,'existing_et_lr':EXISTING_ET_LR,'weight_decay':WEIGHT_DECAY,
 'scheduler':'cosine','warmup':0,'gradient_clip':1.,'AMP':True,'seed':SEED,'max_epochs':MAX_EPOCHS,'minimum_epoch':MIN_EPOCH,'patience':PATIENCE,
 'early_stop_semantics':'after validation, stop iff epoch>=15 and epochs_without_selected-checkpoint_improvement>=10','loss':'established MONAI DiceLoss only','split_sha256':SPLIT_SHA}
 write_json(RESULT/'config.json',config); write_json(RESULT/'attention_memory_estimate.json',memory)
 write_json(RESULT/'trainable_parameter_manifest.json',{'accounting':counts,'parameters':parameter_manifest(model)})
 write_json(RESULT/'sobel_initial_hashes.json',sobel.initial_hashes)
 write_json(RESULT/'environment.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'host':socket.gethostname(),'platform':platform.platform(),'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
 write_json(RESULT/'provenance.json',{'source':{'citation':'Khamzaev et al., BioMedInformatics 6(4), 46 (2026)','doi':'10.3390/biomedinformatics6040046','url':'https://www.mdpi.com/2673-7426/6/4/46','official_repository':'No verified official implementation was used.'},'B9star':integrity,'git':git_state(),'test_scans_accessed':0})
 emit(f'preflight=PASS B9star_sha={B9_CKPT_SHA} feature=128@28x28x18 N={TOKEN_COUNT} full_fp16_attention_bytes={memory["full_fp16_bytes"]} test_access=0'); emit('parameters='+json.dumps(counts,sort_keys=True))
def validate(model,data,transform,post,criterion,workers,ministep):
 metric=DiceMetric(include_background=True,reduction='mean_batch'); groups={k:[] for k in ('small','medium','large','empty')}; cats=category_map(); loss=count=0; stats=[]
 model.eval(); boundaries=np.linspace(0,len(data),ministep).astype(int)
 with torch.no_grad():
  for c in range(len(boundaries)-1):
   for batch in b1.make_loader(data,transform,boundaries[c],boundaries[c+1],workers,False):
    image,target=batch['image'].cuda(),batch['label'].cuda(); logits=inference(image,'cuda',model); loss+=float(criterion(logits,target)); pred=[post(x) for x in decollate_batch(logits)]; metric(y_pred=pred,y=target)
    groups[cats[batch['subject'][0]]].append(b1.binary_dice(pred[0][0].cpu().bool(),target[0,0].cpu().bool())); stats.append(model.last_stats.copy()); count+=1
 vals=[float(x) for x in metric.aggregate()]; metric.reset(); out={'validation_loss':loss/count,'ET':vals[0],'TC':vals[1],'WT':vals[2],'Mean':float(np.mean(vals)),'validation_scans':count,'test_scans_accessed':0}
 for k,v in groups.items(): finite=[x for x in v if np.isfinite(x)]; out[k+'_ET']=float(np.mean(finite)) if finite else float('nan')
 for key in ('boundary_mean','boundary_std','boundary_p95','boundary_max'): out[key]=float(np.mean([x[key] for x in stats]))
 return out
def preservation(model,image):
 model.eval()
 with torch.no_grad(): base=inference(image,'cuda',model.b9star); actual=inference(image,'cuda',model)
 diff={k:float((actual[:,i]-base[:,i]).abs().max()) for i,k in enumerate(('ET','TC','WT'))}
 if max(diff.values())>1e-6 or not torch.equal(actual>0,base>0): raise RuntimeError(f'Initialization mismatch {diff}')
 return diff
def grad_norm(parameters):
 values=[p.grad.detach().float().norm() for p in parameters if p.grad is not None]; return float(torch.stack(values).norm()) if values else 0.
def tensor_stats(value):
 if hasattr(value,'as_tensor'):value=value.as_tensor()
 detached=value.detach().float(); finite=torch.isfinite(detached); values=detached[finite]
 return {'dtype':str(value.dtype),'shape':list(value.shape),'finite':bool(finite.all()),'nonfinite_count':int((~finite).sum()),
         'min':float(values.min()) if values.numel() else None,'max':float(values.max()) if values.numel() else None,
         'mean':float(values.mean()) if values.numel() else None,'std':float(values.std()) if values.numel()>1 else 0.}
def diagnose(a):
 verify_sources(); b1.seed_everything(SEED); model=load_model(); criterion=b1.loss_function(); train_t,eval_t,_,post=get_transformations((224,224,144));train_data,_=b1.load_split('train');val_data,_=b1.load_split('val')
 # Mirror the aborted run's RNG path exactly: full epoch-0 validation precedes the first augmented loader.
 epoch0=validate(model,val_data,eval_t,post,criterion,a.num_workers,a.ministep)
 bounds=np.linspace(0,len(train_data),a.ministep).astype(int);selected=None;first_batch=None;scanned=[]
 for batch_index,candidate in enumerate(b1.make_loader(train_data,train_t,bounds[0],bounds[1],a.num_workers,True)):
  candidate_image,candidate_target=candidate['image'].cuda(),candidate['label'].cuda()
  if first_batch is None:first_batch=(candidate,candidate_image,candidate_target)
  with torch.no_grad(),torch.amp.autocast('cuda'):probe_loss=criterion(model(candidate_image),candidate_target)
  finite=bool(torch.isfinite(probe_loss));scanned.append({'batch_index':batch_index,'subject':candidate['subject'][0],'loss':float(probe_loss) if finite else None,'finite':finite})
  if not finite:selected=(candidate,candidate_image,candidate_target);break
 if selected is None:selected=first_batch
 batch,image,target=selected;attn=model.boundary_attention; records={};first=None
 def record(name,value):
  nonlocal first;records[name]=tensor_stats(value)
  if first is None and not records[name]['finite']:first=name
 with torch.no_grad(),torch.amp.autocast('cuda'):
  base=model.b9star(image);feature=model._deep_feature;record('ET_feature_input',feature)
  carrier=attn.boundary.carrier(feature);record('boundary_carrier_S',carrier)
  gx=attn.boundary.conv_sobel_x(carrier);record('Gx',gx);gy=attn.boundary.conv_sobel_y(carrier);record('Gy',gy);gz=attn.boundary.conv_sobel_z(carrier);record('Gz',gz)
  magnitude=torch.sqrt(gx.square()+gy.square()+gz.square()+1e-6);record('G_raw',magnitude);magnitude=magnitude/magnitude.mean(dim=(2,3,4),keepdim=True).clamp_min(1e-6);record('G',magnitude)
  boundary=torch.sigmoid(attn.boundary.s_b*magnitude+attn.boundary.b_b);record('boundary_map_B',boundary)
  b,c,d,h,w=feature.shape;n=d*h*w;qkv=attn.qkv(feature).reshape(b,3,attn.num_heads,attn.head_dim,n);q=qkv[:,0].transpose(-1,-2);k=qkv[:,1];v=qkv[:,2].transpose(-1,-2);record('Q',q);record('K',k);record('V',v)
  outputs=[];raw_stats=[];scaled_stats=[];biased_stats=[];softmax_stats=[];bias=attn.alpha_boundary*boundary.flatten(1)[:,None,None,:]
  for start in range(0,n,attn.query_chunk):
   raw=torch.matmul(q[:,:,start:start+attn.query_chunk],k);raw_stats.append(raw);scaled=raw*(attn.head_dim**-.5);scaled_stats.append(scaled);biased=scaled+bias;biased_stats.append(biased);weights=torch.softmax(biased,dim=-1);softmax_stats.append(weights);outputs.append(torch.matmul(weights,v))
   if first is None:
    for name,value in (('raw_QK_T',raw),('scaled_attention_logits',scaled),('boundary_biased_attention_logits',biased),('softmax_output',weights),('attention_output_chunk',outputs[-1])):
     if not torch.isfinite(value).all():first=name;break
  def aggregate(name,values):
   merged=torch.stack([torch.tensor([x.detach().float()[torch.isfinite(x)].min() if torch.isfinite(x).any() else float('nan'),x.detach().float()[torch.isfinite(x)].max() if torch.isfinite(x).any() else float('nan'),x.detach().float()[torch.isfinite(x)].mean() if torch.isfinite(x).any() else float('nan')],device='cuda') for x in values]);records[name]={'dtype':str(values[0].dtype),'shape':['chunked',*list(values[0].shape)],'finite':all(bool(torch.isfinite(x).all()) for x in values),'nonfinite_count':sum(int((~torch.isfinite(x)).sum()) for x in values),'min':float(merged[:,0].min()),'max':float(merged[:,1].max()),'mean':float(merged[:,2].mean()),'std':None}
  aggregate('raw_QK_T',raw_stats);aggregate('scaled_attention_logits',scaled_stats);aggregate('boundary_biased_attention_logits',biased_stats);aggregate('softmax_output',softmax_stats)
  attended=torch.cat(outputs,2).transpose(-1,-2).reshape(b,c,d,h,w);record('attention_output',attended);projected=attn.output_projection(attended);record('attention_output_projection',projected);residual=feature+torch.tanh(attn.beta_boundary)*projected;record('residual_feature',residual)
  delta_low=model.delta_projection(residual);record('delta_ET_low_resolution',delta_low);delta=torch.nn.functional.interpolate(delta_low,size=base.shape[2:],mode='trilinear',align_corners=False);record('delta_ET',delta);final_et=base[:,:1]+torch.tanh(model.gamma_boundary)*delta;record('final_ET_logit',final_et);logits=torch.cat((final_et,base[:,1:]),1);loss=criterion(logits,target);record('Dice_loss',loss)
 ordered=['ET_feature_input','boundary_carrier_S','Gx','Gy','Gz','G_raw','G','boundary_map_B','Q','K','V','raw_QK_T','scaled_attention_logits','boundary_biased_attention_logits','softmax_output','attention_output','attention_output_projection','residual_feature','delta_ET_low_resolution','delta_ET','final_ET_logit','Dice_loss']
 first=next((name for name in ordered if not records[name]['finite']),first)
 report={'status':'reproduced' if first else 'not_reproduced','first_nonfinite_tensor':first,'subject':batch['subject'][0],'scanned_augmented_batches':scanned,'epoch0':epoch0,'tensors':records,'B9star_sha256':sha(B9_CKPT),'test_scans_accessed':0}
 write_json(RESULT/'numerical_failure_diagnosis.json',report);print(json.dumps(report,indent=2),flush=True);return report
def dry_run(a):
 before=verify_sources(); b1.seed_everything(SEED); model=load_model(); opt=create_optimizer(model); scaler=torch.amp.GradScaler('cuda'); criterion=b1.loss_function(); train_t,eval_t,_,post=get_transformations((224,224,144)); train,_=b1.load_split('train'); val,_=b1.load_split('val')
 real=[]
 for i in range(5):
  batch=next(iter(b1.make_loader(val,eval_t,i,i+1,a.num_workers,False))); real.append(preservation(model,batch['image'].cuda()))
 batch=next(iter(b1.make_loader(train,train_t,0,1,a.num_workers,True))); image,target=batch['image'].cuda(),batch['label'].cuda(); torch.cuda.reset_peak_memory_stats(); set_train_mode(model); opt.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda'): loss=criterion(model(image),target)
 scaler.scale(loss).backward(); amp=finish_amp_step(model,opt,scaler,1.0); gamma_after=float(model.gamma_boundary.detach())
 opt.zero_grad(set_to_none=True); model.boundary_attention.alpha_boundary.data.fill_(.01)
 with torch.amp.autocast('cuda'): probe=criterion(model(image),target)
 scaler.scale(probe).backward(); scaler.unscale_(opt)
 sobel_norm=grad_norm([getattr(model.boundary_attention.boundary,f'conv_sobel_{x}').weight for x in 'xyz']); attention_norm=grad_norm(model.boundary_attention.qkv.parameters())
 if sobel_norm<=0 or attention_norm<=0: raise RuntimeError('B11 new path failed gradient probe')
 multiplier=lr_multiplier(1,MAX_EPOCHS,0,'cosine'); [g.update(lr=base*multiplier) for base,g in zip((NEW_LR,EXISTING_ET_LR),opt.param_groups)]
 temp=Path('/tmp/b11_dry_checkpoint.pth'); torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'epoch':1},temp); restored=load_model(); restored_opt=create_optimizer(restored); payload=torch.load(temp,weights_only=False); restored.load_state_dict(payload['model']); restored_opt.load_state_dict(payload['optimizer']); temp.unlink()
 report={'status':'PASS','loss':float(loss),'five_real_validation_max_abs_differences':real,'boundary_stats':model.boundary_attention.boundary.last_stats,'alpha_boundary':float(model.boundary_attention.alpha_boundary),'gamma_boundary_after_step':gamma_after,'sobel_gradient_norm':sobel_norm,'attention_projection_gradient_norm':attention_norm,'peak_allocated_vram_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_vram_bytes':torch.cuda.max_memory_reserved(),'optimizer_step_skipped':amp['optimizer_step_skipped'],'checkpoint_reload':True,'test_scans_accessed':0,'B9star_hash_unchanged':before==verify_sources()}
 write_json(RESULT/'dry_run.json',report); emit('dry_run=PASS '+json.dumps(report,sort_keys=True))
def repair_validate(a):
 before=verify_sources(); crash_log=RESULT/'process.log'; archived=RESULT/'process_pre_fp32_fix.log'
 if crash_log.exists() and not archived.exists():shutil.copy2(crash_log,archived)
 provenance=json.loads((RESULT/'provenance.json').read_text());provenance['numerical_repair']='run_001 initially aborted before optimizer update due to FP16 non-finite attention; numerical implementation was repaired using FP32 computation without changing the scientific method.';provenance['pre_fix_crash_log']=str(archived);write_json(RESULT/'provenance.json',provenance)
 b1.seed_everything(SEED);model=load_model();criterion=b1.loss_function();train_t,eval_t,_,post=get_transformations((224,224,144));train_data,_=b1.load_split('train');val_data,_=b1.load_split('val')
 epoch0=validate(model,val_data,eval_t,post,criterion,a.num_workers,a.ministep);delta={k:epoch0[k]-B9M[k] for k in ('ET','TC','WT','Mean','small_ET')};baseline_pass=max(abs(x) for x in delta.values())<=1e-4
 if not baseline_pass:raise RuntimeError(f'FP32 repair broke baseline reproduction: {delta}')
 optimizer=create_optimizer(model);scaler=torch.amp.GradScaler('cuda');multiplier=lr_multiplier(1,MAX_EPOCHS,0,'cosine');[g.update(lr=base*multiplier) for base,g in zip((NEW_LR,EXISTING_ET_LR),optimizer.param_groups)];model.debug_finite_checks=True;torch.cuda.reset_peak_memory_stats();bounds=np.linspace(0,len(train_data),a.ministep).astype(int);rows=[];max_grad={'sobel':0.,'qkv':0.,'alpha':0.,'gamma':0.,'existing_et':0.};overflows=skips=0
 loader=b1.make_loader(train_data,train_t,bounds[0],bounds[1],a.num_workers,True)
 for index,batch in enumerate(loader):
  if index>=11:break
  image,target=batch['image'].cuda(),batch['label'].cuda();set_train_mode(model);optimizer.zero_grad(set_to_none=True)
  with torch.amp.autocast('cuda'):loss=criterion(model(image),target)
  if not torch.isfinite(loss):raise RuntimeError(f'FP32 stress loss non-finite at batch {index}')
  scaler.scale(loss).backward();amp=finish_amp_step(model,optimizer,scaler,1.0);overflows+=int(amp['amp_overflow']);skips+=int(amp['optimizer_step_skipped'])
  sobel=[getattr(model.boundary_attention.boundary,f'conv_sobel_{x}').weight for x in 'xyz'];max_grad['sobel']=max(max_grad['sobel'],grad_norm(sobel));max_grad['qkv']=max(max_grad['qkv'],grad_norm(model.boundary_attention.qkv.parameters()));max_grad['alpha']=max(max_grad['alpha'],grad_norm([model.boundary_attention.alpha_boundary]));max_grad['gamma']=max(max_grad['gamma'],grad_norm([model.gamma_boundary]));max_grad['existing_et']=max(max_grad['existing_et'],grad_norm(model.b9star.regional_et.parameters()))
  rows.append({'batch':index,'subject':batch['subject'][0],'loss':float(loss),'finite':True,'optimizer_skipped':amp['optimizer_step_skipped'],**model.boundary_attention.last_numerical_stats,'gradient_norm':amp['unclipped_gradient_norm']})
 if len(rows)!=11 or any(value<=0 for value in max_grad.values()):raise RuntimeError(f'FP32 stress/gradient validation failed: batches={len(rows)} gradients={max_grad}')
 temp=Path('/tmp/b11_fp32_repair_checkpoint.pth');torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),'scheduler_epoch':1},temp);restored=load_model();restored_optimizer=create_optimizer(restored);payload=torch.load(temp,weights_only=False);restored.load_state_dict(payload['model']);restored_optimizer.load_state_dict(payload['optimizer']);temp.unlink()
 after=verify_sources();report={'status':'PASS','first_nonfinite_tensor_observed':'Dice_loss in aborted run; exact upstream tensor was not reproducible across 34 mirrored augmented batches','root_cause':'FP16 attention had inadequate numerical margin (Q/K about ±100; scaled logits up to ±1512); Q/K/V generation and complete attention now run in FP32','fp32_attention_enabled':True,'baseline_reproduction':'PASS','epoch0':epoch0,'epoch0_delta':delta,'stress_batches_finite':f'{len(rows)}/{len(rows)}','stress_batches':rows,'gradient_flow':'PASS','maximum_gradient_norms':max_grad,'amp_overflows':overflows,'optimizer_steps_skipped':skips,'scheduler_epoch':1,'checkpoint_reload':True,'peak_allocated_vram_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_vram_bytes':torch.cuda.max_memory_reserved(),'B9star_SHA_unchanged':before==after,'B9star_sha256':after['checkpoint_sha256'],'test_scans_accessed':0}
 write_json(RESULT/'numerical_repair_validation.json',report);write_json(RESULT/'epoch0_validation_post_fp32_fix.json',{**epoch0,'delta_vs_B9star':delta});print('B11 NUMERICAL REPAIR',flush=True);print('First non-finite tensor = '+report['first_nonfinite_tensor_observed'],flush=True);print('Root cause = '+report['root_cause'],flush=True);print('FP32 attention = enabled',flush=True);print('Baseline reproduction = PASS',flush=True);print(f'Stress batches finite = {len(rows)}/{len(rows)}',flush=True);print('Gradient flow = PASS',flush=True);print('B9* SHA unchanged = YES',flush=True);print('Test scans accessed = 0',flush=True);print(f'Peak VRAM = {report["peak_reserved_vram_bytes"]}',flush=True);return report
def save(path,model,opt,scaler,epoch,metrics,best_epoch,best_mean_epoch,consecutive):
 payload={'format':'LETR-Seg-B11-Boundary-Attention-v1','epoch':epoch,'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'grad_scaler_state_dict':scaler.state_dict(),'metrics':metrics,'best_epoch':best_epoch,'best_mean_epoch':best_mean_epoch,'consecutive_amp_overflows':consecutive,'B9star_sha256':B9_CKPT_SHA,'split_sha256':SPLIT_SHA,'test_scans_accessed':0}
 tmp=path.with_suffix('.pth.tmp'); torch.save(payload,tmp); tmp.replace(path)
def append(path,row):
 exists=path.exists()
 with path.open('a',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(row));
  if not exists:w.writeheader()
  w.writerow(row)
def better(c,b,ce,be):
 if c['Mean']<MEAN_FLOOR:return False
 if b['Mean']<MEAN_FLOOR:return True
 if c['ET']>b['ET']+.0002:return True
 if abs(c['ET']-b['ET'])<=.0002:
  if c['Mean']>b['Mean']:return True
  if c['Mean']==b['Mean'] and c['small_ET']>b['small_ET']:return True
  if c['Mean']==b['Mean'] and c['small_ET']==b['small_ET'] and ce<be:return True
 return False
def detailed(model,val,transform,post,workers,ministep):
 reference=load_b9(); rows=[]; totals={k:{'tp':0,'fp':0,'fn':0,'hd':[],'surface':[]} for k in ('B9star','B11')}; boundaries=np.linspace(0,len(val),ministep).astype(int); cats=category_map(); model.eval(); reference.eval()
 with torch.no_grad():
  for c in range(len(boundaries)-1):
   for batch in b1.make_loader(val,transform,boundaries[c],boundaries[c+1],workers,False):
    image,target=batch['image'].cuda(),batch['label'].cuda(); preds={k:[post(x) for x in decollate_batch(inference(image,'cuda',m))] for k,m in (('B9star',reference),('B11',model))}; truth=target[0,0].cpu().bool(); row={'case_ID':batch['subject'][0],'ET_volume':int(truth.sum()),'ET_size':cats[batch['subject'][0]]}
    for key in preds:
     p=preds[key][0][0].cpu().bool(); row[key+'_ET_Dice']=b1.binary_dice(p,truth); tp=int((p&truth).sum()); fp=int((p&~truth).sum()); fn=int((~p&truth).sum()); totals[key]['tp']+=tp;totals[key]['fp']+=fp;totals[key]['fn']+=fn; hd,surface=b9.b9_surface_metrics(p,truth); totals[key]['hd'].append(hd);totals[key]['surface'].append(surface); row[key+'_HD95']=hd;row[key+'_SurfaceDice2mm']=surface
    row['B11_minus_B9star_ET']=row['B11_ET_Dice']-row['B9star_ET_Dice']; rows.append(row)
 with (RESULT/'per_case_best.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 out={'tie_tolerance':TIE_TOLERANCE,'wins':sum(r['B11_minus_B9star_ET']>TIE_TOLERANCE for r in rows),'ties':sum(abs(r['B11_minus_B9star_ET'])<=TIE_TOLERANCE for r in rows),'losses':sum(r['B11_minus_B9star_ET']<-TIE_TOLERANCE for r in rows)}
 for key,t in totals.items(): out[key]={'precision':t['tp']/(t['tp']+t['fp']),'recall':t['tp']/(t['tp']+t['fn']),'HD95_mean':float(np.mean(t['hd'])),'SurfaceDice2mm_mean':float(np.mean(t['surface']))}
 return out
def correlations():
 with (RESULT/'epoch_metrics.csv').open(newline='') as f:rows=list(csv.DictReader(f))
 def corr(a,b):
  x=np.array([float(r[a]) for r in rows]);y=np.array([float(r[b]) for r in rows]);return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and x.std()>0 and y.std()>0 else float('nan')
 return {f'{x}_vs_ET':corr(x,'ET') for x in ('gamma_boundary','alpha_boundary','boundary_mean','boundary_p95','small_ET','epoch')}
def train(a):
 if not json.loads((RESULT/'dry_run.json').read_text())['status']=='PASS':raise RuntimeError('Dry-run required')
 if (RESULT/'epoch_metrics.csv').exists() and not a.resume_from:raise RuntimeError('Refusing to overwrite B11 history')
 before=verify_sources(); b1.seed_everything(SEED); train_t,eval_t,_,post=get_transformations((224,224,144));criterion=b1.loss_function(); train_data,_=b1.load_split('train');val_data,_=b1.load_split('val'); model=load_model();opt=create_optimizer(model);scaler=torch.amp.GradScaler('cuda')
 epoch0=validate(model,val_data,eval_t,post,criterion,a.num_workers,a.ministep); delta={k:epoch0[k]-B9M[k] for k in ('ET','TC','WT','Mean','small_ET')}
 if max(abs(x) for x in delta.values())>1e-4:raise RuntimeError(f'Material epoch-0 mismatch {delta}')
 write_json(RESULT/'epoch0_validation.json',{**epoch0,'delta_vs_B9star':delta});best=dict(epoch0);best_mean=dict(epoch0);best_epoch=best_mean_epoch=0;last_improvement=0;start=1;consecutive=overflows_total=skips_total=0;times=[]
 save(CHECKPOINTS/'best_et.pth',model,opt,scaler,0,epoch0,0,0,0);save(CHECKPOINTS/'best_mean.pth',model,opt,scaler,0,epoch0,0,0,0)
 if a.resume_from:
  payload=torch.load(a.resume_from,map_location='cpu',weights_only=False);model.load_state_dict(payload['model_state_dict']);opt.load_state_dict(payload['optimizer_state_dict']);scaler.load_state_dict(payload['grad_scaler_state_dict']);start=payload['epoch']+1;consecutive=payload.get('consecutive_amp_overflows',0)
 emit(f'B11 start epoch0 ET={epoch0["ET"]:.8f} TC={epoch0["TC"]:.8f} WT={epoch0["WT"]:.8f} mean={epoch0["Mean"]:.8f} small={epoch0["small_ET"]:.8f}')
 stopped='maximum_epochs';epoch=start-1
 for epoch in range(start,MAX_EPOCHS+1):
  began=time.perf_counter();mult=lr_multiplier(epoch,MAX_EPOCHS,0,'cosine');[g.update(lr=base*mult) for base,g in zip((NEW_LR,EXISTING_ET_LR),opt.param_groups)];set_train_mode(model);torch.cuda.reset_peak_memory_stats();loss_sum=steps=of=sk=0;norms=[]
  bounds=np.linspace(0,len(train_data),a.ministep).astype(int)
  for c in range(len(bounds)-1):
   for batch in b1.make_loader(train_data,train_t,bounds[c],bounds[c+1],a.num_workers,True):
    image,target=batch['image'].cuda(),batch['label'].cuda();opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda'):loss=criterion(model(image),target)
    if not torch.isfinite(loss):raise RuntimeError('Non-finite B11 loss')
    scaler.scale(loss).backward()
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):raise RuntimeError('Gradient reached frozen parameter')
    amp=finish_amp_step(model,opt,scaler,1.,consecutive);consecutive=amp['consecutive_overflows'];of+=int(amp['amp_overflow']);sk+=int(amp['optimizer_step_skipped']);loss_sum+=float(loss);steps+=1
    if amp['unclipped_gradient_norm'] is not None:norms.append(amp['unclipped_gradient_norm'])
  if steps!=792:raise RuntimeError(f'Exposure mismatch {steps}')
  metrics=validate(model,val_data,eval_t,post,criterion,a.num_workers,a.ministep);improved=better(metrics,best,epoch,best_epoch)
  if improved:best=dict(metrics);best_epoch=last_improvement=epoch;save(CHECKPOINTS/'best_et.pth',model,opt,scaler,epoch,metrics,best_epoch,best_mean_epoch,consecutive)
  if metrics['Mean']>best_mean['Mean']:best_mean=dict(metrics);best_mean_epoch=epoch;save(CHECKPOINTS/'best_mean.pth',model,opt,scaler,epoch,metrics,best_epoch,best_mean_epoch,consecutive)
  seconds=time.perf_counter()-began;times.append(seconds);overflows_total+=of;skips_total+=sk;no_improve=epoch-last_improvement;allowed=epoch>=MIN_EPOCH
  row={'epoch':epoch,'train_loss':loss_sum/steps,**metrics,'alpha_boundary':float(model.boundary_attention.alpha_boundary.detach()),'beta_boundary':float(model.boundary_attention.beta_boundary.detach()),'gamma_boundary':float(model.gamma_boundary.detach()),'new_lr':opt.param_groups[0]['lr'],'existing_lr':opt.param_groups[1]['lr'],'gradient_norm':float(np.mean(norms)) if norms else float('nan'),'overflows':of,'skipped_steps':sk,'seconds':seconds,'peak_allocated_vram_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_vram_bytes':torch.cuda.max_memory_reserved(),'best_epoch':best_epoch,'best_ET':best['ET'],'epochs_without_improvement':no_improve,'patience':PATIENCE,'minimum_epoch':MIN_EPOCH,'early_stop_allowed':allowed};append(RESULT/'epoch_metrics.csv',row);save(CHECKPOINTS/'last.pth',model,opt,scaler,epoch,metrics,best_epoch,best_mean_epoch,consecutive)
  emit(f'epoch={epoch} ET={metrics["ET"]:.8f} TC={metrics["TC"]:.8f} WT={metrics["WT"]:.8f} mean={metrics["Mean"]:.8f} small={metrics["small_ET"]:.8f} alpha_boundary={row["alpha_boundary"]:.8f} gamma_boundary={row["gamma_boundary"]:.8f} Bmean={metrics["boundary_mean"]:.6f} Bp95={metrics["boundary_p95"]:.6f} best_epoch={best_epoch} best_ET={best["ET"]:.8f} no_improve={no_improve} patience={PATIENCE} min_epoch={MIN_EPOCH} stop_allowed={allowed} seconds={seconds:.1f}')
  emit(f'lr_new={row["new_lr"]:.12g} lr_existing={row["existing_lr"]:.12g} grad_norm={row["gradient_norm"]:.6g} overflows={of} peak_vram={row["peak_reserved_vram_bytes"]}')
  if allowed and no_improve>=PATIENCE:stopped='early_stopping';break
 payload=torch.load(CHECKPOINTS/'best_et.pth',map_location='cpu',weights_only=False);model.load_state_dict(payload['model_state_dict']);analysis=detailed(model,val_data,eval_t,post,a.num_workers,a.ministep);write_json(RESULT/'per_case_analysis.json',analysis);corr=correlations();write_json(RESULT/'negative_trend_correlations.json',corr);after=verify_sources();write_json(RESULT/'b9star_integrity_after.json',after)
 summary={'status':'completed','best_epoch':best_epoch,'best_mean_epoch':best_mean_epoch,'stop_epoch':epoch,'stopped_by':stopped,'ET':best['ET'],'TC':best['TC'],'WT':best['WT'],'Mean':best['Mean'],'small_ET':best['small_ET'],'medium_ET':best['medium_ET'],'large_ET':best['large_ET'],'delta_B11_minus_B9star':{k:best[k]-B9M[k] for k in ('ET','TC','WT','Mean','small_ET')},'minimum_success':best['ET']>B9M['ET'] and best['Mean']>=MEAN_FLOOR,'ET_at_least_0.8975':best['ET']>=.8975,'ET_at_least_0.9000':best['ET']>=.9,'Mean_at_least_B9star':best['Mean']>=B9M['Mean'],'Mean_feasible':best['Mean']>=MEAN_FLOOR,'small_ET_above_B9star':best['small_ET']>B9M['small_ET'],'boundary_analysis':analysis,'correlations':corr,'training_time_seconds':float(sum(times)),'amp_overflow_steps':overflows_total,'optimizer_steps_skipped':skips_total,'B9star_hash_unchanged':before==after,'test_scans_accessed':0,'current_champion':'B11' if best['ET']>B9M['ET'] and best['Mean']>=MEAN_FLOOR else 'B9*'};write_json(RESULT/'summary.json',summary);report(summary);emit('B11 COMPLETE '+json.dumps(summary,sort_keys=True));return summary
def report(s):
 a=s['boundary_analysis'];decision='B11 replaces B9* as current champion.' if s['current_champion']=='B11' else 'B11 did not replace B9*. B9* remains the current champion.'
 text=f'''# B11 — ET-Specific Learnable Boundary-Aware Attention

## Source and adaptation
Khamzaev et al., *Hybrid Transformer–CNN with Boundary-Aware Attention for Accurate Multi-Modal Brain Tumor Segmentation*, BioMedInformatics 6(4), 46 (2026), DOI 10.3390/biomedinformatics6040046. The paper reports ET 0.834→0.841 after boundary attention. No verified official implementation was used. Paper-derived: learnable Sobel-like 3-D boundaries and four-head boundary-biased Q/K/V attention. Adaptations: key-position broadcast, exact query-chunked global attention, B9* ET-only residual, beta=0.1 and final gamma=0.

## Integrity and architecture
B9*: `{B9_CKPT}`; SHA before/after `{B9_CKPT_SHA}` / `{B9_CKPT_SHA}`; unchanged YES. Selected feature `[1,128,28,28,18]`, N={TOKEN_COUNT}, heads=4, head dimension=32, query chunk={QUERY_CHUNK}. Full FP16 attention logits would require {2*NUM_HEADS*TOKEN_COUNT*TOKEN_COUNT/1e9:.3f} GB. Test scans accessed: 0.

## Results
| Model | ET | TC | WT | Mean | Small ET |
|---|---:|---:|---:|---:|---:|
| B0 | 0.878922 | 0.911577 | 0.914963 | 0.901821 | — |
| B1 | 0.885171 | 0.911577 | 0.914963 | 0.903904 | — |
| B7 | 0.887019 | 0.918968 | 0.921281 | 0.909090 | — |
| B9 | 0.892721 | 0.920319 | 0.921424 | 0.911488 | 0.833535 |
| B9* | {B9M['ET']:.8f} | {B9M['TC']:.8f} | {B9M['WT']:.8f} | {B9M['Mean']:.8f} | {B9M['small_ET']:.8f} |
| B10 (epoch 0) | {B9M['ET']:.8f} | {B9M['TC']:.8f} | {B9M['WT']:.8f} | {B9M['Mean']:.8f} | {B9M['small_ET']:.8f} |
| B11 | {s['ET']:.8f} | {s['TC']:.8f} | {s['WT']:.8f} | {s['Mean']:.8f} | {s['small_ET']:.8f} |

Best/stop epoch: {s['best_epoch']} / {s['stop_epoch']}. AdamW LRs {NEW_LR}/{EXISTING_ET_LR}, WD {WEIGHT_DECAY}, cosine, seed 3, AMP overflows {s['amp_overflow_steps']}.

## Boundary and per-case analysis
Wins/ties/losses: {a['wins']}/{a['ties']}/{a['losses']} (tie tolerance {TIE_TOLERANCE}). B9* vs B11 Surface Dice@2mm: {a['B9star']['SurfaceDice2mm_mean']} / {a['B11']['SurfaceDice2mm_mean']}. HD95: {a['B9star']['HD95_mean']} / {a['B11']['HD95_mean']}. Precision: {a['B9star']['precision']} / {a['B11']['precision']}. Recall: {a['B9star']['recall']} / {a['B11']['recall']}.

## Decision
{decision}

ET > B9*: {'yes' if s['ET']>B9M['ET'] else 'no'}; ET >= 0.8975: {'yes' if s['ET_at_least_0.8975'] else 'no'}; ET >= 0.9000: {'yes' if s['ET_at_least_0.9000'] else 'no'}; Mean >= B9*: {'yes' if s['Mean_at_least_B9star'] else 'no'}; Mean feasible: {'yes' if s['Mean_feasible'] else 'no'}; Small ET > B9*: {'yes' if s['small_ET_above_B9star'] else 'no'}; Surface Dice improved: {'yes' if a['B11']['SurfaceDice2mm_mean']>a['B9star']['SurfaceDice2mm_mean'] else 'no'}; HD95 improved: {'yes' if a['B11']['HD95_mean']<a['B9star']['HD95_mean'] else 'no'}; test scans accessed: 0.
''';(RESULT/'final_report.md').write_text(text)
def main():
 a=args()
 if a.stage!='preflight' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
 if a.stage=='preflight':preflight()
 elif a.stage=='diagnose':diagnose(a)
 elif a.stage=='dry-run':dry_run(a)
 elif a.stage=='repair-validate':repair_validate(a)
 else:RESULT.mkdir(parents=True,exist_ok=True);(RESULT/'pid.txt').write_text(str(os.getpid())+'\n');train(a)
if __name__=='__main__':main()
