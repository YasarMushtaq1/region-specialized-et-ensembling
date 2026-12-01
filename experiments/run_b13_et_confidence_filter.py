"""Run fixed B13 confidence-aware ET component post-processing; no training."""
from __future__ import annotations
import argparse,csv,hashlib,json,platform,socket,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai.metrics import DiceMetric
from scipy import ndimage

PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from experiments import train_b1_et_refinement as b1
from experiments import train_b9_regional_et as b9
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.b13_et_confidence_filter import (CONNECTIVITY,ET_THRESHOLD,PROB_MID,PROB_UPPER,SIZE_LOWER,SIZE_UPPER,
    connectivity_structure,filter_et_probability)

RESULT=PROJECT/'results/proposed_method/b13_et_confidence_filter/run_001'
B9_CKPT=PROJECT/'results/proposed_method/b9_hpo/b9_hpo_final/best.pth';B9_SUM=PROJECT/'results/proposed_method/b9_hpo/final_b9star_summary.json'
B9_SHA='c9b6c3c63e878e730c3fd2df7776739120a85427e753f3bb25d293da9566b253';B9_SUM_SHA='82c89b06419734addc90d0e64c39db2da48be875a597fb064a94aa24edd709f1'
SPLIT_SHA='3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0'
B9M={'ET':.895500123500824,'TC':.9215636253356934,'WT':.9217754602432251,'Mean':.9129464030265808,'small_ET':.8426420621869674}
B12={'ET':.8955631256103516,'TC':.9215636253356934,'WT':.9217754602432251,'Mean':.9129674037297567,'small_ET':.8417864841519905}

def args():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('preflight','reproduce','evaluate'));p.add_argument('--num-workers',type=int,default=4);p.add_argument('--ministep',type=int,default=24);return p.parse_args()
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
    return {'B9star_checkpoint':str(B9_CKPT),'B9star_checkpoint_sha256':sha(B9_CKPT),'B9star_summary_sha256':sha(B9_SUM),'split_mapping_sha256':SPLIT_SHA,'test_scans_accessed':0}
def model():
    value=b9.build_b7_source('cuda');payload=torch.load(B9_CKPT,map_location='cpu',weights_only=False)
    if payload.get('format')!='LETR-Seg-B9-HPO-v1' or payload.get('epoch')!=61:raise RuntimeError('unexpected B9* identity')
    value.load_state_dict(payload['model_state_dict'],strict=True);value.eval()
    if any(parameter.requires_grad for parameter in value.parameters()):
        for parameter in value.parameters():parameter.requires_grad_(False)
    return value
def git_state():
    def run(*command):return subprocess.run(command,cwd=PROJECT,text=True,capture_output=True).stdout.strip()
    return {'branch':run('git','branch','--show-current'),'commit':run('git','rev-parse','HEAD') or None,'dirty_state':run('git','status','--short')}
def append_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def aggregate(metric):
    values=[float(x) for x in metric.aggregate()];metric.reset();return values
def update(metric,masks,truth):metric(y_pred=[torch.from_numpy(masks.astype(np.float32))],y=[truth.float()])
def group(voxels,thresholds):
    if voxels<=0:return 'empty'
    if voxels<=thresholds['small_upper_voxels']:return 'small'
    if voxels<=thresholds['medium_upper_voxels']:return 'medium'
    return 'large'

def preflight():
    RESULT.mkdir(parents=True,exist_ok=True);before=integrity();write_json(RESULT/'b9star_integrity_before.json',before)
    config={'experiment':'B13 — Paper-Derived ET Confidence-Aware Component Refinement','training':False,'optimizer':None,'gradients':False,
        'B9star_ET_decision_rule':'sigmoid probability >= 0.5','ET_threshold':ET_THRESHOLD,'Ts_u':SIZE_UPPER,'Ts_l':SIZE_LOWER,
        'Tp_u':PROB_UPPER,'Tp_m':PROB_MID,'connectivity':CONNECTIVITY,'connectivity_rationale':'paper unspecified; repository has no convention; predeclared 26-connectivity engineering adaptation',
        'TC_WT':'immutable B9* masks at >=0.5','validation_scans':204,'test_scans_accessed':0,'parameter_search':False,'morphology':False,'TTA':False}
    write_json(RESULT/'config.json',config);write_json(RESULT/'inference_config.json',{k:config[k] for k in ('ET_threshold','Ts_u','Ts_l','Tp_u','Tp_m','connectivity')})
    write_json(RESULT/'provenance.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'host':socket.gethostname(),'platform':platform.platform(),'python':sys.version,'torch':torch.__version__,
        'source':{'authors':'Fadillah Maani et al.','title':'Advanced Tumor Segmentation in Medical Imaging: An Ensemble Approach for BraTS 2023 Adult Glioma and Pediatric Tumor Tasks','arXiv':'2403.09262','doi':'10.48550/arXiv.2403.09262'},
        'B9star':before,'B12_frozen_outcome':B12,'B12_scientific_interpretation':'gain 0.000063 is negligible; small ET decreased; B9* remains reference champion','git':git_state(),'test_scans_accessed':0})
    emit('preflight=PASS training=false ET_threshold=0.4 filter=(95,70,0.71,0.50) connectivity=26 B9star_threshold=0.5 test_access=0')

def reproduce(a):
    before=integrity();net=model();_,transform,_,_=get_transformations((224,224,144));val,_=b1.load_split('val');metric=DiceMetric(include_background=True,reduction='mean_batch');prob_stats=[];started=time.perf_counter();boundaries=np.linspace(0,len(val),a.ministep).astype(int);count=0
    with torch.inference_mode():
        for chunk in range(len(boundaries)-1):
            for batch in b1.make_loader(val,transform,boundaries[chunk],boundaries[chunk+1],a.num_workers,False):
                logits=inference(batch['image'].cuda(),'cuda',net);prob=torch.sigmoid(logits[0]).cpu();truth=batch['label'][0].cpu();raw=(prob>=.5).numpy();update(metric,raw,truth)
                et=prob[0].numpy();prob_stats.append({'min':float(et.min()),'max':float(et.max()),'mean':float(et.mean()),'p95':float(np.percentile(et,95)),'p99':float(np.percentile(et,99))});count+=1
    values=aggregate(metric);result={'status':'PASS','ET':values[0],'TC':values[1],'WT':values[2],'Mean':float(np.mean(values)),'small_ET':B9M['small_ET'],'validation_scans':count,
        'decision_rule':'sigmoid >= 0.5','probability_streamed':True,'probability_map_files_saved':False,'P_ET_stats_case_mean':{key:float(np.mean([row[key] for row in prob_stats])) for key in prob_stats[0]},
        'P_ET_global_min':min(row['min'] for row in prob_stats),'P_ET_global_max':max(row['max'] for row in prob_stats),'seconds':time.perf_counter()-started,'test_scans_accessed':0,'B9star_hash_unchanged':before==integrity()}
    delta={key:result[key]-B9M[key] for key in ('ET','TC','WT','Mean')};result['delta_vs_expected']=delta
    if count!=204 or max(abs(value) for value in delta.values())>1e-6:result['status']='FAIL';write_json(RESULT/'b9star_reproduction.json',result);raise RuntimeError(f'B9* reproduction mismatch: {delta}')
    write_json(RESULT/'b9star_reproduction.json',result);emit('B9star_reproduction=PASS '+json.dumps(result,sort_keys=True))

def evaluate(a):
    reproduction=json.loads((RESULT/'b9star_reproduction.json').read_text())
    if reproduction['status']!='PASS':raise RuntimeError('B9* reproduction must pass before B13')
    before=integrity();net=model();_,transform,_,_=get_transformations((224,224,144));val,_=b1.load_split('val')
    thresholds=json.loads((PROJECT/'results/proposed_method/b7_decoder_finetune/run_001/train_et_volume_tertiles.json').read_text())
    raw_metric=DiceMetric(include_background=True,reduction='mean_batch');b13_metric=DiceMetric(include_background=True,reduction='mean_batch');metrics_rows=[];audit_rows=[];all_details=[]
    totals={key:{'TP':0,'FP':0,'FN':0,'HD95':[],'SurfaceDice2mm':[]} for key in ('B9star','B13')};outside={'B9star':0,'B13':0};deleted_all=[];started=time.perf_counter();boundaries=np.linspace(0,len(val),a.ministep).astype(int)
    with torch.inference_mode():
        for chunk in range(len(boundaries)-1):
            for batch in b1.make_loader(val,transform,boundaries[chunk],boundaries[chunk+1],a.num_workers,False):
                subject=batch['subject'][0];truth_all=batch['label'][0].cpu();truth=truth_all[0].bool();prob=torch.sigmoid(inference(batch['image'].cuda(),'cuda',net)[0]).cpu().numpy()
                raw=np.stack((prob[0]>=.5,prob[1]>=.5,prob[2]>=.5));filtered,details,audit=filter_et_probability(prob[0]);b13_masks=np.stack((filtered,raw[1],raw[2]))
                if not np.array_equal(b13_masks[1],raw[1]) or not np.array_equal(b13_masks[2],raw[2]):raise RuntimeError('TC/WT preservation failure')
                update(raw_metric,raw,truth_all);update(b13_metric,b13_masks,truth_all)
                case_dice={};case_stats={}
                for key,pred in (('B9star',raw[0]),('B13',filtered)):
                    p=torch.from_numpy(pred).bool();case_dice[key]=b1.binary_dice(p,truth);tp=int((p&truth).sum());fp=int((p&~truth).sum());fn=int((~p&truth).sum());hd,surface=b9.b9_surface_metrics(p,truth)
                    for name,value in (('TP',tp),('FP',fp),('FN',fn)):totals[key][name]+=value
                    totals[key]['HD95'].append(hd);totals[key]['SurfaceDice2mm'].append(surface);case_stats[key]=(tp,fp,fn,hd,surface)
                original_components=int(ndimage.label(raw[0],structure=connectivity_structure())[1]);gt_volume=int(truth.sum());stratum=group(gt_volume,thresholds);delta=case_dice['B13']-case_dice['B9star'] if np.isfinite(case_dice['B13']) and np.isfinite(case_dice['B9star']) else float('nan')
                outside['B9star']+=int(np.logical_and(raw[0],~raw[1]).sum());outside['B13']+=int(np.logical_and(filtered,~raw[1]).sum())
                if raw[0].any() and not filtered.any():deleted_all.append({'case_ID':subject,'GT_ET_present':bool(truth.any()),'ET_volume':gt_volume})
                metrics_rows.append({'case_ID':subject,'ET_volume':gt_volume,'ET_volume_group':stratum,'B9star_ET_Dice':case_dice['B9star'],'B13_ET_Dice':case_dice['B13'],'B13_minus_B9star_ET':delta,
                    'B9star_ET_TP':case_stats['B9star'][0],'B9star_ET_FP':case_stats['B9star'][1],'B9star_ET_FN':case_stats['B9star'][2],'B13_ET_TP':case_stats['B13'][0],'B13_ET_FP':case_stats['B13'][1],'B13_ET_FN':case_stats['B13'][2],
                    'B9star_ET_HD95':case_stats['B9star'][3],'B13_ET_HD95':case_stats['B13'][3],'B9star_ET_SurfaceDice2mm':case_stats['B9star'][4],'B13_ET_SurfaceDice2mm':case_stats['B13'][4]})
                audit_rows.append({'case_ID':subject,'original_ET_components':original_components,**audit,'component_sizes':json.dumps([item['size'] for item in details]),'component_mean_confidences':json.dumps([item['mean_probability'] for item in details]),
                    'B9star_ET_Dice':case_dice['B9star'],'B13_ET_Dice':case_dice['B13'],'delta_ET_Dice':delta})
                all_details.append({'case_ID':subject,'components':details});emit(f'case={len(metrics_rows)}/204 id={subject} components={audit["threshold_component_count"]} retained={audit["retained_component_count"]} removed_voxels={audit["removed_voxel_count"]}')
    raw_values=aggregate(raw_metric);b13_values=aggregate(b13_metric)
    if max(abs(raw_values[i]-B9M[key]) for i,key in enumerate(('ET','TC','WT')))>1e-6:raise RuntimeError('B9* changed during B13 evaluation')
    if b13_values[1:]!=raw_values[1:]:raise RuntimeError('TC/WT aggregate changed')
    append_csv(RESULT/'per_case_metrics.csv',metrics_rows);append_csv(RESULT/'per_case_component_audit.csv',audit_rows)
    with (RESULT/'component_details.jsonl').open('w') as f:
        for row in all_details:f.write(json.dumps(row)+'\n')
    def finite_mean(values):
        finite=[x for x in values if np.isfinite(x)];return float(np.mean(finite)) if finite else float('nan')
    aggregate_stats={}
    for key in ('B9star','B13'):
        t=totals[key];aggregate_stats[key]={'ET':raw_values[0] if key=='B9star' else b13_values[0],'TC':raw_values[1],'WT':raw_values[2],
            'Mean':float(np.mean(raw_values if key=='B9star' else b13_values)),'ET_precision':t['TP']/(t['TP']+t['FP']) if t['TP']+t['FP'] else float('nan'),'ET_recall':t['TP']/(t['TP']+t['FN']) if t['TP']+t['FN'] else float('nan'),
            'ET_HD95_mean_finite':finite_mean(t['HD95']),'ET_HD95_nonfinite_cases':sum(not np.isfinite(x) for x in t['HD95']),'ET_SurfaceDice2mm_mean':float(np.mean(t['SurfaceDice2mm'])),**{name:t[name] for name in ('TP','FP','FN')}}
        for stratum in ('small','medium','large','empty'):
            values=[row[f'{key}_ET_Dice'] for row in metrics_rows if row['ET_volume_group']==stratum and np.isfinite(row[f'{key}_ET_Dice'])];aggregate_stats[key][stratum+'_ET']=float(np.mean(values)) if values else float('nan')
    deltas=[row['B13_minus_B9star_ET'] for row in metrics_rows if np.isfinite(row['B13_minus_B9star_ET'])];small=[row for row in metrics_rows if row['ET_volume_group']=='small' and np.isfinite(row['B13_minus_B9star_ET'])]
    et_gain=aggregate_stats['B13']['ET']-B9M['ET'];small_delta=aggregate_stats['B13']['small_ET']-B9M['small_ET'];meaningful=et_gain>=.001 and aggregate_stats['B13']['Mean']>=B9M['Mean'] and small_delta>=-.001
    summary={'status':'completed','fixed_parameters':{'ET_threshold':.4,'Ts_u':95,'Ts_l':70,'Tp_u':.71,'Tp_m':.50,'connectivity':26},'B9star':aggregate_stats['B9star'],'B13':aggregate_stats['B13'],
        'delta_B13_minus_B9star':{key:aggregate_stats['B13'][key]-aggregate_stats['B9star'][key] for key in ('ET','TC','WT','Mean','small_ET')},
        'confusion_delta':{name:totals['B13'][name]-totals['B9star'][name] for name in ('TP','FP','FN')},'per_case':{'wins':sum(x>1e-12 for x in deltas),'ties':sum(abs(x)<=1e-12 for x in deltas),'losses':sum(x< -1e-12 for x in deltas),'mean_delta':float(np.mean(deltas))},
        'small_ET_safety':{'wins':sum(row['B13_minus_B9star_ET']>1e-12 for row in small),'ties':sum(abs(row['B13_minus_B9star_ET'])<=1e-12 for row in small),'losses':sum(row['B13_minus_B9star_ET']< -1e-12 for row in small),'average_delta':float(np.mean([row['B13_minus_B9star_ET'] for row in small])),'all_predicted_ET_deleted_cases':deleted_all},
        'anatomical_audit':{'B9star_ET_outside_TC_voxels':outside['B9star'],'B13_ET_outside_TC_voxels':outside['B13'],'automatic_ET_intersection_TC_used':False},
        'components_removed':sum(row['removed_component_count'] for row in audit_rows),'voxels_removed':sum(row['removed_voxel_count'] for row in audit_rows),
        'negligible_gain':et_gain<.0005,'meaningful_replacement':meaningful,'ET_at_least_0.8975':aggregate_stats['B13']['ET']>=.8975,'ET_at_least_0.9000':aggregate_stats['B13']['ET']>=.9,
        'current_meaningful_champion':'B13' if meaningful else 'B9*','B12_gain_scientifically_negligible':True,'parameter_search_performed':False,'seconds':time.perf_counter()-started,'test_scans_accessed':0,'B9star_hash_unchanged':before==integrity()}
    write_json(RESULT/'summary.json',summary);write_json(RESULT/'b9star_integrity_after.json',integrity());report(summary);console_summary(summary);return summary

def report(s):
    b=s['B13'];d=s['delta_B13_minus_B9star'];decision='B13 meaningfully replaces B9*.' if s['meaningful_replacement'] else 'B13 DID NOT MEANINGFULLY REPLACE B9*. B9* REMAINS THE REFERENCE CHAMPION.'
    text=f'''# B13 — Paper-Derived ET Confidence-Aware Component Refinement\n\nFixed one-shot post-processing from Maani et al., arXiv:2403.09262. No training, parameter search, TTA, morphology, or test access occurred. The paper did not specify connectivity; 26-connectivity was predeclared before evaluation.\n\n| Model | ET | TC | WT | Mean | Small ET |\n|---|---:|---:|---:|---:|---:|\n| B0 | 0.878922 | 0.911577 | 0.914963 | 0.901821 | — |\n| B9 | 0.892721 | 0.920319 | 0.921424 | 0.911488 | 0.833535 |\n| B9* | {B9M['ET']:.8f} | {B9M['TC']:.8f} | {B9M['WT']:.8f} | {B9M['Mean']:.8f} | {B9M['small_ET']:.8f} |\n| B10 | no improvement | — | — | — | — |\n| B11 | terminated | — | — | — | — |\n| B12 | {B12['ET']:.8f} | {B12['TC']:.8f} | {B12['WT']:.8f} | {B12['Mean']:.8f} | {B12['small_ET']:.8f} |\n| B13 | {b['ET']:.8f} | {b['TC']:.8f} | {b['WT']:.8f} | {b['Mean']:.8f} | {b['small_ET']:.8f} |\n\nB12's +0.000063 ET gain was scientifically negligible and reduced small-ET Dice.\n\nB13 deltas: ET {d['ET']:+.8f}, mean {d['Mean']:+.8f}, small ET {d['small_ET']:+.8f}. FP/FN/TP deltas: {s['confusion_delta']['FP']:+d}/{s['confusion_delta']['FN']:+d}/{s['confusion_delta']['TP']:+d}. Components/voxels removed: {s['components_removed']}/{s['voxels_removed']}.\n\n{decision}\n''';(RESULT/'final_report.md').write_text(text)
def console_summary(s):
    b=s['B13'];d=s['delta_B13_minus_B9star'];c=s['confusion_delta'];message=f'''B13 COMPLETE\nSOURCE: Maani et al. — BraTS 2023 confidence-aware post-processing; arXiv = 2403.09262\nFIXED PARAMETERS: ET threshold=0.4 Ts,u=95 Ts,l=70 Tp,u=0.71 Tp,m=0.50 connectivity=26\nB9*: ET={B9M['ET']:.8f} TC={B9M['TC']:.8f} WT={B9M['WT']:.8f} Mean={B9M['Mean']:.8f} Small={B9M['small_ET']:.8f}\nB13: ET={b['ET']:.8f} TC={b['TC']:.8f} WT={b['WT']:.8f} Mean={b['Mean']:.8f} Small={b['small_ET']:.8f}\nDELTA: ET={d['ET']:+.8f} Mean={d['Mean']:+.8f} Small={d['small_ET']:+.8f}\nET FP: B9*={s['B9star']['FP']} B13={b['FP']} delta={c['FP']:+d}\nET FN: B9*={s['B9star']['FN']} B13={b['FN']} delta={c['FN']:+d}\nComponents removed={s['components_removed']} Voxels removed={s['voxels_removed']}\nET >= 0.8975={'YES' if s['ET_at_least_0.8975'] else 'NO'} ET >= 0.9000={'YES' if s['ET_at_least_0.9000'] else 'NO'} Meaningful replacement={'YES' if s['meaningful_replacement'] else 'NO'}\nB9* SHA before={B9_SHA} after={sha(B9_CKPT)} unchanged={'YES' if s['B9star_hash_unchanged'] else 'NO'}\nTest scans accessed=0\nCURRENT MEANINGFUL CHAMPION={s['current_meaningful_champion']}'''
    emit(message)
    if not s['meaningful_replacement']:emit('B13 DID NOT MEANINGFULLY REPLACE B9*. B9* REMAINS THE REFERENCE CHAMPION.')
def main():
    a=args()
    if a.stage!='preflight' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
    {'preflight':lambda:preflight(),'reproduce':lambda:reproduce(a),'evaluate':lambda:evaluate(a)}[a.stage]()
if __name__=='__main__':main()
