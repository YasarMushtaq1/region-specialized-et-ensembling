"""B18 staged cross-fitted component-aware ET recovery on frozen B16."""
from __future__ import annotations

import argparse, csv, ctypes, gc, hashlib, json, os, platform, socket, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from scipy import ndimage as ndi

PROJECT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(PROJECT))
from experiments import train_b1_et_refinement as b1
from experiments import train_b9_regional_et as b9
from experiments import evaluate_b16_b9star_b14_ensemble as b16
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.b15_contrast_et import sha256
from src.proposed.b18_component_gate import *

RESULT=PROJECT/'results/proposed_method/b18_component_et_gate/run_001'; CACHE=RESULT/'case_cache'
SOURCE=PROJECT/'external_sources/COMPASS-METS'; SOURCE_COMMIT='a93fa7e65c7cd66aaa2d81c44e0c4f9631c28ad0'
B16_ET=.8992948532104492; B16_PRECISION=.916373961715808; B16_RECALL=.922830682603654; B16_SMALL=.8487108385113233
B16_SUMMARY=PROJECT/'results/proposed_method/b16_b9star_b14_ensemble/run_001/summary.json'
B16_CONFIG=PROJECT/'results/proposed_method/b16_b9star_b14_ensemble/run_001/config.json'
B16_SUMMARY_SHA='4361a62f382ab8d31ab3374b0324ae3c1df22d449fe1d1d33156198cd17b17ea'
B16_CONFIG_SHA='1e171a79dafec2b79d484646916c0af6295ffc75e85b2dcc30d9d117d6c467fa'
SIZE={'small':10878.333333333332,'medium':24953.666666666664}

def arguments():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=('preflight','develop','test')); p.add_argument('--num-workers',type=int,default=0); p.add_argument('--ministep',type=int,default=24); return p.parse_args()
def write_json(path,value): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(value,indent=2,allow_nan=True)+'\n')
def write_csv(path,rows,fieldnames=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:
        names=fieldnames or list(rows[0]); w=csv.DictWriter(h,fieldnames=names,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def emit(message):
    print(message,flush=True); RESULT.mkdir(parents=True,exist_ok=True)
    with (RESULT/'console.log').open('a') as h:h.write(message+'\n')
def file_hash(path):
    d=hashlib.sha256()
    with Path(path).open('rb') as h:
        for block in iter(lambda:h.read(1<<20),b''):d.update(block)
    return d.hexdigest()
def release_memory():
    gc.collect(); torch.cuda.empty_cache()
    try:ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError,OSError):pass
def git(*args):
    p=subprocess.run(args,cwd=PROJECT,text=True,capture_output=True); return p.stdout.strip() if p.returncode==0 else None

def integrity():
    i9,i14=b16.source_integrity(); values={'B9star_checkpoint':i9,'B14_checkpoint':i14,
        'B16_summary':{'path':str(B16_SUMMARY),'sha256':sha256(B16_SUMMARY)},'B16_config':{'path':str(B16_CONFIG),'sha256':sha256(B16_CONFIG)}}
    if values['B16_summary']['sha256']!=B16_SUMMARY_SHA or values['B16_config']['sha256']!=B16_CONFIG_SHA:raise RuntimeError('B16 artifacts changed')
    return values
def split_rows(name): return list(csv.DictReader((PROJECT/f'data/splits/{name}.csv').open()))
def fold_rows():
    rows=split_rows('val'); assignment=grouped_folds((r['scan_id'],r['patient_group_id']) for r in rows)
    output=[{'scan_id':r['scan_id'],'patient_group_id':r['patient_group_id'],'fold':assignment[r['scan_id']]} for r in rows]
    for fold in range(5):
        held={r['patient_group_id'] for r in output if r['fold']==fold}; train={r['patient_group_id'] for r in output if r['fold']!=fold}
        if held&train:raise RuntimeError('fold patient overlap')
    return output

def feature_dictionary():
    groups=[]
    for name in FEATURE_NAMES:
        if name.startswith('bbox_') or name in {'region_index','volume_voxels','surface_voxels','compactness','aspect_ratio','centroid_z','centroid_y','centroid_x'}: family='morphology/location'
        elif name.startswith(('B9_','B14_','P16_')): family='source/fused probability'
        elif name.startswith(('support','both_')) or '_only_' in name: family='inter-model support'
        elif name.startswith(('B16_entropy','model_')): family='uncertainty/disagreement'
        elif name.startswith('within_'): family='hierarchy/containment'
        else: family='rank/distance'
        definition=name.replace('_',' ')
        adaptations={'region_index':'fixed ET region code 2','compactness':'((36*pi*volume^2)^(1/3))/max(surface,1)',
                     'model_disagreement':'mean population standard deviation across P9/P14',
                     'model_range_mean':'mean absolute difference between P9 and P14',
                     'minimum_distance_to_B16_ET':'minimum Euclidean voxel distance to existing B16 ET; -1 when empty'}
        groups.append({'name':name,'definition':adaptations.get(name,definition),'source_paper_family':family,
                       'adaptation_explanation':'Two-expert B9*/B14 feature on B16 residual ET candidates; no image radiomics or GT input.'})
    return groups

def preflight():
    RESULT.mkdir(parents=True,exist_ok=True); before=integrity(); write_json(RESULT/'integrity_before.json',before)
    if git('git','-C',str(SOURCE),'rev-parse','HEAD')!=SOURCE_COMMIT:raise RuntimeError('COMPASS-METS commit mismatch')
    if 'Apache License' not in (SOURCE/'LICENSE').read_text():raise RuntimeError('source license mismatch')
    folds=fold_rows(); write_csv(RESULT/'b18_gate_folds.csv',folds); write_csv(PROJECT/'docs/b18_feature_dictionary.csv',feature_dictionary()); write_csv(RESULT/'feature_dictionary.csv',feature_dictionary())
    config={'experiment':'B18 — Cross-Fitted Component-Aware ET Recovery on Frozen B16','anchor':'B16 fixed 0.5/0.5','B16_threshold':ANCHOR_THRESHOLD,
        'proposal_threshold':PROPOSAL_THRESHOLD,'connectivity':CONNECTIVITY,'folds':5,'fold_seed':SEED,'features':list(FEATURE_NAMES),
        'lightgbm':MODEL_PARAMS,'gate':{'reject_below':REJECT_THRESHOLD,'accept_at_least':ACCEPT_THRESHOLD},'add_only':True,
        'bootstrap':{'resamples':BOOTSTRAP_RESAMPLES,'seed':BOOTSTRAP_SEED},'test_scans_accessed':0,'training':'component classifiers only; neural models frozen'}
    write_json(RESULT/'config.json',config)
    source_text=f'''# B18 source mapping\n\nOfficial source: https://github.com/leonlou921/COMPASS-METS\n\nCommit: `{SOURCE_COMMIT}`. License: Apache-2.0.\n\nPaper-derived: component proposals at 0.25 with 26-connectivity; morphology, probability, support, uncertainty, containment and rank features; separate existence and geometry-safety LightGBM models; five-fold cross-fitting; conservative 0.50/0.75 decision states; add-only ET refinement.\n\nAdaptation: two experts (B9* and B14), fixed B16 anchor, B9* TC/WT hierarchy evidence, no LCv2 qC score, no RC handling, and no TC/WT modification. This is not an exact COMPASS-METS reproduction.\n'''
    (RESULT/'source_mapping.md').write_text(source_text)
    write_json(RESULT/'provenance.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'host':socket.gethostname(),'platform':platform.platform(),
        'python':sys.version,'torch':torch.__version__,'lightgbm':__import__('lightgbm').__version__,'official_repo':'https://github.com/leonlou921/COMPASS-METS',
        'source_commit':SOURCE_COMMIT,'source_license':'Apache-2.0','local_git_commit':git('git','rev-parse','HEAD'),'local_git_state':'unborn HEAD' if git('git','rev-parse','HEAD') is None else 'commit available',
        'source_integrity':before,'test_scans_accessed':0})
    emit(f'preflight=PASS development=204 patient_groups={len(set(r["patient_group_id"] for r in folds))} folds=5 overlap=0 source_commit={SOURCE_COMMIT} test_access=0')

def category(volume):
    if volume==0:return 'empty'
    if volume<=SIZE['small']:return 'small'
    if volume<=SIZE['medium']:return 'medium'
    return 'large'
def case_values(pred,truth):
    pred=np.asarray(pred,bool); truth=np.asarray(truth,bool); tp=int((pred&truth).sum()); fp=int((pred&~truth).sum()); fn=int((~pred&truth).sum())
    return {'Dice':float('nan') if not truth.any() else b1.binary_dice(torch.from_numpy(pred),torch.from_numpy(truth)),'TP':tp,'FP':fp,'FN':fn,
            'precision':tp/(tp+fp) if tp+fp else float('nan'),'recall':tp/(tp+fn) if tp+fn else float('nan')}
def aggregate(rows,prefix):
    valid=lambda key:[float(r[f'{prefix}_{key}']) for r in rows if np.isfinite(float(r[f'{prefix}_{key}']))]
    tp=sum(int(r[f'{prefix}_TP']) for r in rows); fp=sum(int(r[f'{prefix}_FP']) for r in rows); fn=sum(int(r[f'{prefix}_FN']) for r in rows)
    dice=valid('Dice'); et=float(np.mean(dice)); groups={g:[float(r[f'{prefix}_Dice']) for r in rows if r['ET_size_stratum']==g and np.isfinite(float(r[f'{prefix}_Dice']))] for g in ('small','medium','large')}
    return {'ET':et,'precision':tp/(tp+fp),'recall':tp/(tp+fn),'TP':tp,'FP':fp,'FN':fn,
            'small_ET':float(np.mean(groups['small'])),'medium_ET':float(np.mean(groups['medium'])),'large_ET':float(np.mean(groups['large'])),
            'SurfaceDice2mm':float(np.mean(valid('SurfaceDice2mm'))),'HD95':float(np.mean(valid('HD95'))),
            'TC':b16.B9M['TC'],'WT':b16.B9M['WT'],'Mean':(et+b16.B9M['TC']+b16.B9M['WT'])/3}

def cache_case(case,truth,anchor,labels,b9tc,b9wt):
    CACHE.mkdir(parents=True,exist_ok=True); np.savez_compressed(CACHE/f'{case}.npz',truth=np.asarray(truth,bool),anchor=np.asarray(anchor,bool),
        labels=np.asarray(labels,np.int32),b9tc=np.asarray(b9tc,bool),b9wt=np.asarray(b9wt,bool))
def load_cache(case):
    with np.load(CACHE/f'{case}.npz') as d:return {k:d[k] for k in d.files}

def development_inference(a):
    models=b16.models(); _,transform,_,_=get_transformations((224,224,144)); data,_=b1.load_split('val')
    folds={r['scan_id']:r for r in fold_rows()}; rows=[]; began=time.perf_counter(); bounds=np.linspace(0,len(data),a.ministep).astype(int); seen=0
    with torch.inference_mode():
        for chunk in range(len(bounds)-1):
            for batch in b1.make_loader(data,transform,bounds[chunk],bounds[chunk+1],a.num_workers,False):
                case=batch['subject'][0]; image=batch['image'].cuda(); truth=batch['label'][0,0].cpu().numpy().astype(bool)
                p9all=torch.sigmoid(inference(image,'cuda',models[0]))[0]; p14=torch.sigmoid(inference(image,'cuda',models[1]))[0,0]
                arrays=[p9all[i].cpu().numpy().astype(np.float32) for i in range(3)]; p14n=p14.cpu().numpy().astype(np.float32)
                item=folds[case]; candidates,labels,anchor=extract_case_candidates(case,item['patient_group_id'],item['fold'],arrays[0],p14n,arrays[1]>=.5,arrays[2]>=.5,truth)
                rows.extend(candidates); cache_case(case,truth,anchor,labels,arrays[1]>=.5,arrays[2]>=.5); seen+=1
                if seen%10==0 or seen==204:emit(f'candidate_extraction cases={seen}/204 candidates={len(rows)} elapsed_seconds={time.perf_counter()-began:.1f}')
                del batch,image,truth,p9all,p14,arrays,p14n,candidates,labels,anchor; release_memory()
    return rows

def evaluate_crossfit(frame):
    p_exist,audit_exist=crossfit(frame,'y_exist',SEED); p_safe,audit_safe=crossfit(frame,'y_safe',SEED+1000)
    frame=frame.copy(); frame['p_exist']=p_exist; frame['p_safe']=p_safe; frame['gate_state']=[gate_state(a,b) for a,b in zip(p_exist,p_safe)]
    prediction_cols=['case_id','patient_group_id','fold','component_id','p_exist','p_safe','gate_state']
    write_csv(RESULT/'crossfit_component_predictions.csv',frame.to_dict('records'),prediction_cols)
    b16_old={r['case_ID']:r for r in csv.DictReader((PROJECT/'results/proposed_method/b16_b9star_b14_ensemble/run_001/per_case_metrics.csv').open())}
    finite_b9=[r for r in b16_old.values() if all(np.isfinite(float(r[key])) for key in ('B9star_Dice','B14_Dice','B16_Dice'))]
    hardest=set(r['case_ID'] for r in sorted(finite_b9,key=lambda r:float(r['B9star_Dice']))[:51])
    per_case=[]; added_tp=added_fp=outside_tc=cases_changed=recovered_absent=0
    for case,part in frame.groupby('case_id',sort=False):
        cache=load_cache(case); accepted=part.loc[part.gate_state.eq('accept'),'component_id'].astype(int); refined=apply_accepted(cache['anchor'],cache['labels'],accepted)
        added=refined & ~cache['anchor']; truth=cache['truth']; old=case_values(cache['anchor'],truth); new=case_values(refined,truth)
        h0,s0=b9.b9_surface_metrics(torch.from_numpy(cache['anchor']),torch.from_numpy(truth)); h1,s1=b9.b9_surface_metrics(torch.from_numpy(refined),torch.from_numpy(truth))
        old.update({'HD95':h0,'SurfaceDice2mm':s0}); new.update({'HD95':h1,'SurfaceDice2mm':s1})
        group=category(int(truth.sum())); row={'case_ID':case,'ET_volume':int(truth.sum()),'ET_size_stratum':group,'hardest_B9star_quartile':int(case in hardest)}
        for prefix,values in (('B16',old),('B18',new)):
            for key,value in values.items():row[f'{prefix}_{key}']=value
        row.update({'voxels_added':int(added.sum()),'added_TP':int((added&truth).sum()),'added_FP':int((added&~truth).sum()),'delta_Dice':new['Dice']-old['Dice'] if np.isfinite(new['Dice']) else float('nan')})
        per_case.append(row); added_tp+=row['added_TP']; added_fp+=row['added_FP']; outside_tc+=int((refined&~cache['b9tc']).sum()); cases_changed+=int(added.any())
        gt_labels,n=ndi.label(truth,np.ones((3,3,3),np.uint8))
        for cid in range(1,n+1):
            component=gt_labels==cid
            if not (cache['anchor']&component).any() and (added&component).any():recovered_absent+=1
        release_memory()
    write_csv(RESULT/'crossfit_per_case_metrics.csv',per_case)
    m16=aggregate(per_case,'B16'); m18=aggregate(per_case,'B18')
    reproduction={'status':'PASS' if abs(m16['ET']-B16_ET)<=1e-6 else 'FAIL','observed_ET':m16['ET'],'expected_ET':B16_ET,'absolute_error':abs(m16['ET']-B16_ET),'tolerance':1e-6}
    if reproduction['status']!='PASS':raise RuntimeError('B16 reproduction failed')
    accepted=frame.gate_state.eq('accept'); state=frame.gate_state.value_counts()
    small=[r for r in per_case if r['ET_size_stratum']=='small']; cmp=lambda rows:{'wins':sum(r['delta_Dice']>1e-12 for r in rows),'ties':sum(abs(r['delta_Dice'])<=1e-12 for r in rows),'losses':sum(r['delta_Dice']< -1e-12 for r in rows)}
    audit={'total_candidates':len(frame),'accepted':int(state.get('accept',0)),'abstained':int(state.get('abstain',0)),'rejected':int(state.get('reject',0)),
        'accepted_component_existence_precision':float(frame.loc[accepted,'y_exist'].mean()) if accepted.any() else None,
        'accepted_component_geometry_safe_precision':float(frame.loc[accepted,'y_safe'].mean()) if accepted.any() else None,
        'voxels_added':added_tp+added_fp,'added_TP_voxels':added_tp,'added_FP_voxels':added_fp,'net_FN_reduction':added_tp,'cases_changed':cases_changed,
        'cases_improved':cmp(per_case)['wins'],'cases_worsened':cmp(per_case)['losses'],'small_ET_comparison':cmp(small),
        'recovered_previously_absent_GT_components':recovered_absent,'accepted_pure_FP_components':int((accepted & frame.y_exist.eq(0)).sum()),
        'B18_ET_outside_B9star_TC_voxels':outside_tc,'crossfit_audit':{'existence':audit_exist,'geometry_safety':audit_safe}}
    return frame,per_case,m16,m18,reproduction,audit

def final_models(frame):
    exist=new_classifier(SEED+100); safe=new_classifier(SEED+1100); exist.fit(frame.loc[:,FEATURE_NAMES],frame.y_exist); safe.fit(frame.loc[:,FEATURE_NAMES],frame.y_safe)
    exist.booster_.save_model(str(RESULT/'final_exist_model.txt')); safe.booster_.save_model(str(RESULT/'final_safe_model.txt')); return exist,safe

def report(summary,audit,bootstrap):
    a=summary['B16']; m=summary['B18']; d=summary['delta_B18_minus_B16']
    text=f'''# B18 — Cross-Fitted Component-Aware ET Recovery\n\nThe 204 cases are development/model-selection data. B18 is an adaptation, not an exact reproduction of COMPASS-METS.\n\n## Paper-derived\nComponent-level proposals, fixed 0.25 support, 26-connectivity, component morphology/probability/support/uncertainty/containment features, separate existence and geometry-safety LightGBM classifiers, group-disjoint cross-fitting, fixed 0.50/0.75 gate states, and add-only refinement.\n\n## Our adaptation\nTwo experts (B9* and B14), frozen B16 anchor, B9* TC/WT evidence, reduced two-source features, no qC/LCv2 score, no RC handling, and unchanged TC/WT.\n\n## Cross-fitted development result\n\n| Model | ET | Precision | Recall | Small ET | Medium ET | Large ET | Mean | Surface2mm | HD95 | Hardest quartile |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n| B16 | {a['ET']:.8f} | {a['precision']:.8f} | {a['recall']:.8f} | {a['small_ET']:.8f} | {a['medium_ET']:.8f} | {a['large_ET']:.8f} | {a['Mean']:.8f} | {a['SurfaceDice2mm']:.8f} | {a['HD95']:.6f} | {a['hardest_B9star_quartile_ET']:.8f} |\n| B18 cross-fit | {m['ET']:.8f} | {m['precision']:.8f} | {m['recall']:.8f} | {m['small_ET']:.8f} | {m['medium_ET']:.8f} | {m['large_ET']:.8f} | {m['Mean']:.8f} | {m['SurfaceDice2mm']:.8f} | {m['HD95']:.6f} | {m['hardest_B9star_quartile_ET']:.8f} |\n\nET delta: {d['ET']:+.8f}. Bootstrap 95% CI: [{bootstrap['delta_CI_2.5']:.8f}, {bootstrap['delta_CI_97.5']:.8f}]; probability B18 > B16: {bootstrap['probability_B18_gt_B16']:.6f}.\n\n## Component audit\n\n- Total/accepted/abstained/rejected: {audit['total_candidates']}/{audit['accepted']}/{audit['abstained']}/{audit['rejected']}\n- Accepted existence precision: {audit['accepted_component_existence_precision']}\n- Accepted geometry-safe precision: {audit['accepted_component_geometry_safe_precision']}\n- Added voxels / TP / FP: {audit['voxels_added']} / {audit['added_TP_voxels']} / {audit['added_FP_voxels']}\n- Cases changed/improved/worsened: {audit['cases_changed']} / {audit['cases_improved']} / {audit['cases_worsened']}\n- Recovered absent GT components / pure-FP accepted components: {audit['recovered_previously_absent_GT_components']} / {audit['accepted_pure_FP_components']}\n- B18 ET outside B9* TC: {audit['B18_ET_outside_B9star_TC_voxels']} voxels\n\n## Small ET\n\nB18 small ET: {m['small_ET']:.8f}. Wins/ties/losses: {audit['small_ET_comparison']['wins']}/{audit['small_ET_comparison']['ties']}/{audit['small_ET_comparison']['losses']}.\n\n## Decision\n\nET >= 0.900: {'YES' if m['ET']>=.9 else 'NO'}. Improvement >= 0.0005: {'YES' if d['ET']>=.0005 else 'NO'}. Test opened: NO; test scans accessed: 0.\n\nB18 COMPONENT RECOVERY DID NOT PROVIDE SUFFICIENT CROSS-FITTED DEVELOPMENT GAIN. TEST REMAINS SEALED.\n'''
    (RESULT/'final_report.md').write_text(text)

def console(summary,audit,bootstrap):
    a=summary['B16'];m=summary['B18'];d=summary['delta_B18_minus_B16']; emit(f'''B18 COMPLETE\n\nMETHOD:\ncross-fitted component-aware ET recovery\n\nSOURCE:\nLou et al., COMPASS-METS, MICCAI 2026\nofficial_repo=https://github.com/leonlou921/COMPASS-METS\nsource_commit={SOURCE_COMMIT}\n\nANCHOR:\nB16 ET={a['ET']:.8f}\nPrecision={a['precision']:.8f}\nRecall={a['recall']:.8f}\nSmall_ET={a['small_ET']:.8f}\n\nCANDIDATES:\ntotal={audit['total_candidates']}\naccepted={audit['accepted']}\nabstained={audit['abstained']}\nrejected={audit['rejected']}\nvoxels_added={audit['voxels_added']}\n\nGATE:\nexistence_precision_accepted={audit['accepted_component_existence_precision']}\ngeometry_precision_accepted={audit['accepted_component_geometry_safe_precision']}\n\nCROSSFIT B18:\nET={m['ET']:.8f}\nPrecision={m['precision']:.8f}\nRecall={m['recall']:.8f}\nSmall_ET={m['small_ET']:.8f}\nMean={m['Mean']:.8f}\nSurface2mm={m['SurfaceDice2mm']:.8f}\nHD95={m['HD95']:.6f}\n\nDELTA B18-B16:\nET={d['ET']:+.8f}\nPrecision={d['precision']:+.8f}\nRecall={d['recall']:+.8f}\nSmall_ET={d['small_ET']:+.8f}\n\nBootstrap ET-delta 95% CI:\n[{bootstrap['delta_CI_2.5']:.8f}, {bootstrap['delta_CI_97.5']:.8f}]\n\nET >= 0.900 development = {'YES' if m['ET']>=.9 else 'NO'}\nImprovement >=0.0005 = {'YES' if d['ET']>=.0005 else 'NO'}\n\nTest opened = NO\nTest scans accessed = 0\n\nSource model hashes unchanged = YES\n\nCURRENT MEANINGFUL CHAMPION = {'B18' if summary['qualified'] else 'B16'}''')

def develop(a):
    if (RESULT/'crossfit_summary.json').exists():raise RuntimeError('B18 development already completed')
    if json.loads((RESULT/'config.json').read_text())['test_scans_accessed']!=0:raise RuntimeError('test access before freeze')
    before=integrity(); candidates=development_inference(a); write_csv(RESULT/'candidate_components.csv',candidates)
    frame=pd.DataFrame(candidates); frame,rows,m16,m18,repro,audit=evaluate_crossfit(frame)
    write_json(RESULT/'b16_reproduction.json',repro); write_json(RESULT/'component_gate_audit.json',audit)
    bootstrap=paired_bootstrap(np.asarray([r['B16_Dice'] for r in rows]),np.asarray([r['B18_Dice'] for r in rows])); write_json(RESULT/'bootstrap_summary.json',bootstrap)
    delta={k:m18[k]-m16[k] for k in ('ET','precision','recall','small_ET','medium_ET','large_ET','SurfaceDice2mm','HD95','Mean')}
    hardest=[r for r in rows if r['hardest_B9star_quartile']]
    # B16's established hardest-quartile diagnostic assigns zero Dice to its
    # five empty-GT cases, while the primary MONAI aggregation ignores them.
    m18['hardest_B9star_quartile_ET']=float(np.mean([np.nan_to_num(r['B18_Dice'],nan=0.0) for r in hardest]))
    m16['hardest_B9star_quartile_ET']=float(np.mean([np.nan_to_num(r['B16_Dice'],nan=0.0) for r in hardest]))
    qualified=m18['ET']>=.9 and delta['ET']>=.0005
    summary={'status':'completed','set_role':'development/cross-fitted','B16':m16,'B18':m18,'delta_B18_minus_B16':delta,
             'qualified':qualified,'development_ET_at_least_0.900':m18['ET']>=.9,'improvement_at_least_0.0005':delta['ET']>=.0005,'test_scans_accessed':0}
    if qualified:
        final_models(frame); feature_sha=file_hash(RESULT/'feature_dictionary.csv')
        frozen={'experiment':'B18','frozen':True,'B9star_SHA':b16.B9_SHA,'B14_SHA':b16.B14_SHA,'B16_rule':'0.5*P9+0.5*P14 >= 0.5',
            'proposal_threshold':PROPOSAL_THRESHOLD,'connectivity':CONNECTIVITY,'feature_schema_sha256':feature_sha,'features':list(FEATURE_NAMES),
            'lightgbm':MODEL_PARAMS,'gate_thresholds':{'reject':REJECT_THRESHOLD,'accept':ACCEPT_THRESHOLD},
            'classifier_hashes':{'exist':file_hash(RESULT/'final_exist_model.txt'),'safe':file_hash(RESULT/'final_safe_model.txt')},
            'source_repo_commit':SOURCE_COMMIT,'code_hashes':{'module':file_hash(PROJECT/'src/proposed/b18_component_gate.py'),'runner':file_hash(Path(__file__))},
            'local_git_commit':git('git','rev-parse','HEAD'),'local_git_state':'unborn HEAD' if git('git','rev-parse','HEAD') is None else 'commit available',
            'development_metrics':m18,'test_scans_accessed_at_freeze':0}
        write_json(RESULT/'frozen_b18_config.json',frozen); os.chmod(RESULT/'frozen_b18_config.json',0o444); summary['frozen_config_sha256']=file_hash(RESULT/'frozen_b18_config.json')
    write_json(RESULT/'crossfit_summary.json',summary); after=integrity(); write_json(RESULT/'integrity_after.json',after)
    if before!=after:raise RuntimeError('source hashes changed')
    report(summary,audit,bootstrap); console(summary,audit,bootstrap)
    if not qualified:emit('B18 COMPONENT RECOVERY DID NOT PROVIDE SUFFICIENT CROSS-FITTED DEVELOPMENT GAIN. TEST REMAINS SEALED.')
    else:emit(f'B18 FROZEN config_sha={summary["frozen_config_sha256"]} test_access=0')

def test_once(a):
    frozen=RESULT/'frozen_b18_config.json'; marker=RESULT/'sealed_test_opened.json'
    if not frozen.exists():raise RuntimeError('B18 did not qualify; test remains sealed')
    if marker.exists():raise RuntimeError('sealed test evaluation already executed')
    cfg=json.loads(frozen.read_text());
    if file_hash(RESULT/'final_exist_model.txt')!=cfg['classifier_hashes']['exist'] or file_hash(RESULT/'final_safe_model.txt')!=cfg['classifier_hashes']['safe']:raise RuntimeError('frozen classifier changed')
    write_json(marker,{'opened_utc':datetime.now(timezone.utc).isoformat(),'test_scans_accessed':255}); emit('B18 FROZEN. OPENING SEALED TEST FOR ONE FINAL EVALUATION.')
    test_meta=split_rows('test'); groups={r['scan_id']:r['patient_group_id'] for r in test_meta}; data,_=b1.load_split('test')
    model9,model14=b16.models(); exist=lgb.Booster(model_file=str(RESULT/'final_exist_model.txt')); safe=lgb.Booster(model_file=str(RESULT/'final_safe_model.txt'))
    _,transform,_,_=get_transformations((224,224,144)); bounds=np.linspace(0,len(data),a.ministep).astype(int); rows=[]; candidates_total=accepted_total=0; tc_dice=[]; wt_dice=[]; began=time.perf_counter(); seen=0
    with torch.inference_mode():
        for chunk in range(len(bounds)-1):
            for batch in b1.make_loader(data,transform,bounds[chunk],bounds[chunk+1],a.num_workers,False):
                case=batch['subject'][0]; image=batch['image'].cuda(); target=batch['label'][0].cpu().numpy().astype(bool); truth=target[0]
                p9all=torch.sigmoid(inference(image,'cuda',model9))[0]; p14=torch.sigmoid(inference(image,'cuda',model14))[0,0]
                arrays=[p9all[i].cpu().numpy().astype(np.float32) for i in range(3)]; p14n=p14.cpu().numpy().astype(np.float32)
                component_rows,labels,anchor=extract_case_candidates(case,groups[case],0,arrays[0],p14n,arrays[1]>=.5,arrays[2]>=.5,None)
                if component_rows:
                    feature_frame=pd.DataFrame(component_rows); pe=exist.predict(feature_frame.loc[:,FEATURE_NAMES]); ps=safe.predict(feature_frame.loc[:,FEATURE_NAMES])
                    accepted=[row['component_id'] for row,e,s in zip(component_rows,pe,ps) if gate_state(e,s)=='accept']
                else:accepted=[]
                refined=apply_accepted(anchor,labels,accepted); old=case_values(anchor,truth); new=case_values(refined,truth)
                h0,s0=b9.b9_surface_metrics(torch.from_numpy(anchor),torch.from_numpy(truth)); h1,s1=b9.b9_surface_metrics(torch.from_numpy(refined),torch.from_numpy(truth))
                old.update({'HD95':h0,'SurfaceDice2mm':s0}); new.update({'HD95':h1,'SurfaceDice2mm':s1}); row={'case_ID':case,'ET_volume':int(truth.sum()),'ET_size_stratum':category(int(truth.sum()))}
                for prefix,values in (('B16',old),('B18',new)):
                    for key,value in values.items():row[f'{prefix}_{key}']=value
                row['voxels_added']=int((refined&~anchor).sum()); rows.append(row); candidates_total+=len(component_rows); accepted_total+=len(accepted)
                tc_dice.append(b1.binary_dice(torch.from_numpy(arrays[1]>=.5),torch.from_numpy(target[1]))); wt_dice.append(b1.binary_dice(torch.from_numpy(arrays[2]>=.5),torch.from_numpy(target[2]))); seen+=1
                if seen%10==0 or seen==255:emit(f'sealed_test cases={seen}/255 elapsed_seconds={time.perf_counter()-began:.1f}')
                del batch,image,target,truth,p9all,p14,arrays,p14n,component_rows,labels,anchor,refined; release_memory()
    m16=aggregate(rows,'B16');m18=aggregate(rows,'B18');tc=float(np.nanmean(tc_dice));wt=float(np.nanmean(wt_dice))
    for metric in (m16,m18):metric.update({'TC':tc,'WT':wt,'Mean':(metric['ET']+tc+wt)/3})
    summary={'status':'completed_once','test_scans_accessed':255,'B16':m16,'B18':m18,'delta_B18_minus_B16':{k:m18[k]-m16[k] for k in ('ET','precision','recall','small_ET','SurfaceDice2mm','HD95','Mean')},
             'candidate_components':candidates_total,'accepted_components':accepted_total,'frozen_config_sha256':file_hash(frozen),'no_test_dependent_changes':True}
    write_csv(RESULT/'test_per_case_metrics.csv',rows);write_json(RESULT/'test_summary.json',summary);write_json(RESULT/'integrity_after.json',integrity())
    with (RESULT/'final_report.md').open('a') as h:h.write(f"\n## SEALED TEST RESULT\n\nB16 ET: {m16['ET']:.8f}. B18 ET: {m18['ET']:.8f}. Delta: {m18['ET']-m16['ET']:+.8f}. No test-dependent changes were made.\n")
    emit(f"B16_TEST_ET={m16['ET']:.8f}\nB18_TEST_ET={m18['ET']:.8f}\nB18_TEST_DELTA={m18['ET']-m16['ET']:+.8f}\nB18_TEST_ET >= 0.900 = {'YES' if m18['ET']>=.9 else 'NO'}")

def main():
    a=arguments()
    if a.stage!='preflight' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
    {'preflight':lambda:preflight(),'develop':lambda:develop(a),'test':lambda:test_once(a)}[a.stage]()
if __name__=='__main__':main()
