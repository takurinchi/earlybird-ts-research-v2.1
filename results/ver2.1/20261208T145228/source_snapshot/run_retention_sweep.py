"""Nine retention targets, five seeds; unique t_s runs, compact arms only."""
import argparse
import csv
import json
import shutil
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import torch
import mnist_experiment as baseline_module
import mnist_compaction_experiment as comparison
from earlybird.stability_detector import StabilityDetector
from pruning.mask_generator import bn_channel_masks
from pruning.mask_utils import save_masks, load_masks
from utils.config import load_config

ROOT=Path(__file__).resolve().parent

def write_json(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)

def write_csv(path, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',help='Existing sweep directory (completed runs are reused)')
    args=parser.parse_args()
    config=load_config(ROOT/'configs/ts_compaction.yaml')
    config['comparison']['strategies']=['train_time_compaction']
    config['pruning']['min_channels_per_layer']=1
    config['pruning']['empty_layer_policy']='restore_max_abs_gamma_first_index_on_tie'
    config['measurement']['speed_reporting']='elapsed_seconds_only_no_speedup'
    directory=Path(args.resume).resolve() if args.resume else ROOT/'outputs'/'ver2.1'/datetime.now().strftime('%Y%m%dT%H%M%S')
    directory.mkdir(parents=True,exist_ok=True)
    config['experiment']['output_root']=str(directory)
    plan={'version':'2.1','seeds':list(range(1,6)),'retention_targets':[i/10 for i in range(1,10)],'config':config}
    plan_path=directory/'sweep_plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text())==plan, 'Resume configuration mismatch'
    else:
        write_json(plan_path,plan)
        snapshot=directory/'source_snapshot'; snapshot.mkdir()
        for folder in ('configs','models','data','training','pruning','earlybird','evaluation','analysis','utils'):
            target=snapshot/folder; target.mkdir()
            for source in (ROOT/folder).glob('*'):
                if source.suffix in ('.py','.yaml'): shutil.copy2(source,target/source.name)
        for source in ROOT.glob('*.py'): shutil.copy2(source,snapshot/source.name)
    print(f'Ver.2.1 output: {directory}',flush=True)
    comparison.bn_channel_masks=lambda model,ratio: bn_channel_masks(model,ratio,min_one=True)
    summaries=[]; mappings=[]
    for seed in range(1,6):
        cfg=deepcopy(config); cfg['project']['seed']=seed
        base_id=f'dense_seed{seed}'; base_dir=directory/base_id
        detection_path=directory/f'detection_seed{seed}.json'
        if detection_path.exists() and (base_dir/'summary.json').exists():
            baseline=json.loads((base_dir/'summary.json').read_text()); detection=json.loads(detection_path.read_text())
        else:
            write_json(directory/'status.json',{'stage':'dense_baseline','seed':seed})
            if base_dir.exists():
                base_dir.rename(directory/(base_id+'_interrupted_'+datetime.now().strftime('%Y%m%dT%H%M%S')))
            detectors={i:StabilityDetector(cfg['earlybird']['epsilon'],cfg['earlybird']['mask_window']) for i in range(1,10)}
            epoch=0
            def observe(model,ratio):
                nonlocal epoch
                selected=None
                for i,detector in detectors.items():
                    masks=bn_channel_masks(model,1-i/10,min_one=True)
                    target=base_dir/'masks'/f'retain_{i}'; target.mkdir(parents=True,exist_ok=True)
                    baseline_module._append_epoch_mask_matrix(target/'epoch_mask_matrix.csv',epoch,masks)
                    stable=detector.update(epoch,masks)
                    for j,distance in enumerate(detector.last_distances):
                        baseline_module._append_csv(target/'mask_distances.csv',{'epoch':epoch,'reference_epoch':epoch-len(detector.last_distances)+j,'distance':distance})
                    if stable: save_masks(masks,target/'stable_mask.pt')
                    if i==5: selected=masks
                epoch+=1
                return selected
            baseline_module.bn_channel_masks=observe
            baseline,_=baseline_module.run_one(cfg,base_id,'dense_multi_retention_detection',detect=True,device=torch.device('cuda:0'))
            detection={str(i):det.tm for i,det in detectors.items()}
            write_json(detection_path,detection)
        for i in range(1,10):
            tm=detection[str(i)]
            cfg['pruning']['selected_ratio']=1-i/10
            if tm is None:
                mappings.append({'seed':seed,'retention_target':i/10,'status':'tm_not_detected'})
                continue
            masks=load_masks(base_dir/'masks'/f'retain_{i}'/'stable_mask.pt')
            for mode in ('online','posthoc'):
                grouped={}
                for offset in cfg['ts']['offsets']:
                    ts=max(1,min(cfg['experiment']['epochs']-1,tm+offset))
                    grouped.setdefault(ts,[]).append(offset)
                for ts,offsets in grouped.items():
                    run_id=f'retain{i}_seed{seed}_{mode}_ts{ts}'
                    out=directory/run_id
                    for offset in offsets:
                        mappings.append({'seed':seed,'retention_target':i/10,'information_mode':mode,'tm':tm,'requested_offset':offset,'requested_ts':tm+offset,'actual_ts':ts,'experiment_id':run_id,'independent_run':False if offset!=offsets[0] else True})
                    saved=out/'summary.json'
                    if saved.exists() and json.loads(saved.read_text()).get('status')=='completed':
                        summary=json.loads(saved.read_text())
                    else:
                        if out.exists(): out.rename(directory/(run_id+'_interrupted_'+datetime.now().strftime('%Y%m%dT%H%M%S')))
                        summary,_,_=comparison._run_condition(cfg,run_id,'train_time_compaction',mode,ts,tm,masks,base_id,False,{k:baseline.get(k) for k in ('parameter_count','flops_per_sample','model_size_bytes')})
                    summary.update(retention_target=i/10,requested_offsets=offsets,baseline_experiment_id=base_id)
                    write_json(saved,summary); summaries.append(summary)
                    write_csv(directory/'summary.csv',summaries)
                    write_csv(directory/'condition_mapping.csv',mappings)
                    write_json(directory/'status.json',{'stage':'running','completed':sum(s['status']=='completed' for s in summaries),'failed':sum(s['status']!='completed' for s in summaries),'last_run':run_id})
        write_csv(directory/'condition_mapping.csv',mappings)
    write_json(directory/'status.json',{'stage':'finished','unique_runs':len(summaries),'completed':sum(s['status']=='completed' for s in summaries),'failed':sum(s['status']!='completed' for s in summaries)})

if __name__=='__main__': main()
