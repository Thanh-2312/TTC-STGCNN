"""Run incomplete training/evaluation cells and publish coverage-checked tables to Drive."""
import csv
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from common import CODE, HOME_RUN, INPUT, MODELS, RELEASED, atomic_json, prepare


def persist_table(path, rows):
    part=path.with_suffix('.part')
    with part.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)


def summarize():
    rows=[]
    held=json.loads((INPUT/'sdd_holdout.json').read_text())
    common=set.intersection(*(set(held[name]) for name in RELEASED))
    def append(name,mode,stream):
        items=list(csv.DictReader(stream))
        for title in ['native_holdout','shared_videos']:
            selected=[r for r in items if title=='native_holdout' or r['recording'] in common]
            if not selected:raise ValueError(f'No eligible pairs in {title} for {name}')
            vals=[(int(r['observed_event']),int(r['votes'])) for r in selected]
            keys=[(r['recording'],r['frame'],r['agent_i'],r['agent_j']) for r in selected]
            if len(keys)!=len(set(keys)):raise ValueError('Duplicate pair in same window')
            tp=sum(y and k>=10 for y,k in vals);pos=sum(y for y,_ in vals)
            fp=sum(not y and k>=10 for y,k in vals)
            rows.append(dict(model=name,filter=mode,population=title,pairs=len(vals),true_encounters=pos,
                             detected=tp,missed=pos-tp,false_alarms=fp,correct_negatives=len(vals)-pos-fp,
                             brier=sum((k/20-y)**2 for y,k in vals)/len(vals)))
    with zipfile.ZipFile(INPUT/'released/encounters.zip') as z:
        for name in RELEASED:
            for mode in ('rad3','cone'):
                with gzip.open(z.open(f'{name}_sdd_{mode}.csv.gz'),'rt') as f:append(name,mode,f)
    for name in MODELS:
        out=HOME_RUN/'models'/name
        if not all((out/(m+'.json')).exists() for m in ('cone','rad3')):continue
        for m in ('rad3','cone'):
            with gzip.open(out/(m+'.csv.gz'),'rt') as f:append(name,m,f)
    path=HOME_RUN/'results'
    path.mkdir(exist_ok=True)
    persist_table(path/'misses_false_alarms.csv',rows)
    done=sorted({r['model'] for r in rows})
    expected=set(MODELS)|set(RELEASED)
    status=dict(completed=len(done),expected=len(expected),missing=sorted(expected-set(done)),shared_videos=sorted(common))
    atomic_json(path/'coverage.json',status)
    return status


def main():
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Select a GPU runtime in Colab.')
    prepare()
    print('GPU',torch.cuda.get_device_name(0),'| Drive',HOME_RUN,flush=True)
    summarize()
    epochs=64
    for name in MODELS:
        folder=HOME_RUN/'models'/name
        folder.mkdir(parents=True,exist_ok=True)
        trained=folder/'trained.json'
        jobs=[]
        if not trained.exists():jobs.append(('train',[str(CODE/'train.py'),name,'--epochs',str(epochs)]))
        elif json.loads(trained.read_text())['epochs']!=epochs:raise ValueError('Epoch recipe mismatch')
        for mode in ('rad3','cone'):
            if not (folder/(mode+'.json')).exists():jobs.append((mode,[str(CODE/'score.py'),name,mode]))
        for stage,cmd in jobs:
            print(name,stage,'|',folder/(stage+'.log'),flush=True)
            with (folder/(stage+'.log')).open('a',encoding='utf8') as log:
                child=subprocess.Popen([sys.executable,'-u',*cmd],stdout=log,stderr=subprocess.STDOUT,
                    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONUNBUFFERED':'1','TQDM_DISABLE':'1'})
                last_epoch=-1
                while True:
                    try:
                        rc=child.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        marker=folder/'resume.json'
                        if stage=='train' and marker.exists():
                            progress=json.loads(marker.read_text())
                            if progress['epoch']!=last_epoch:
                                last_epoch=progress['epoch']
                                print(f'{name}: {last_epoch}/{epochs} epochs saved to Drive',flush=True)
            if rc:
                print((folder/(stage+'.log')).read_bytes()[-2200:].decode(errors='replace'),flush=True)
                break
        if jobs:print(summarize(),flush=True)
    result=summarize()
    if result['missing']:raise RuntimeError(f"Incomplete. Check the Drive logs: {result['missing']}")
    print('25/25 models have both filters.',flush=True)


if __name__=='__main__':main()

