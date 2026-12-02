"""Pinned methods and restartable SDD input preparation."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

HOME_RUN = Path(os.environ['SDD_RUN']).resolve()
INPUT = HOME_RUN/'inputs'
DATA = HOME_RUN/'prepared_v1'
CODE = Path(__file__).resolve().parent
REPOS = Path(os.environ.get('SDD_REPOS','/content/sdd25-upstream')).resolve()
BUNDLE_SHA = 'd0aa37b952e6f64bf24ffd4c7d76cb41927d66774b56603c2c7962322e14d360'
RELEASED = ['MART','MoFlow','NMRF','PPT','PECNet','Resonance']
ET_NAMES = {'STGCNN':'stgcnn','SGCN':'sgcn','DMRGCN':'dmrgcn','GPGraph-STGCNN':'gpgraphstgcnn',
            'GPGraph-SGCN':'gpgraphsgcn','GraphTERN':'graphtern','Implicit':'implicit',
            'PECNet':'pecnet','LBEBM':'lbebm','AgentFormer':'agentformer'}
GRAPH = {'STGCNN':'Social-STGCNN','STGCNN-F':'Social-STGCNN','DMRGCN':'DMRGCN','DMRGCN-F':'DMRGCN',
         'GraphTERN':'GraphTERN','Implicit':'Social-Implicit'}
MODELS = {**GRAPH,'SGCN':'NPSN','EqMotion':'EqMotion','Singular':'SingularTrajectory',
          **{'ET-'+k:'EigenTrajectory' for k in ET_NAMES}}
PINS = {
    'Social-STGCNN':('abduallahmohamed/Social-STGCNN','333d3a57b4d2705e129b21aefefa09c79b2b9ae1'),
    'Social-Implicit':('abduallahmohamed/Social-Implicit','02d6a1483d60267acbe7e8caf229f96d6d4921ba'),
    'NPSN':('InhwanBae/NPSN','9d2fca316feb6b1235ace0184a0a4d8838dd5436',),
    'DMRGCN':('InhwanBae/DMRGCN','5fde49848c1d6adeb6c944957c96a562f9b94524'),
    'GraphTERN':('InhwanBae/GraphTERN','00faa3befa07ffc4f7b77a8c22f806db05400767'),
    'EqMotion':('MediaBrain-SJTU/EqMotion','5aec2e0b61c511fa93a24138dd90da59a089084b'),
    'EigenTrajectory':('InhwanBae/EigenTrajectory','f2f8fc3fa58721a83c60bb407319c6cecd154dfc'),
    'SingularTrajectory':('InhwanBae/SingularTrajectory','f7855881976276787bc16d951a9259d1cd50c101')
}
assert len(RELEASED)+len(MODELS)==25


def atomic_json(path, value):
    part=path.with_suffix('.part')
    part.write_text(json.dumps(value,indent=2),encoding='utf8')
    part.replace(path)


def checksum(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def source(repo):
    url,rev=PINS[repo]
    cache=INPUT/'upstream'/f'{repo}-{rev}.zip'
    cache.parent.mkdir(exist_ok=True,parents=True)
    root=REPOS/repo
    if not cache.exists():
        import requests
        with requests.get(f'https://codeload.github.com/{url}/zip/{rev}',stream=True,timeout=(20,120)) as resp:
            resp.raise_for_status()
            part=cache.with_suffix('.part')
            with part.open('wb') as out:
                for chunk in resp.iter_content(1024*1024):
                    out.write(chunk)
            with zipfile.ZipFile(part) as z:
                if z.testzip(): raise IOError(f'Damaged source archive for {repo}')
            part.replace(cache)
    if not (root/'.sdd-ready').exists():
        root.mkdir(exist_ok=True,parents=True)
        with zipfile.ZipFile(cache) as z:
            for name in z.namelist():
                if name.endswith('/'): continue
                rel=Path(*Path(name).parts[1:])
                if rel.suffix.lower() not in ('.py','.json','.yaml','.yml','.pkl','.md','.txt'): continue
                if rel.parts[0] in ('datasets','dataset','checkpoints','checkpoint','pretrained','processed_data_diverse'): continue
                dest=root/rel
                dest.parent.mkdir(exist_ok=True,parents=True)
                with dest.open('wb') as out,z.open(name) as f: shutil.copyfileobj(f,out)
        (root/'.sdd-ready').touch()
    return root


def prepare():
    saved=HOME_RUN/'training-inputs.bin'
    if not (INPUT/'.ready').exists():
        if checksum(saved)!=BUNDLE_SHA: raise ValueError('Checksum mismatch for training-inputs.bin')
        INPUT.mkdir(exist_ok=True)
        with zipfile.ZipFile(saved) as z: z.extractall(INPUT)
        (INPUT/'.ready').touch()
    if (DATA/'.ready').exists():return
    DATA.mkdir(exist_ok=True)
    splits={}
    with zipfile.ZipFile(INPUT/'sdd_eth_format.zip') as z:
        for entry in sorted(z.namelist()):
            _,split,name=entry.split('/')
            rows=np.loadtxt(z.open(entry))
            frames,fi=np.unique(rows[:,0],return_inverse=True)
            ids,ai=np.unique(rows[:,1],return_inverse=True)
            xy=np.full((len(frames),len(ids),2),np.nan)
            xy[fi,ai]=rows[:,2:4]
            out=DATA/'sdd'/split/name
            out.parent.mkdir(parents=True,exist_ok=True)
            recs=splits.setdefault(split,[])
            next_start=-1
            with out.with_suffix('.part').open('w') as f:
                for start in range(len(frames)-19):
                    if frames[start]<next_start or not np.all(np.diff(frames[start:start+20])==12):continue
                    win=xy[start:start+20]
                    valid=np.isfinite(win).all(axis=(0,2))
                    if valid.sum()<2:continue
                    next_start=frames[start]+240
                    arr=win[:,valid].transpose(1,0,2)
                    ep=len(recs)
                    recs.append(dict(video=Path(name).stem,frame=int(frames[start]),ids=ids[valid].astype(int).tolist(),xy=arr))
                    # Concatenated episodes with disjoint track IDs. No artificial window has a complete track.
                    t,j=np.indices((20,len(arr)))
                    values=np.column_stack(((20*ep+t.ravel())*10,ep*10000+j.ravel()+1,arr.transpose(1,0,2).reshape(-1,2)))
                    np.savetxt(f,values,fmt=['%d','%d','%.4f','%.4f'],delimiter='\t')
            out.with_suffix('.part').replace(out)
            if out.stat().st_size==0:out.unlink()
    import pickle
    with (DATA/'records.pkl').open('wb') as out: pickle.dump(splits,out)
    with zipfile.ZipFile(INPUT/'sdd_eth_format.zip') as z:
        videos={s:{Path(n).stem for n in z.namelist() if f'/{s}/' in n} for s in splits}
    assert not any(videos[s]&videos[t] for s in videos for t in videos if s!=t)
    manifest=json.loads((INPUT/'manifest.json').read_text())['sdd']
    with np.load(INPUT/'windows.npz') as z:
        ref={(r['recording'],r['start']):r for r in manifest['records']}
        assert len(splits['test'])==len(ref)
        for r in splits['test']:
            target=ref[(r['video'],r['frame'])]
            assert r['ids']==target['ids'] and np.allclose(r['xy'],z[target['key']],rtol=0,atol=1e-8)
    atomic_json(DATA/'splits.json',{s:dict(videos=sorted(videos[s]),windows=len(splits[s])) for s in splits})
    (DATA/'.ready').touch()

