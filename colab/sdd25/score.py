"""Compare the two externally applied filters using identical held-out pair labels."""
import csv
import gzip
import json
import os
import pickle
from pathlib import Path
import sys
import numpy as np
import torch

from common import DATA, HOME_RUN, INPUT, GRAPH, MODELS, atomic_json
from train import initialize, setup_singular, eq_input, eq_forward, link


def score(name, mode):
    os.environ['BENCH_EGO_MODE']=mode
    repo=initialize(name)
    import adapters
    import wrap_utils
    out=HOME_RUN/'models'/name
    spec=json.loads((INPUT/'manifest.json').read_text())['sdd']
    r=spec['radius'] if mode=='rad3' else 3.
    def neighbors(obs,m):
        return wrap_utils.ego_indices(obs,m,r_near=r)
    adapters.ego_indices=neighbors
    original_draw=adapters.sgan_out
    def draw(obs,truth,v,k,pin=False):
        adapters.KEYS[:]=adapters.okeys(obs[0].permute(0,2,1))
        return original_draw(obs,truth,v,k,pin=True)
    adapters.sgan_out=draw
    records=pickle.loads((DATA/'records.pkl').read_bytes())['test']
    by_size={}
    for rec in records:by_size.setdefault(len(rec['ids']),[]).append(rec)
    best=out/'best.pt'
    if not (out/'trained.json').is_file():raise ValueError('Training is incomplete')
    # Map the adapter's exact expected model file to the validated SDD checkpoint.
    base=name.removesuffix('-F')
    expected={'Implicit':'val_best.pth','SGCN':'val_best.pth','STGCNN':'val_best.pth',
              'GraphTERN':'sdd_best.pth','DMRGCN':'sdd_best.pth'}.get(base,'model_best.pth')
    load=torch.load
    def weights(file,*args,**kwargs):
        if isinstance(file,(str,Path)) and Path(file).name==expected:file=best
        return load(file,*args,**kwargs)
    torch.load=weights
    if name in GRAPH or name=='SGCN':
        adapters.CKPT=str(out)+os.sep
        data_root=str(DATA)
        if base=='Implicit':
            link(repo/'datasets/sdd',DATA/'sdd')
            data_root='./datasets'
        runner=adapters.MODELS[base][1]('sdd',data_root)
        stream=runner(20,base in adapters.NEEDS_PIN)
    elif name=='EqMotion':
        from eth_ucy.model_t import EqMotion
        net=EqMotion(in_node_nf=8,in_edge_nf=2,hidden_nf=64,in_channel=8,hid_channel=64,out_channel=12,
                     device=torch.device('cuda'),n_layers=4,recurrent=True,norm_diff=False,tanh=False).cuda().eval()
        net.load_state_dict(load(best,map_location='cuda'))
        def predict():
            for rec in records:
                xy=torch.tensor(rec['xy'],dtype=torch.float32)
                obs=xy[:,:8]
                x,num=eq_input(xy,neighbors(obs.numpy(),mode))
                pred=eq_forward(net,x.cuda(),num).transpose(0,1).cpu()
                yield obs,xy[:,8:],pred,None
        stream=predict()
    else:
        if name=='Singular':setup_singular(repo)
        runner=adapters.eigen_family(MODELS[name],str(out/'config.json'),'fit',str(DATA))
        stream=runner(20,name=='Singular')
    total=pos=tp=fp=0; seen=set()
    dst=out/(mode+'.csv.gz')
    part=dst.with_suffix('.part')
    with gzip.open(part,'wt',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['recording','frame','agent_i','agent_j','observed_event','votes'])
        for obs,gt,pred,_ in stream:
            obs,gt,pred=map(np.asarray,(obs,gt,pred))
            assert pred.shape==(20,len(obs),12,2) and np.isfinite(pred).all()
            matches=[rec for rec in by_size[len(obs)] if np.max(abs(obs-rec['xy'][:,:8]))<.002
                     and np.max(abs(gt-rec['xy'][:,8:]))<.002]
            assert len(matches)==1
            rec,=matches
            key=(rec['video'],rec['frame']);assert key not in seen;seen.add(key)
            a,b=np.triu_indices(len(obs),1)
            xy=rec['xy']
            distances=np.linalg.norm(xy[a]-xy[b],axis=-1)
            keep=distances[:,:8].min(1)>3.
            a,b=a[keep],b[keep]
            y=distances[keep,8:].min(1)<1.5
            votes=(np.linalg.norm(pred[:,a]-pred[:,b],axis=-1).min(-1)<1.5).sum(0)
            flag=votes>=10
            tp+=int((flag&y).sum());fp+=int((flag&~y).sum());total+=len(y);pos+=int(y.sum())
            writer.writerows((*key,rec['ids'][i],rec['ids'][j],int(label),int(vote))
                             for i,j,label,vote in zip(a,b,y,votes))
    assert (len(seen),total,pos)==(len(records),spec['pairs'],spec['positives'])
    part.replace(dst)
    atomic_json(out/(mode+'.json'),dict(model=name,mode=mode,tp=tp,fp=fp,fn=pos-tp,tn=total-pos-fp,
                test_windows=len(seen),pairs=total,positive=pos,threshold_votes=10))


if __name__=='__main__':
    with torch.no_grad():score(*sys.argv[1:])

