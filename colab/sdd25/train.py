"""Train a single pinned predictor and resume from the last committed Drive epoch."""
import argparse
import ast
import copy
import json
import math
import os
import pickle
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import types

from common import CODE, DATA, ET_NAMES, GRAPH, HOME_RUN, MODELS, PINS, atomic_json, source


def link(dst, target):
    if not dst.exists():
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.symlink_to(target,target_is_directory=target.is_dir())


def initialize(name):
    repo=source(MODELS[name])
    os.chdir(repo)
    if name=='Implicit':(repo/'pkls').mkdir(exist_ok=True)
    os.environ['BENCH_REPOS']=str(repo.parent)
    if name.endswith('-F'):os.environ['BENCH_VARIANT']='F'
    sys.path.insert(0,str(CODE/'bench_a'))
    import adapters
    sys.path.insert(0,str(repo))
    return repo


def graph(name, repo, out):
    link(repo/'datasets/sdd',DATA/'sdd')
    recipe={'STGCNN':['--lr','.01','--n_stgcnn','1','--n_txpcnn','5','--use_lrschd'],
            'DMRGCN':['--lr','.0001','--use_lrschd','--lr_sh_rate','32']}
    base=name.removesuffix('-F')
    if base=='DMRGCN':
        # Upstream imports a TensorBoard writer on module load; Drive JSON/logs record progress.
        class LogWriter:
            def __init__(self,*args,**kwargs): pass
            def close(self): pass
            def add_scalar(self,*args,**kwargs): pass
            def add_image(self,*args,**kwargs): pass
        for module in ('tensorboardX','torch.utils.tensorboard'):
            stub=types.ModuleType(module)
            stub.SummaryWriter=LogWriter
            sys.modules[module]=stub
    sys.argv=['train.py','--dataset','sdd','--tag','colab_'+name,'--batch_size','16',*recipe.get(base,[])]
    tree=ast.parse((repo/'train.py').read_text(encoding='utf8'))
    # Use upstream model, data loaders and epoch functions. Own the outer loop so it can resume.
    tree.body=[node for node in tree.body if not isinstance(node,ast.For) or not isinstance(node.target,ast.Name) or node.target.id!='epoch']
    ns={'__name__':'sdd_upstream_train','__file__':str(repo/'train.py')}
    exec(compile(tree,str(repo/'train.py'),'exec'),ns)
    if name.endswith('-F'):
        import pedwise
        assert pedwise.CHANGED
    (out/'args.pkl').write_bytes(pickle.dumps(ns['args']))
    def epoch(n):
        ns['train'](n)
        with torch.no_grad():
            if base=='Implicit': ns['vald']()
            elif base=='STGCNN':ns['vald'](n)
            else: ns['valid'](n)
        return float(ns['metrics']['val_loss'][-1])
    return SimpleNamespace(model=ns['model'],optimizer=ns['optimizer'],scheduler=ns.get('scheduler'),epoch=epoch)


def setup_singular(repo):
    # Each SDD scene has its own map in world coordinates. Pinned loader hard-codes ETH names.
    path=repo/'utils/dataloader.py'
    text=path.read_text()
    old='scene_img_map[scene_name] + "_vector_field.npy"'
    new='scene_img_map.get(scene_name,scene_name) + "_vector_field.npy"'
    if old in text:
        text=text.replace(old,new).replace('if dataset_name in ["eth",','if dataset_name in ["sdd", "eth",')
        path.write_text(text)
    assert new in path.read_text()
    # Drive does not support POSIX symlinks. Point the SDD loader directly at the persistent maps.
    oldsrc='parent_dir, dataset_name = os.path.split(parent_dir)'
    maps=(HOME_RUN/'inputs/maps').as_posix()
    source_text=path.read_text()
    if 'sdd25 map path' not in source_text:
        assert oldsrc in source_text
        path.write_text(source_text.replace(oldsrc,oldsrc+'\n            if dataset_name == "sdd": parent_dir = '+repr(maps)+'  # sdd25 map path'))
    anchor=repo/'SingularTrajectory/anchor.py'
    source_text=anchor.read_text()
    old='scale_xy = (nearest_endpoint_image - startpoint_image) / (endpoint_image[s] - startpoint_image)'
    if old in source_text:
        # A stationary coordinate can still lie on an obstacle. Interpolate that coordinate
        # to the nearest walkable endpoint instead of dividing by a zero displacement.
        line='prototype_image[s, :, :] = (prototype_image[s, :, :].copy() - startpoint_image) * scale_xy + startpoint_image'
        assert line in source_text
        indent=' '*20
        source_text=source_text.replace(old,('delta = endpoint_image[s] - startpoint_image\n'+indent+
            'flat = np.abs(delta) < 1e-8\n'+indent+
            'scale_xy = np.divide(nearest_endpoint_image-startpoint_image, delta, out=np.ones(2), where=~flat)'))
        source_text=source_text.replace(line,line+'\n'+indent+
            'if flat.any():\n'+indent+'    times = np.arange(1, len(prototype_image[s])+1) / len(prototype_image[s])\n'+indent+
            '    prototype_image[s][:,flat] = startpoint_image[flat] + times[:,None]*(nearest_endpoint_image-startpoint_image)[flat]')
        anchor.write_text(source_text)


def spectral(name, repo, out):
    singular=name=='Singular'
    if singular: setup_singular(repo)
    import baseline
    import utils
    import utils.trainer as trainers
    module=MODELS[name]
    kind='transformerdiffusion' if singular else ET_NAMES[name[3:]]
    cfg=repo/('config/config_example.json' if singular else 'config/eigentrajectory-{baseline}-univ.json')
    hp=json.loads(cfg.read_text())
    hp.update(dataset_dir=DATA.as_posix()+'/',dataset='sdd',baseline=kind,checkpoint_dir=out.as_posix(),
              batch_size=16,skip=1)
    atomic_json(out/'config.json',hp)
    h=utils.DotDict(hp)
    b=getattr(baseline,kind)
    hooks=utils.DotDict({k:getattr(b,k) for k in ('model_forward_pre_hook','model_forward','model_forward_post_hook')})
    clsname=('ST' if singular else 'ET')+kind+'Trainer'
    cls=next(v for k,v in vars(trainers).items() if k.lower()==clsname.lower())
    args=SimpleNamespace(test=False,tag='fit',gpu_id='0')
    trainer=cls(base_model=b.TrajectoryPredictor,model=getattr(__import__(module),module),hook_func=hooks,args=args,hyper_params=h)
    def epoch(n):
        trainer.train(n)
        trainer.valid(n)
        return float(trainer.log['val_loss'][-1])
    def init():
        # The ET reference appends validation futures when fitting its basis. Keep validation held out.
        ds=trainer.loader_train.dataset
        obs,future=utils.augment_trajectory(ds.obs_traj,ds.pred_traj)
        trainer.model.calculate_parameters(obs,future)
    return SimpleNamespace(model=trainer.model,optimizer=trainer.optimizer,scheduler=trainer.scheduler,
                           epoch=epoch,init=init)


def eq_input(xy, groups):
    x=torch.zeros(len(groups),3,8,2)
    n=torch.tensor([min(3,len(idx)) for idx in groups],dtype=torch.int,device='cuda')
    for i,idx in enumerate(groups):
        x[i,:min(len(idx),3)]=xy[idx[:3],:8]
    return x,n


def eq_forward(model,x,n):
    vel=torch.zeros_like(x)
    vel[:,:,1:]=x[:,:,1:]-x[:,:,:-1]
    vel[:,:,0]=vel[:,:,1]
    pred,_=model(vel.norm(dim=-1),x,vel,n)
    return pred[:,0]


def eqmotion(out):
    from eth_ucy.model_t import EqMotion
    net=EqMotion(in_node_nf=8,in_edge_nf=2,hidden_nf=64,in_channel=8,hid_channel=64,out_channel=12,
                 device=torch.device('cuda'),n_layers=4,recurrent=True,norm_diff=False,tanh=False).cuda()
    optimizer=torch.optim.Adam(net.parameters(),lr=.001)
    records=pickle.loads((DATA/'records.pkl').read_bytes())
    loaders={}
    for split in ('train','val'):
        batches=[]
        for rec in records[split]:
            xy=torch.tensor(rec['xy'],dtype=torch.float32)
            d=torch.cdist(xy[:,7],xy[:,7]).numpy()
            groups=[[i]+[j for j in np.argsort(d[i]) if j!=i and d[i,j]<5] for i in range(len(xy))]
            x,n=eq_input(xy,groups)
            batches.append((x,n.cpu(),xy[:,8:]))
        ds=torch.utils.data.TensorDataset(*(torch.cat(col) for col in zip(*batches)))
        loaders[split]=torch.utils.data.DataLoader(ds,batch_size=64,shuffle=split=='train')
    def epoch(n):
        for split,loader in loaders.items():
            fitting=split=='train'
            net.train(fitting)
            total=0.
            with torch.set_grad_enabled(fitting):
                for x,num,y in loader:
                    pred=eq_forward(net,x.cuda(),num.cuda())
                    loss=(pred-y.cuda()[:,None]).norm(dim=-1).mean(dim=-1).min(dim=1).values.mean()
                    if fitting:
                        optimizer.zero_grad();loss.backward();optimizer.step()
                    total+=float(loss.detach())*len(x)
        return total/len(loader.dataset)
    return SimpleNamespace(model=net,optimizer=optimizer,scheduler=None,epoch=epoch)


def sgcn(out):
    from baselines.sgcn import get_model,get_dataloader
    from baselines.converter import get_sgcn_identity
    net=get_model().cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    loaders={s:get_dataloader(str(DATA/'sdd')+'/',s,8,12,1)[0] for s in ('train','val')}
    def epoch(n):
        for s,loader in loaders.items():
            fit=s=='train'
            net.train(fit); total=0.;points=0
            with torch.set_grad_enabled(fit):
                for batch in loader:
                    x,y=[t.cuda() for t in batch[-2:]]
                    v=net(x,get_sgcn_identity(x.shape)).reshape_as(y.new_empty((*y.shape[:-1],5)))
                    mu=v[...,:2]; log_sd=v[...,2:4].clamp(-8,8)
                    err=(y[...,-2:]-mu)/log_sd.exp()
                    corr=v[...,4].tanh().clamp(-.999,.999)
                    var=1-corr.square()
                    loss=(log_sd.sum(-1)+.5*var.log()+
                          (err.square().sum(-1)-2*corr*err[...,0]*err[...,1])/(2*var)).mean()
                    if fit:
                        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
                    total+=float(loss.detach())*corr.numel();points+=corr.numel()
        return total/points
    return SimpleNamespace(model=net,optimizer=opt,scheduler=None,epoch=epoch)


def fit(name, epochs):
    assert torch.cuda.is_available()
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    out=HOME_RUN/'models'/name
    out.mkdir(parents=True,exist_ok=True)
    repo=initialize(name)
    if name in GRAPH: run=graph(name,repo,out)
    elif name=='EqMotion':run=eqmotion(out)
    elif name=='SGCN':run=sgcn(out)
    else:run=spectral(name,repo,out)
    slots=[out/'epoch-0.pt',out/'epoch-1.pt']
    best,first,best_weights=float('inf'),0,None
    # Alternate complete generations. The previous checkpoint also contains its own best weights.
    marker=out/'resume.json'
    if marker.exists():
        m=json.loads(marker.read_text())
        order=[m['slot'],1-m['slot']]
        for i in order:
            try:
                st=torch.load(slots[i],map_location='cpu',weights_only=False)
                assert st['name']==name and st['revision']==PINS[MODELS[name]][1]
                break
            except (OSError,RuntimeError,EOFError,ValueError,pickle.UnpicklingError):
                if i==order[-1]:raise
        run.model.load_state_dict(st['model'])
        run.optimizer.load_state_dict(st['optimizer'])
        if run.scheduler:run.scheduler.load_state_dict(st['scheduler'])
        torch.set_rng_state(st['rng']);torch.cuda.set_rng_state_all(st['cuda_rng'])
        random.setstate(st['python']);np.random.set_state(st['numpy'])
        best,first,best_weights=st['best'],st['epoch']+1,st['best_weights']
    elif hasattr(run,'init'):run.init()
    for n in range(first,epochs):
        loss=run.epoch(n)
        if not math.isfinite(loss):raise FloatingPointError((name,n,loss))
        if run.scheduler:run.scheduler.step()
        if loss<best:
            best=loss
            best_weights={k:t.detach().cpu().clone() for k,t in run.model.state_dict().items()}
        state=dict(name=name,revision=PINS[MODELS[name]][1],epoch=n,model=run.model.state_dict(),optimizer=run.optimizer.state_dict(),
                   scheduler=run.scheduler.state_dict() if run.scheduler else None,best=best,best_weights=best_weights,
                   rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python=random.getstate(),numpy=np.random.get_state())
        slot=n%2; part=slots[slot].with_suffix('.part')
        torch.save(state,part);part.replace(slots[slot])
        atomic_json(marker,dict(slot=slot,epoch=n+1,best=best,target=epochs))
        print(f'{name} epoch {n+1}/{epochs} | validation {loss:.6f}',flush=True)
    part=out/'best.part'
    torch.save(best_weights,part);part.replace(out/'best.pt')
    atomic_json(out/'trained.json',dict(model=name,epochs=epochs,validation=best,revision=PINS[MODELS[name]][1]))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=MODELS);parser.add_argument('--epochs',type=int,default=64)
    a=parser.parse_args();fit(a.name,a.epochs)

