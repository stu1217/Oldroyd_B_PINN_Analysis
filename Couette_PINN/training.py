"""Shared deterministic full-grid optimization and postprocessing utilities."""
from __future__ import annotations
import argparse
import copy
import csv
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import couette_core as core

BASE=Path(__file__).resolve().parent
VERSION=1


def add_args(p, experiment):
    p.add_argument('--device', default='auto')
    p.add_argument('--outdir', default=f'couette_{experiment}_runs')
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--chunk',type=int,default=64)
    p.add_argument('--adam-steps',type=int,default=50000)
    p.add_argument('--adam-lr',type=float,default=1e-3)
    p.add_argument('--eval-nx',type=int,default=151)
    p.add_argument('--eval-ny',type=int,default=151)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--fresh',action='store_true',help='Reject existing checkpoint instead of resuming')
    p.add_argument('--log-every',type=int,default=500)
    return p


def root_dir(a):
    p=Path(a.outdir).expanduser()
    return p if p.is_absolute() else BASE/p


def config(a, seed):
    c=core.Config(hidden=a.width,chunk=a.chunk,lr=a.adam_lr,seed=seed)
    if min(a.width,a.chunk,a.adam_steps,a.eval_nx,a.eval_ny,a.log_every)<1 or a.adam_lr<=0:
        raise ValueError('Invalid positive configuration')
    return c


def save_atomic(obj, path):
    tmp=path.with_name(path.name+'.tmp')
    torch.save(obj,tmp);os.replace(tmp,path)


def write_json(path, obj):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    os.replace(tmp,path)


def write_csv(path,rows):
    if not rows: return
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,path)


def check_loss(v, parts):
    if not math.isfinite(v) or v<0 or not all(math.isfinite(x) and x>=0 for x in parts.values()):
        raise FloatingPointError(f'Invalid loss: {v}, {parts}')


def loss(model,grids,c,backward=False):
    with torch.enable_grad():
        v,parts=core.compute_full_loss(model,grids,c,backward)
    check_loss(v,parts)
    return v,parts


def matrix(b):
    return torch.stack((torch.stack((b[:,0],b[:,1]),dim=-1),
                        torch.stack((b[:,1],b[:,2]),dim=-1)),dim=-2)


@torch.no_grad()
def error_metrics(model,c,nx=151,ny=151):
    """Section 3.2 terminal energy. Double-precision evaluation of same weights.
    SPD congruence S=L_*^{-1} B_pred L_*^{-T}. Eigenvalues of S equal those
    of B_pred B_*^{-1}. Evaluate h = sum(q-log1p(q)) stably near q=0.
    """
    device=next(model.parameters()).device
    ev=copy.deepcopy(model).to(dtype=torch.float64).eval()
    t=torch.tensor([c.T],device=device,dtype=torch.float64)
    X=core.mesh_txy(t,core.midpoints(nx,c.length,device,torch.float64),
                     core.midpoints(ny,c.height,device,torch.float64))
    acc=torch.zeros(5,device=device,dtype=torch.float64)
    for z in X.split(4096):
        u,p,b=ev(z); e=core.exact_fields(z,c)
        be=matrix(e['B']); bp=matrix(b)
        L=torch.linalg.cholesky(be)
        # Compute the relative perturbation rather than subtracting identity
        # from the fully formed matrix. This is stable for very small errors.
        F=bp-be
        a=torch.linalg.solve_triangular(L,F,upper=False)
        S=torch.linalg.solve_triangular(L,a.transpose(-2,-1),upper=False).transpose(-2,-1)
        S=0.5*(S+S.transpose(-2,-1))
        q=torch.linalg.eigvalsh(S)
        if not torch.isfinite(q).all() or (q<=-1).any():
            raise FloatingPointError('Nonpositive relative conformation eigenvalue')
        h=torch.where(q.abs()<1e-4, q.square()*(0.5-q/3+q.square()/4-q.pow(3)/5), q-torch.log1p(q)).sum(-1)
        if not torch.isfinite(h).all() or (h < -1e-13).any():
            raise FloatingPointError('Invalid relative entropy density')
        acc[0]+=(u-e['vel']).square().sum(); acc[1]+=h.clamp_min(0).sum()
        acc[2]+=F.square().sum(); acc[3]+=e['vel'].square().sum(); acc[4]+=be.square().sum()
    a0,a1,a2,a3,a4=(acc*(c.length*c.height/(nx*ny))).cpu().tolist()
    ek=0.5*c.rho*a0; ee=c.eta_p/(2*c.lam)*a1
    return dict(epsilon=ek+ee,E_kinetic=ek,E_entropy=ee,u_L2=math.sqrt(a0),B_L2=math.sqrt(a2),
                u_relative_L2=math.sqrt(a0/a3),B_relative_L2=math.sqrt(a2/a4))


def signature(a,c,experiment):
    d=asdict(c); d.pop('chunk') # chunk is only a memory/performance setting
    return {'experiment':experiment,'config':d,'adam_steps':a.adam_steps,
            'eval_nx':a.eval_nx,'eval_ny':a.eval_ny,
            'lbfgs_steps':getattr(a,'lbfgs_steps',0),'lbfgs_lr':getattr(a,'lbfgs_lr',None),
            'lbfgs_history':getattr(a,'lbfgs_history',None),'record_every':getattr(a,'record_every',None)}


def train(a,seed,experiment):
    c=config(a,seed); device=core.get_device(a.device); core.configure_seed(seed)
    d=root_dir(a)/f'seed_{seed}';d.mkdir(parents=True,exist_ok=True); path=d/'checkpoint_last.pth'
    sig=signature(a,c,experiment)
    if a.fresh and path.exists(): raise FileExistsError(path)
    chk=torch.load(path,map_location='cpu',weights_only=False) if path.exists() else None
    if chk and (chk['version']!=VERSION or chk['signature']!=sig):
        raise ValueError(f'Incompatible checkpoint {path}; use a new output directory.')
    ad=int(chk['adam_done']) if chk else 0; lb=int(chk['lbfgs_done']) if chk else 0
    effective=int(chk['effective']) if chk else 0; closures=int(chk['closures']) if chk else 0
    history=chk['history'] if chk else []; records=chk['records'] if chk else []
    phase=chk['phase'] if chk else 'adam'
    dtype=torch.float64 if phase=='lbfgs' else torch.float32
    model=core.OldroydB_PINN(c).to(device=device,dtype=dtype)
    if chk: model.load_state_dict(chk['model_state'])
    print(f'[{experiment}] seed={seed} device={device} grid={c.nx}x{c.ny}x{c.nt} width={c.hidden} resume Adam={ad} LBFGS={lb}',flush=True)
    write_json(d/'manifest.json',sig)
    def save(opt,phase,v,parts):
        save_atomic({'version':VERSION,'signature':sig,'phase':phase,'adam_done':ad,'lbfgs_done':lb,
                     'effective':effective,'closures':closures,'model_state':model.state_dict(),
                     'optimizer_state':opt.state_dict(),'history':history,'records':records,
                     'final_loss':v,'final_parts':parts},path)
        write_csv(d/'loss_history.csv',history)
        if records:write_csv(d/'observations.csv',records)
    def log(phase,step,v,parts,delta=0.,nc=0):
        history.append(dict(phase=phase,step=step,Training_Loss=v,**parts,param_delta=delta,closure_calls=nc))
        print(f'[{phase}] seed={seed} step={step} loss={v:.8e} delta={delta:.2e} closures={nc}',flush=True)
    if ad<a.adam_steps:
        opt=torch.optim.Adam(model.parameters(),lr=a.adam_lr)
        if chk:opt.load_state_dict(chk['optimizer_state'])
        grids=core.build_grids(c,device,torch.float32)
        for k in range(ad+1,a.adam_steps+1):
            model.train();opt.zero_grad(set_to_none=True);loss(model,grids,c,True);opt.step();ad=k
            record=experiment=='B' and k%a.record_every==0
            log_now=k==1 or k%a.log_every==0 or k==a.adam_steps or record
            save_now=record or k==a.adam_steps or (experiment=='A' and k%1000==0)
            if log_now or save_now:
                model.eval();v,parts=loss(model,grids,c)
                if log_now:log('adam',k,v,parts)
                if record:
                    metrics=error_metrics(model,c,a.eval_nx,a.eval_ny)
                    records.append(dict(seed=seed,epoch=k,Training_Loss=v,**metrics))
                    print(f'[observation] seed={seed} epoch={k} epsilon={metrics["epsilon"]:.8e}',flush=True)
                if save_now:save(opt,'adam',v,parts)
        del grids,opt
    if experiment=='A' and lb<a.lbfgs_steps:
        model.to(dtype=torch.float64);grids=core.build_grids(c,device,torch.float64)
        opt=torch.optim.LBFGS(model.parameters(),lr=a.lbfgs_lr,max_iter=1,max_eval=15,
                              history_size=a.lbfgs_history,line_search_fn='strong_wolfe',
                              tolerance_grad=1e-10,tolerance_change=1e-12)
        if chk and phase=='lbfgs':opt.load_state_dict(chk['optimizer_state'])
        for k in range(lb+1,a.lbfgs_steps+1):
            model.train();before=torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone();nc=0
            def closure():
                nonlocal nc
                nc+=1;opt.zero_grad(set_to_none=True);v,_=loss(model,grids,c,True)
                return torch.tensor(v,device=device,dtype=torch.float64)
            opt.step(closure);lb=k;closures+=nc
            after=torch.nn.utils.parameters_to_vector(model.parameters()).detach()
            delta=float(torch.linalg.vector_norm(after-before));scale=max(1.,float(torch.linalg.vector_norm(after)))
            effective+=int(delta>1e-14*scale)
            log_now=k==1 or k%50==0 or k==a.lbfgs_steps;save_now=k%100==0 or k==a.lbfgs_steps
            if log_now or save_now:
                model.eval();v,parts=loss(model,grids,c)
                if log_now:log('lbfgs',k,v,parts,delta,nc)
                if save_now:save(opt,'lbfgs',v,parts)
        del grids,opt
    # Always read authoritative LAST checkpoint; completed runs can regenerate outputs.
    last=torch.load(path,map_location='cpu',weights_only=False)
    model.to(dtype=torch.float64 if last['phase']=='lbfgs' else torch.float32)
    model.load_state_dict(last['model_state']); model.eval()
    write_csv(d/'loss_history.csv',last['history']);write_csv(d/'observations.csv',last['records'])
    result=dict(seed=seed,adam_done=last['adam_done'],lbfgs_done=last['lbfgs_done'],
                lbfgs_effective=last['effective'],lbfgs_closure_total=last['closures'],
                Training_Loss=last['final_loss'],**error_metrics(model,c,a.eval_nx,a.eval_ny))
    write_json(d/'training_result.json',result)
    print(f'[done] {d} {result}',flush=True)
    return model,c,d,result
