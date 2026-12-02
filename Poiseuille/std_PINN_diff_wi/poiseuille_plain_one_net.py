#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Steady exact plane Poiseuille benchmark for DIFFUSIVE Oldroyd-B PINNs.

Spatial domain [0,6]x[0,1]; time [0,2]; Wi=lambda=1 by default.
Fixed tensor-product MIDPOINT quadrature is used for PDE, Dirichlet, traction,
conformation Neumann and initial residuals. All quadrature points contribute
at every Adam update; --chunk only changes memory usage.

One shared two-hidden-layer tanh network outputs six raw physical fields:
velocity (2), pressure (1), symmetric conformation (3). No Cholesky, no
softplus, and no SPD guarantee. Other PDE residuals and midpoint quadrature
are IDENTICAL to the proposed three-network benchmark.

The exact steady state has a diffusion-corrected B11. The initial condition is
THIS STEADY PROFILE, *not* a quiescent start-up. If you need transient start-up,
use a separate benchmark, not this manufactured steady profile.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    L: float = 6.0
    H: float = 1.0
    T: float = 2.0
    rho: float = 1.0
    eta_s: float = 0.1
    eta_p: float = 0.9
    lam: float = 1.0
    alpha: float = 0.001
    U0: float = 0.4
    hidden: int = 444
    nx: int = 72
    ny: int = 12
    nt: int = 24
    epochs: int = 50_000
    lr: float = 1.0e-3
    chunk: int = 128
    seed: int = 42
    # Group weights; quadrature geometric measures are supplied separately.
    w_mom: float = 1.0
    w_B: float = 1.0
    w_div: float = 1.0
    w_init: float = 1.0
    w_D: float = 10.0
    w_N: float = 10.0
    device: str = "auto"
    save_every: int = 1000
    log_every: int = 500
    # Field plotting grid (endpoint-inclusive), separate from training midpoints.
    plot_nx: int = 241
    plot_ny: int = 101
    # For final scalar errors use the SAME independent spatial midpoint grid.
    test_nx: int = 301
    test_ny: int = 151
    plot_batch: int = 4096
    outdir: str = "poiseuille_plain_Wi1_midpoint"


def arguments():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for key, default in asdict(Config()).items():
        flag = "--" + key.replace('_', '-')
        if isinstance(default, int):
            p.add_argument(flag, type=int, default=default)
        elif isinstance(default, float):
            p.add_argument(flag, type=float, default=default)
        else:
            p.add_argument(flag, type=str, default=default)
    p.add_argument('--check-only', action='store_true',
                   help='Verify exact PDE and boundary residuals in float64; no training')
    p.add_argument('--plot-only', action='store_true',
                   help='Load checkpoint and generate plots/metrics without training')
    p.add_argument('--skip-plots', action='store_true')
    p.add_argument('--fresh', action='store_true',
                   help='Reject a previous checkpoint, do not overwrite it')
    a=p.parse_args()
    return Config(**{k:getattr(a,k) for k in asdict(Config()).keys()}),a


def device_for(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=torch.device(name)
    if d.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available')
    return d


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def grad(value, xyz):
    return torch.autograd.grad(value, xyz,
                               grad_outputs=torch.ones_like(value),
                               create_graph=True, retain_graph=True)[0]


class SubNet(nn.Module):
    def __init__(self, out_dim, hidden):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(3,hidden),nn.Tanh(),
                               nn.Linear(hidden,hidden),nn.Tanh(),
                               nn.Linear(hidden,out_dim))
        for layer in self.net:
            if isinstance(layer,nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
    def forward(self,x):
        return self.net(x)


class PlainOneNetOldroydB(nn.Module):
    """One 3->hidden->hidden->6 MLP; direct symmetric B components."""
    def __init__(self, c):
        super().__init__()
        self.net = SubNet(6, c.hidden)

    def forward(self, z):
        out = self.net(z)
        return out[:, 0:2], out[:, 2:3], out[:, 3:6]



def exact_fields(z,c):
    # Input ordering is (t,x,y), consistent with the original Poiseuille code.
    x=z[:,1:2]; y=z[:,2:3]
    gamma=c.U0*(1.0-2.0*y/c.H)/c.H
    u=c.U0*(y/c.H)*(1.0-y/c.H)
    v=0.0*y  # preserves autograd connection for symbolic verification
    p=2.0*(c.eta_s+c.eta_p)*c.U0*(c.L-x)/(c.H*c.H)
    # gamma'(y) = -2 U0/H^2; B11'' = 4 lambda^2 gamma'^2.
    correction=4.0*c.alpha*(c.lam**3)*(2.0*c.U0/(c.H*c.H))**2
    B11=1.0+2.0*c.lam*c.lam*gamma*gamma+correction
    B12=c.lam*gamma
    B22=1.0+0.0*y
    return torch.cat((u,v),dim=1),p,torch.cat((B11,B12,B22),dim=1)


class ExactModel(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c
    def forward(self,z):
        return exact_fields(z,self.c)


def frob3sq(B):
    return B[:,0]**2+2.0*B[:,1]**2+B[:,2]**2


def sqvector(arr):
    return torch.sum(arr*arr,dim=1)


def derivatives_for_pde(model,z,c):
    uv,p,B=model(z)
    u=uv[:,0:1];v=uv[:,1:2]
    b11=B[:,0:1];b12=B[:,1:2];b22=B[:,2:3]
    du=grad(u,z);dv=grad(v,z);dp=grad(p,z)
    db11=grad(b11,z);db12=grad(b12,z);db22=grad(b22,z)
    ut,ux,uy=du[:,0:1],du[:,1:2],du[:,2:3]
    vt,vx,vy=dv[:,0:1],dv[:,1:2],dv[:,2:3]
    p_x,p_y=dp[:,1:2],dp[:,2:3]
    b11_t,b11_x,b11_y=db11[:,0:1],db11[:,1:2],db11[:,2:3]
    b12_t,b12_x,b12_y=db12[:,0:1],db12[:,1:2],db12[:,2:3]
    b22_t,b22_x,b22_y=db22[:,0:1],db22[:,1:2],db22[:,2:3]
    uxx=grad(ux,z)[:,1:2];uyy=grad(uy,z)[:,2:3]
    vxx=grad(vx,z)[:,1:2];vyy=grad(vy,z)[:,2:3]
    uxy=grad(uy,z)[:,1:2];vxy=grad(vx,z)[:,2:3]
    lap11=grad(b11_x,z)[:,1:2]+grad(b11_y,z)[:,2:3]
    lap12=grad(b12_x,z)[:,1:2]+grad(b12_y,z)[:,2:3]
    lap22=grad(b22_x,z)[:,1:2]+grad(b22_y,z)[:,2:3]
    # -2 eta_s div D(u), without assuming that the neural u is divergence-free.
    rmomx=(c.rho*(ut+u*ux+v*uy)+p_x
           -c.eta_s*(2.0*uxx+uyy+vxy)
           -(c.eta_p/c.lam)*(b11_x+b12_y))
    rmomy=(c.rho*(vt+u*vx+v*vy)+p_y
           -c.eta_s*(vxx+2.0*vyy+uxy)
           -(c.eta_p/c.lam)*(b12_x+b22_y))
    rb11=(b11_t+u*b11_x+v*b11_y - 2.0*(ux*b11+uy*b12)
          +(b11-1.0)/c.lam-c.alpha*lap11)
    rb12=(b12_t+u*b12_x+v*b12_y
          -(ux*b12+uy*b22+vx*b11+vy*b12)
          +b12/c.lam-c.alpha*lap12)
    rb22=(b22_t+u*b22_x+v*b22_y-2.0*(vx*b12+vy*b22)
          +(b22-1.0)/c.lam-c.alpha*lap22)
    return (torch.cat((rmomx,rmomy),dim=1),
            torch.cat((rb11,rb12,rb22),dim=1), ux+vy)


def outlet_residuals(model,z,c):
    # The outward normal at x=L is n=(1,0), so the traction is (sigma_xx,sigma_yx).
    uv,p,B=model(z)
    u,v=uv[:,0:1],uv[:,1:2]
    ugrad=grad(u,z);vgrad=grad(v,z)
    g11=grad(B[:,0:1],z)
    g12=grad(B[:,1:2],z)
    g22=grad(B[:,2:3],z)
    traction=torch.cat((-p+2.0*c.eta_s*ugrad[:,1:2]
                        +(c.eta_p/c.lam)*(B[:,0:1]-1.0),
                        c.eta_s*(ugrad[:,2:3]+vgrad[:,1:2])
                        +(c.eta_p/c.lam)*B[:,1:2]),dim=1)
    _,p_star,B_star=exact_fields(z,c)
    # gamma(y)=B_star_xy/lambda, exact u_x=0, exact p(L)=0
    gamma=B_star[:,1:2]/c.lam
    target=torch.cat((-p_star+(c.eta_p/c.lam)*(B_star[:,0:1]-1.0),
                      (c.eta_s+c.eta_p)*gamma),dim=1)
    rB=c.alpha*torch.cat((g11[:,1:2],g12[:,1:2],g22[:,1:2]),dim=1)
    return traction-target,rB


def midpoints(n,lo,hi,dtype=torch.float32):
    return lo+(torch.arange(n,dtype=dtype)+0.5)*(hi-lo)/n


def cartesian_txy(t,x,y):
    return torch.cartesian_prod(t,x,y)


def fixed_midpoint_sets(c):
    t=midpoints(c.nt,0,c.T);x=midpoints(c.nx,0,c.L);y=midpoints(c.ny,0,c.H)
    t0=torch.tensor([0.],dtype=t.dtype)
    x0=torch.tensor([0.],dtype=x.dtype)
    xL=torch.tensor([c.L],dtype=x.dtype)
    y0=torch.tensor([0.],dtype=y.dtype)
    yH=torch.tensor([c.H],dtype=y.dtype)
    dx=c.L/c.nx;dy=c.H/c.ny;dt=c.T/c.nt
    return {
        'interior':(cartesian_txy(t,x,y),dx*dy*dt),
        'inlet':(cartesian_txy(t,x0,y),dt*dy),
        'lower_wall':(cartesian_txy(t,x,y0),dt*dx),
        'upper_wall':(cartesian_txy(t,x,yH),dt*dx),
        'outlet':(cartesian_txy(t,xL,y),dt*dy),
        'initial':(cartesian_txy(t0,x,y),dx*dy),
    }


def component_keys():
    return ('mom','constitutive','div','u_D','B_D','traction','B_N','u_init','B_init')


def loss_parts_for_chunk(model,z,key,c):
    if key == 'interior':
        mom,rb,rdiv=derivatives_for_pde(model,z,c)
        return {'mom':c.w_mom*sqvector(mom),
                'constitutive':c.w_B*frob3sq(rb),
                'div':c.w_div*rdiv[:,0]**2}
    if key in ('inlet','lower_wall','upper_wall'):
        uv,_,B=model(z)
        uv_star,_,B_star=exact_fields(z,c)
        return {'u_D':c.w_D*sqvector(uv-uv_star),
                'B_D':c.w_D*frob3sq(B-B_star)}
    if key == 'outlet':
        traction,rB=outlet_residuals(model,z,c)
        return {'traction':c.w_N*sqvector(traction),
                'B_N':c.w_N*frob3sq(rB)}
    if key == 'initial':
        uv,_,B=model(z)
        uv_star,_,B_star=exact_fields(z,c)
        return {'u_init':c.w_init*sqvector(uv-uv_star),
                'B_init':c.w_init*frob3sq(B-B_star)}
    raise ValueError(key)


def full_weighted_loss(model,grid,c,device,backward):
    """Exact gradient of the WHOLE fixed weighted quadrature objective.

    Each chunk is a term of the same deterministic objective, not a minibatch.
    Backward accumulates gradients over all chunks BEFORE one Adam update.
    """
    sums={k:0.0 for k in component_keys()}
    for name,(nodes,w) in grid.items():
        for i in range(0,len(nodes),c.chunk):
            z=nodes[i:i+c.chunk].to(device).detach().requires_grad_(name in ('interior','outlet'))
            parts=loss_parts_for_chunk(model,z,name,c)
            terms={k:torch.sum(v)*w for k,v in parts.items()}
            val=sum(terms.values())
            if not bool(torch.isfinite(val).item()):
                raise FloatingPointError(f'Non-finite weighted loss at {name}, slice {i}')
            if backward:
                val.backward()
            for k,term in terms.items():
                sums[k]+=float(term.detach())
    sums['total']=sum(sums.values())
    return sums


def validate_exact(c):
    dev=torch.device('cpu')
    model=ExactModel(c).to(device=dev,dtype=torch.float64)
    t=torch.linspace(0.15*c.T,0.9*c.T,3,dtype=torch.float64)
    x=torch.linspace(0.1*c.L,0.85*c.L,4,dtype=torch.float64)
    y=torch.linspace(0.08*c.H,0.92*c.H,5,dtype=torch.float64)
    z=cartesian_txy(t,x,y).requires_grad_(True)
    mom,rb,div=derivatives_for_pde(model,z,c)
    zn=cartesian_txy(t,torch.tensor([c.L],dtype=torch.float64),y).requires_grad_(True)
    tr,nb=outlet_residuals(model,zn,c)
    checks={'momentum':float(mom.abs().max().detach()),
            'conformation':float(rb.abs().max().detach()),
            'divergence':float(div.abs().max().detach()),
            'outlet_traction':float(tr.abs().max().detach()),
            'outlet_B_Neumann':float(nb.abs().max().detach())}
    print('[Exact solution consistency check]')
    for k,v in checks.items():print(f'  {k:24s}: {v:.4e}')
    if max(checks.values())>1e-10:
        raise AssertionError('Exact solution does not satisfy the PDE and mixed boundary conditions')
    return checks


def atomic_save(obj,p):
    tmp=p.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,p)


def write_config(c,out):
    (out/'config.json').write_text(json.dumps(asdict(c),indent=2,ensure_ascii=False),encoding='utf8')


def checkpoint(model,opt,epoch,c,path,loss):
    atomic_save({'epoch':epoch,'model_state':model.state_dict(),
                 'optimizer_state':opt.state_dict(),
                 'config':asdict(c), 'loss':loss},path)


def assert_same_problem(old,c):
    allowed={'epochs','device','chunk','log_every','save_every','plot_nx','plot_ny',
             'test_nx','test_ny','plot_batch','outdir'}
    mismatch=[k for k,v in asdict(c).items() if k not in allowed and old.get(k)!=v]
    if mismatch:raise ValueError(f'Checkpoint differs in physical/model/quadrature settings: {mismatch}')


def train(c,out,dev,fresh=False):
    ck=out/'checkpoint_last.pth'
    if fresh and ck.exists():raise FileExistsError('Checkpoint already exists: '+str(ck))
    set_seed(c.seed)
    model=PlainOneNetOldroydB(c).to(dev)
    print(f"[model] Single MLP, trainable parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    optimizer=torch.optim.Adam(model.parameters(),lr=c.lr)
    start=0
    if ck.exists():
        state=torch.load(ck,map_location=dev,weights_only=False)
        assert_same_problem(state['config'],c)
        model.load_state_dict(state['model_state'],strict=True)
        optimizer.load_state_dict(state['optimizer_state'])
        start=int(state['epoch'])
        print(f'[resume] {start} Adam steps completed',flush=True)
    grids=fixed_midpoint_sets(c)
    sizes={k:len(v[0]) for k,v in grids.items()}
    print('[midpoint quadrature counts]',sizes,'sum=',sum(sizes.values()),flush=True)
    print('[optimizer] Adam lr=',c.lr,'epochs=',c.epochs,'device=',str(dev),'chunk=',c.chunk,flush=True)
    if c.epochs<start:raise ValueError('Requested epochs lower than checkpoint epoch')
    logpath=out/'loss_history.csv'
    for epoch in range(start+1,c.epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True)
        # Full-grid backprop, one update per epoch; no random resampling.
        pre=full_weighted_loss(model,grids,c,dev,backward=True)
        optimizer.step()
        do_log=(epoch==1 or epoch==c.epochs or epoch%c.log_every==0)
        do_save=(epoch==c.epochs or epoch%c.save_every==0)
        if do_log or do_save:
            model.eval()
            post=full_weighted_loss(model,grids,c,dev,backward=False)
            if do_log:
                new=not logpath.exists()
                with logpath.open('a',newline='',encoding='utf8') as f:
                    w=csv.DictWriter(f,fieldnames=['epoch',*component_keys(),'total'])
                    if new:w.writeheader()
                    w.writerow({'epoch':epoch,**post})
                print(f'[Adam] epoch {epoch}/{c.epochs} pre={pre["total"]:.7e} '
                      f'post={post["total"]:.7e}',flush=True)
            if do_save:
                checkpoint(model,optimizer,epoch,c,ck,post['total'])
    if start==c.epochs:
        print('[training] requested epochs already completed; loading final checkpoint',flush=True)
    return model


def batch_forward(model,z,dev,batch):
    values=[]
    with torch.no_grad():
        for i in range(0,len(z),batch):
            v=model(z[i:i+batch].to(device=dev))
            values.append(tuple(q.detach().cpu() for q in v))
    return tuple(torch.cat([q[j] for q in values],dim=0) for j in range(3))


def true_err_metrics(model,c,dev):
    dtype=torch.float32
    xs=midpoints(c.test_nx,0,c.L,dtype=dtype)
    ys=midpoints(c.test_ny,0,c.H,dtype=dtype)
    z=cartesian_txy(torch.tensor([c.T],dtype=dtype),xs,ys)
    uv,p,B=batch_forward(model,z,dev,c.plot_batch)
    ue,pe,Be=exact_fields(z,c)
    du=uv-ue; db=B-Be
    # Integrate over Omega=[0,6]x[0,1], NOT just mean-square (area is six).
    area=c.L*c.H
    u_L2=math.sqrt(area*float((du*du).sum(dim=1).mean()))
    B_L2=math.sqrt(area*float(frob3sq(db).mean()))
    kinetic=0.5*c.rho*area*float((du*du).sum(dim=1).mean())
    # For SPD B and B*: h=tr(B B*^{-1})-ln det(B B*^{-1})-2.
    # Carry out det/log/trace in double precision to avoid catastrophic
    # cancellation when the prediction is close to the exact tensor.
    B64=B.double(); Be64=Be.double()
    b11,b12,b22=B64[:,0],B64[:,1],B64[:,2]
    e11,e12,e22=Be64[:,0],Be64[:,1],Be64[:,2]
    de=e11*e22-e12*e12
    dpred=b11*b22-b12*b12
    trace=(b11*e22 + b22*e11-2*b12*e12)/de
    hrel=trace-torch.log(torch.where((dpred>0)&(de>0), dpred/de, torch.ones_like(dpred)))-2.0
    spd_valid=(de>0)&(dpred>0)&(b11>0)&(b22>0)
    spd_fraction=float(spd_valid.double().mean())
    if bool(torch.all(spd_valid)):
        entropy=(c.eta_p/(2*c.lam))*area*float(hrel.double().mean())
        epsilon=kinetic+entropy
        min_rel_entropy_density=float(hrel.min())
    else:
        # The relative-entropy functional is undefined for non-SPD B;
        # do not clamp eigenvalues or fabricate a physical epsilon.
        entropy=None; epsilon=None; min_rel_entropy_density=None
    rmse_u=math.sqrt(float((du*du).sum(dim=1).mean()))
    rel_u=u_L2/max(1e-15,math.sqrt(area*float((ue*ue).sum(dim=1).mean())))
    rel_B=B_L2/max(1e-15,math.sqrt(area*float(frob3sq(Be).mean())))
    return dict(T=c.T,domain_area=area,points=len(z),epsilon=epsilon,
                E_kinetic=kinetic,E_entropy=entropy,u_L2=u_L2,B_L2=B_L2,
                u_RMSE=rmse_u,u_relative_L2=rel_u,B_relative_L2=rel_B,
                spd_valid_fraction=spd_fraction,
                min_rel_entropy_density=min_rel_entropy_density)


def generate_plots(model,c,out,dev):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm

    x=np.linspace(0,c.L,c.plot_nx,dtype=np.float32)
    y=np.linspace(0,c.H,c.plot_ny,dtype=np.float32)
    X,Y=np.meshgrid(x,y)
    nodes=torch.from_numpy(np.stack([np.full(X.size,c.T,dtype=np.float32),
                                     X.reshape(-1),Y.reshape(-1)],axis=1))
    u,p,B=batch_forward(model,nodes,dev,c.plot_batch)
    ue,pe,Be=exact_fields(nodes,c)
    def field(uv,p,B):
        return {
          'u':uv[:,0].numpy().reshape(Y.shape),
          'v':uv[:,1].numpy().reshape(Y.shape),
          'p':p[:,0].numpy().reshape(Y.shape),
          'tau_xx':((c.eta_p/c.lam)*(B[:,0]-1)).numpy().reshape(Y.shape),
          'tau_xy':((c.eta_p/c.lam)*B[:,1]).numpy().reshape(Y.shape),
          'tau_yy':((c.eta_p/c.lam)*(B[:,2]-1)).numpy().reshape(Y.shape),
        }
    pred=field(u,p,B);exact=field(ue,pe,Be)
    np.savez_compressed(out/'poiseuille_field_data.npz',X=X,Y=Y,
                        **{f'{k}_pred':v for k,v in pred.items()},
                        **{f'{k}_exact':v for k,v in exact.items()})
    for key in pred:
        a=pred[key]; b=exact[key];err=np.abs(a-b)
        lo=float(min(a.min(),b.min()));hi=float(max(a.max(),b.max()))
        if hi-lo<1e-12:
            gap=max(1e-7,abs(hi)*1e-5)
            lo-=gap;hi+=gap
        signed=(key in ('v','tau_xy','tau_yy'))
        if signed:
            extreme=max(abs(lo),abs(hi),1e-10)
            norm=TwoSlopeNorm(vmin=-extreme,vcenter=0.,vmax=extreme)
            cmap='coolwarm'
        else:
            norm=Normalize(vmin=lo,vmax=hi)
            cmap='viridis'
        fig,axes=plt.subplots(1,3,figsize=(17.0,3.6),layout='constrained')
        for ax,arr,title in [(axes[0],a,'PINN prediction'),
                             (axes[1],b,'Analytical solution')]:
            img=ax.pcolormesh(X,Y,arr,cmap=cmap,norm=norm,shading='auto')
            ax.set_xlabel('x');ax.set_ylabel('y')
            ax.set_title(title)
            ax.set_xlim(0,c.L);ax.set_ylim(0,c.H)
        # One single normalization *and one colorbar* are shared across 0 and 1.
        fig.colorbar(img,ax=list(axes[:2]),label=key,shrink=.95)
        en=max(float(err.max()),1e-12)
        imerr=axes[2].pcolormesh(X,Y,err,cmap='magma',vmin=0,vmax=en,shading='auto')
        fig.colorbar(imerr,ax=axes[2],label='Absolute error',shrink=.95)
        axes[2].set_title('Absolute error')
        axes[2].set_xlabel('x');axes[2].set_ylabel('y')
        axes[2].set_xlim(0,c.L);axes[2].set_ylim(0,c.H)
        fig.suptitle(f'Steady Oldroyd-B Poiseuille | {key} | lambda={c.lam:g}, t={c.T:g}')
        fig.savefig(out/f'compare_{key}.png',dpi=250)
        fig.savefig(out/f'compare_{key}.pdf')
        plt.close(fig)
    # Useful 1D comparison at x=L/2 as in conventional Poiseuille validation.
    yy=np.linspace(0,c.H,201,dtype=np.float32)
    coords=torch.tensor(np.stack((np.full_like(yy,c.T),np.full_like(yy,c.L/2),yy),axis=1))
    u,p,B=batch_forward(model,coords,dev,c.plot_batch)
    ue,pe,Be=exact_fields(coords,c)
    pred1=field_1d(u,p,B,c);exact1=field_1d(ue,pe,Be,c)
    fig,axs=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
    for ax,key in zip(axs,['u','tau_xx','tau_xy']):
        ax.plot(yy,exact1[key],'-',lw=2,label='Exact')
        ax.plot(yy,pred1[key],'--',lw=1.7,label='PINN')
        ax.set_xlabel('y');ax.set_title(key);ax.grid(alpha=.2)
    axs[0].set_ylabel('Profile value');axs[-1].legend()
    fig.suptitle(f'Poiseuille cross-section x={c.L/2:g}, t={c.T:g}')
    fig.savefig(out/'profiles_x3.png',dpi=250)
    plt.close(fig)
    return {key:dict(color_min=float(min(pred[key].min(),exact[key].min())),
                     color_max=float(max(pred[key].max(),exact[key].max())),
                     max_abs=float(np.max(np.abs(pred[key]-exact[key])))) for key in pred}


def field_1d(uv,p,B,c):
    return {'u':uv[:,0].numpy(),
            'tau_xx':((c.eta_p/c.lam)*(B[:,0]-1)).numpy(),
            'tau_xy':((c.eta_p/c.lam)*B[:,1]).numpy()}


def main():
    c,args=arguments()
    if c.lam<=0 or c.alpha<=0 or c.H<=0 or c.L<=0 or c.T<=0:
        raise ValueError('Positive length, height, T, alpha, lambda are required')
    if min(c.nx,c.ny,c.nt,c.hidden,c.epochs,c.chunk,c.log_every,c.save_every,
           c.plot_nx,c.plot_ny,c.test_nx,c.test_ny,c.plot_batch)<1:
        raise ValueError('All grid, width and batch parameters must be positive')
    if c.lr<=0:raise ValueError('Adam learning rate must be positive')
    validate_exact(c)
    if args.check_only:return
    out=Path(c.outdir).expanduser();out.mkdir(parents=True,exist_ok=True)
    write_config(c,out)
    dev=device_for(c.device)
    if args.plot_only:
        ck=out/'checkpoint_last.pth'
        if not ck.exists():raise FileNotFoundError(str(ck))
        state=torch.load(ck,map_location=dev,weights_only=False)
        assert_same_problem(state['config'],c)
        model=PlainOneNetOldroydB(c).to(device=dev)
        model.load_state_dict(state['model_state'])
    else:
        model=train(c,out,dev,args.fresh)
    model.eval()
    metrics=true_err_metrics(model,c,dev)
    print('[final true errors]',json.dumps(metrics,indent=2),flush=True)
    (out/'metrics_t2.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    if not args.skip_plots:
        limits=generate_plots(model,c,out,dev)
        (out/'shared_color_limits.json').write_text(json.dumps(limits,indent=2),encoding='utf8')
    print('[DONE] output folder:',str(out.resolve()),flush=True)


if __name__=='__main__':main()
