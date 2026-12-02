# -*- coding: utf-8 -*-
"""CPU structural/regression tests. No research-quality model training."""
from __future__ import annotations
from pathlib import Path
import math
import tempfile

import torch
from torch import nn

from startup_full_soft_core import (Config, TwoFieldSoftPINN, build_grids,
                                     loss_terms, objective, pde_parts, train)


def small_cfg(E):
    return Config(E=E,hidden=10,depth=2,ny=5,Tmax=8,
                  time_slices=((0.,0.01,2),(.01,.2,2),(.2,8.,2)),
                  chunk=7,adam_steps=1,lbfgs_steps=2,
                  normal_weight=1.,
                  focus_strength=0,
                  focus_tau=.1,device='cpu',adam_dtype='float64')


class ExactSteady(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor=nn.Parameter(torch.tensor(0.,dtype=torch.float64))

    def forward(self,yt):
        y=yt[:,0:1]
        U=1.5*(1-y*y)+0*self.anchor
        S=-3*y+0*self.anchor
        N=18*y*y+0*self.anchor
        return U,N,S


def verify(E):
    torch.manual_seed(2026)
    cfg=small_cfg(E)
    assert all(getattr(cfg,f"w{i}")==1 for i in range(1,7))
    model=TwoFieldSoftPINN(cfg).double()
    g=build_grids(cfg,torch.device('cpu'),torch.float64)
    # Exactly 2 hidden Tanh layers in each MLP, no accidental depth=3.
    for net in (model.u_net,model.B_net):
        assert len([x for x in net.net if isinstance(x,nn.Tanh)])==2
    # Full transverse interval: both sides represented; center is NOT a grid boundary.
    assert g['pde'][0][:,0].min()<0 and g['pde'][0][:,0].max()>0
    wallY=g['wall'][0][:,0].unique()
    assert torch.allclose(wallY,torch.tensor([-1.,1.],dtype=torch.float64))
    assert set(g)=={'pde','init','wall'}
    for coords,weights in g.values():
        assert abs(float(weights.sum())-1)<1e-12
        assert torch.isfinite(coords).all()
    # SPD of full 2x2 conformation for varied times and signed Y.
    y=torch.linspace(-1,1,19,dtype=torch.float64)
    t=torch.linspace(0,8,19,dtype=torch.float64)
    z=torch.stack((y,t),1)
    with torch.no_grad():
        U,N,S=model(z)
        B=torch.stack((1+E*E*N,E*S,E*S,torch.ones_like(N)),dim=-1).view(-1,2,2)
        smallest=float(torch.linalg.eigvalsh(B)[:,0].min())
        assert smallest>0 and torch.isfinite(B).all()
        assert (N-S*S).min()>0
    # Initial/wall conditions are not encoded as identities.
    with torch.no_grad():
        u0,_,_=model(g['init'][0]);uw,_,_=model(g['wall'][0]);
        assert u0.abs().max()>1e-5 and uw.abs().max()>1e-5
        yp=.4;T=.37
        u_plus,_,_=model(torch.tensor([[yp,T]],dtype=torch.float64))
        u_minus,_,_=model(torch.tensor([[-yp,T]],dtype=torch.float64))
        assert float((u_plus-u_minus).abs())>1e-5
    # Exact fully developed steady U,S,N satisfy ALL three residuals for any E.
    r=pde_parts(ExactSteady(),g['pde'][0],cfg)
    assert max(float(v.abs().max().detach()) for v in r.values())<1e-12
    # Objective's chunk-wise backward equals finite-difference differentiation.
    model.zero_grad(set_to_none=True)
    loss,_=objective(model,g,cfg,backward=True)
    p=next(model.u_net.parameters())
    idx=(0,0)
    analytic=float(p.grad[idx])
    original=float(p.detach()[idx]); eps=1e-5
    with torch.no_grad():p[idx]=original+eps
    plus=float(objective(model,g,cfg)[0])
    with torch.no_grad():p[idx]=original-eps
    minus=float(objective(model,g,cfg)[0])
    with torch.no_grad():p[idx]=original
    numeric=(plus-minus)/(2*eps)
    assert abs(analytic-numeric)<1e-5*max(1,abs(analytic),abs(numeric)),(analytic,numeric)
    print(f'E={E}: passed, min-eigenvalue={smallest:.4e}, loss={float(loss):.5e}, grad diff={abs(analytic-numeric):.3e}')


if __name__=='__main__':
    for E in (1.,10.,100.):verify(E)
    # Resume check: checkpoint format, optimizer state and two-layer architecture.
    with tempfile.TemporaryDirectory() as tmp:
        c=small_cfg(10.)
        c.outdir=tmp
        c.adam_steps=1
        c.lbfgs_steps=2
        train(c)
        c2=small_cfg(10.)
        c2.outdir=tmp
        c2.adam_steps=1
        c2.lbfgs_steps=3
        c2.resume=str(Path(tmp)/'checkpoint_last.pth')
        train(c2)
        print('L-BFGS resume: passed')
    print('All full-domain soft-SPD two-hidden-layer structural tests passed.')
