#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diffusive Oldroyd--B manufactured-solution PINN, Space-time domain x,y in [0,1], t in [0,2].

Implements:
  * Three independent two-hidden-layer tanh sub-networks (u,v), p and Cholesky latents.
  * B = L L^T with Softplus-positive diagonal, analytically SPD.
  * Analytically divergence-free, time-dependent (x,y,t) manufactured reference.
  * Analytic manufactured body force f_M and conformation forcing G_B.
  * Full 2 eta_s div D(u_theta) momentum operator (NOT eta_s Laplacian).
  * Inflow and wall Dirichlet residuals; outflow full traction and B-Neumann residuals.
  * Fixed tensor-product midpoint nodes and ACTUAL cell-volume/area weights.
  * Exact full-grid discrete objective gradient using chunked gradient accumulation.
  * Independent residual self-check against automatic differentiation (float64).
  * Validation at t = 0.5, 1, T with relative L2/RMSE, CSV, plots and checkpoint.

Usage:
  python mms_core.py --check-only
  python mms_core.py
  python mms_core.py --epochs 10
  python mms_core.py --preset paper

CONFIG-FIRST: Edit the Config dataclass once. Running without flags uses those
values unchanged. Only explicit --preset or --setting flags can override Config.
NOTE: default/paper grids are resource-intensive. Use --preset quick for a small test.
For the 75-record experiment use train_scatter_mms.py, not this standalone entry.
Dependencies: torch, numpy, matplotlib; no third-party PINN library required.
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
from typing import Dict

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as torch_F


@dataclass
class Config:
    # === Single source of truth for ordinary PyCharm/IDE runs ===
    # Midpoint sampling automatically adapts across all domains:
    # interior = nx*ny*nt; inlet/outlet = ny*nt each;
    # top/bottom = nx*nt each; initial = nx*ny.
    # 'chunk' controls memory, NOT the mathematical sampling set.
    rho: float = 1.0
    eta_s: float = 0.1
    eta_p: float = 0.9
    lam: float = 1.0
    alpha: float = 0.001
    length: float = 1.0
    height: float = 1.0
    T: float = 2.0
    U0: float = 0.4
    amp_u: float = 0.25
    amp_B: float = 0.05
    amp_p: float = 0.02
    hidden: int = 128
    nx: int = 30
    ny: int = 30
    nt: int = 60
    epochs: int = 50000
    chunk: int = 128
    lr: float = 1e-3
    w_mom: float = 1.0
    w_const: float = 1.0
    w_div: float = 1.0
    w_u_D: float = 10.0
    w_B_D: float = 10.0
    w_B_N: float = 10.0
    w_traction: float = 10.0
    w_init_u: float = 10.0
    w_init_B: float = 10.0
    seed: int = 100
    log_every: int = 500
    save_every: int = 2000
    eval_nx: int = 151
    eval_ny: int = 151
    outdir: str = "mms_midpoint_results"
    device: str = "auto"
    dtype: str = "float32"
    cholesky_epsilon: float = 1e-5
    resume: str = ""


def configure_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def get_dtype(name: str) -> torch.dtype:
    return torch.float64 if name == "float64" else torch.float32


class SubNet(nn.Module):
    def __init__(self, out_dim: int, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, out_dim),
        )
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)


class OldroydB_PINN(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.net_u = SubNet(2, c.hidden)
        self.net_p = SubNet(1, c.hidden)
        self.net_B = SubNet(3, c.hidden)
        self.Lx, self.H, self.T = c.length, c.height, c.T
        self.chol_eps = c.cholesky_epsilon
        # Start close to B=I, instead of B~0.48*I as in the original script.
        diag_latent = math.log(math.expm1(1.0 - self.chol_eps))
        with torch.no_grad():
            self.net_B.net[-1].bias.copy_(torch.tensor(
                [diag_latent, 0.0, diag_latent], dtype=self.net_B.net[-1].bias.dtype
            ))

    def forward(self, X: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # X columns = (t,x,y); normalize all 3 physical inputs to [-1,1].
        z = torch.cat((
            2.0 * X[:, 0:1] / self.T - 1.0,
            2.0 * X[:, 1:2] / self.Lx - 1.0,
            2.0 * X[:, 2:3] / self.H - 1.0,
        ), dim=1)
        vel = self.net_u(z)
        p = self.net_p(z)
        raw = self.net_B(z)
        l11 = torch_F.softplus(raw[:, 0:1]) + self.chol_eps
        l21 = raw[:, 1:2]
        l22 = torch_F.softplus(raw[:, 2:3]) + self.chol_eps
        # Three INDEPENDENT symmetric entries: [Bxx, Bxy, Byy].
        B = torch.cat((l11.square(), l11 * l21, l21.square() + l22.square()), dim=1)
        return vel, p, B


# ---------- Analytic manufactured fields and all necessary derivatives ----------

def mms_analytic(X: Tensor, c: Config) -> Dict[str, Tensor]:
    """Analytic reference fields and derivatives, no autograd needed here.

    Streamfunction psi = U0*(y^2/(2H)-y^3/(3H^2)) + a(t)*F(x)*G(y),
    F=sin(pi*x/L)^2, G=(y/H)^2*(1-y/H)^2, a(t)=amp_u*exp(-t).

    B = I + d(t)*S(x,y)*C, S=cos(2pi*x/L)*cos(2pi*y/H),
    C=[[1,1/2],[1/2,2]], d=amp_B*exp(-(1/lam+alpha*k2)*t).
    """
    t, x, y = X[:, 0:1], X[:, 1:2], X[:, 2:3]
    k = math.pi / c.length
    ks = 2.0 * math.pi / c.length
    ky = 2.0 * math.pi / c.height
    z = y / c.height
    expt = torch.exp(-t)
    a = c.amp_u * expt

    F = torch.sin(k * x).square()
    Fx = k * torch.sin(2.0 * k * x)
    Fxx = 2.0 * k * k * torch.cos(2.0 * k * x)
    Fxxx = -4.0 * k**3 * torch.sin(2.0 * k * x)

    G = z.square() * (1.0 - z).square()
    Gy = (2.0 * z * (1.0 - z) * (1.0 - 2.0*z)) / c.height
    Gyy = (2.0 - 12.0*z + 12.0*z.square()) / c.height**2
    Gyyy = (-12.0 + 24.0*z) / c.height**3

    u = c.U0 * z * (1.0 - z) + a * F * Gy
    v = -a * Fx * G
    ut = -a * F * Gy
    vt = a * Fx * G
    ux = a * Fx * Gy
    uy = (c.U0/c.height) * (1.0 - 2.0*z) + a*F*Gyy
    vx = -a * Fxx * G
    vy = -a * Fx * Gy
    lapu = -2.0*c.U0/c.height**2 + a*(Fxx*Gy + F*Gyyy)
    lapv = -a*(Fxxx*G + Fx*Gyy)

    S = torch.cos(ks * x)*torch.cos(ky * y)
    Sx = -ks*torch.sin(ks*x)*torch.cos(ky*y)
    Sy = -ky*torch.cos(ks*x)*torch.sin(ky*y)
    decay_B = 1.0/c.lam + c.alpha*(ks*ks+ky*ky)
    d = c.amp_B * torch.exp(-decay_B*t)

    B11 = 1.0 + d*S
    B12 = 0.5*d*S
    B22 = 1.0 + 2.0*d*S

    p = c.amp_p*expt*(1.0-x/c.length)*torch.cos(math.pi*z)
    px = -(c.amp_p/c.length)*expt*torch.cos(math.pi*z)
    py = -(c.amp_p*math.pi/c.height)*expt*(1.0-x/c.length)*torch.sin(math.pi*z)

    fields = {
        "vel": torch.cat((u,v), dim=1),
        "p": p,
        "B": torch.cat((B11,B12,B22), dim=1),
        "u":u,"v":v,"ut":ut,"vt":vt,
        "ux":ux,"uy":uy,"vx":vx,"vy":vy,
        "lapu":lapu,"lapv":lapv,"px":px,"py":py,
        "d":d,"S":S,"Sx":Sx,"Sy":Sy,
        "B11":B11,"B12":B12,"B22":B22,
    }
    return fields


def mms_sources(X: Tensor, c: Config) -> tuple[Tensor,Tensor]:
    """Analytically calculated body force and CONFORMATION forcing.

    No AD is used in source generation, allowing an independent AD self-test.
    PDE: rho(ut+u.grad u)+grad p-2*eta_s*div D(u)-(eta_p/lam)div B=f_M
    B_t +u.grad B -grad u*B-B*(grad u)^T+(B-I)/lam-alpha*Delta B=G_B
    """
    r = mms_analytic(X,c)
    u,v,ut,vt = r["u"],r["v"],r["ut"],r["vt"]
    ux,uy,vx,vy = r["ux"],r["uy"],r["vx"],r["vy"]
    d,Sx,Sy = r["d"],r["Sx"],r["Sy"]
    B11,B12,B22 = r["B11"],r["B12"],r["B22"]
    f1 = (c.rho*(ut+u*ux+v*uy)+r["px"]-c.eta_s*r["lapu"]
          -(c.eta_p/c.lam)*d*(Sx+0.5*Sy))
    f2 = (c.rho*(vt+u*vx+v*vy)+r["py"]-c.eta_s*r["lapv"]
          -(c.eta_p/c.lam)*d*(0.5*Sx+2.0*Sy))
    # B_t +(B-I)/lam-alpha*Lap(B) cancels by the exponential choice.
    advS = u*Sx+v*Sy
    GB11 = d*advS - 2.0*(ux*B11+uy*B12)
    GB12 = 0.5*d*advS - (ux*B12+uy*B22+vx*B11+vy*B12)
    GB22 = 2.0*d*advS - 2.0*(vx*B12+vy*B22)
    return torch.cat((f1,f2),dim=1), torch.cat((GB11,GB12,GB22),dim=1)


def exact_traction(X: Tensor, c: Config) -> Tensor:
    """Outlet n=(1,0), g_N=sigma^* n, including solvent and polymer parts."""
    r=mms_analytic(X,c)
    g1 = -r["p"] + 2.0*c.eta_s*r["ux"] + (c.eta_p/c.lam)*(r["B11"]-1.0)
    g2 = c.eta_s*(r["uy"]+r["vx"]) + (c.eta_p/c.lam)*r["B12"]
    return torch.cat((g1,g2),dim=1)


# ---------- Spatial-temporal tensor product midpoint grids ----------

def midpoints(n: int, scale: float, dev: torch.device, dtype: torch.dtype) -> Tensor:
    return (torch.arange(n,device=dev,dtype=dtype)+0.5)*(scale/n)


def mesh_txy(t: Tensor, x: Tensor, y: Tensor) -> Tensor:
    tt,xx,yy = torch.meshgrid(t,x,y,indexing="ij")
    return torch.stack((tt.reshape(-1),xx.reshape(-1),yy.reshape(-1)),dim=1)


def build_grids(c: Config, dev: torch.device, dtype: torch.dtype) -> Dict[str, dict]:
    ti=midpoints(c.nt,c.T,dev,dtype)
    xi=midpoints(c.nx,c.length,dev,dtype)
    yi=midpoints(c.ny,c.height,dev,dtype)
    dx,dy,dt=c.length/c.nx,c.height/c.ny,c.T/c.nt
    z=torch.zeros(1,device=dev,dtype=dtype)
    xL=torch.full((1,),c.length,device=dev,dtype=dtype)
    yH=torch.full((1,),c.height,device=dev,dtype=dtype)
    datasets={
        "interior":{"X":mesh_txy(ti,xi,yi), "measure":dx*dy*dt},
        "inlet":{"X":mesh_txy(ti,z,yi), "measure":dy*dt},
        "bottom":{"X":mesh_txy(ti,xi,z), "measure":dx*dt},
        "top":{"X":mesh_txy(ti,xi,yH), "measure":dx*dt},
        "outlet":{"X":mesh_txy(ti,xL,yi), "measure":dy*dt},
        "initial":{"X":mesh_txy(z,xi,yi), "measure":dx*dy},
    }
    with torch.no_grad():
        datasets["interior"]["force"],datasets["interior"]["GB"] = mms_sources(datasets["interior"]["X"],c)
        for name in ("inlet","bottom","top","initial"):
            e=mms_analytic(datasets[name]["X"],c)
            datasets[name]["u_exact"]=e["vel"]
            datasets[name]["B_exact"]=e["B"]
        datasets["outlet"]["traction_exact"]=exact_traction(datasets["outlet"]["X"],c)
    return datasets


def dd(s: Tensor, X: Tensor) -> Tensor:
    return torch.autograd.grad(s, X, grad_outputs=torch.ones_like(s),
                               create_graph=True, retain_graph=True)[0]


def strong_residuals(uvec: Tensor,p: Tensor,B: Tensor,X: Tensor,c: Config,
                     force: Tensor,GB: Tensor) -> tuple[Tensor,Tensor,Tensor]:
    """Correct strong residuals, including the full 2*eta_s*div(D) operator."""
    u,v=uvec[:,0:1],uvec[:,1:2]
    b11,b12,b22=B[:,0:1],B[:,1:2],B[:,2:3]
    gu,gv,gp=dd(u,X),dd(v,X),dd(p,X)
    gb11,gb12,gb22=dd(b11,X),dd(b12,X),dd(b22,X)
    ut,ux,uy=gu[:,0:1],gu[:,1:2],gu[:,2:3]
    vt,vx,vy=gv[:,0:1],gv[:,1:2],gv[:,2:3]
    ux_all,uy_all=dd(ux,X),dd(uy,X)
    vx_all,vy_all=dd(vx,X),dd(vy,X)
    uxx,uyy,uyx=ux_all[:,1:2],uy_all[:,2:3],uy_all[:,1:2]
    vxx,vyy,vxy=vx_all[:,1:2],vy_all[:,2:3],vx_all[:,2:3]
    lapb11=dd(gb11[:,1:2],X)[:,1:2]+dd(gb11[:,2:3],X)[:,2:3]
    lapb12=dd(gb12[:,1:2],X)[:,1:2]+dd(gb12[:,2:3],X)[:,2:3]
    lapb22=dd(gb22[:,1:2],X)[:,1:2]+dd(gb22[:,2:3],X)[:,2:3]
    # 2 div D(u) = [2uxx+uyy+vxy, vxx+2vyy+uyx].
    m1=(c.rho*(ut+u*ux+v*uy)+gp[:,1:2]
        -c.eta_s*(2.0*uxx+uyy+vxy)
        -(c.eta_p/c.lam)*(gb11[:,1:2]+gb12[:,2:3])-force[:,0:1])
    m2=(c.rho*(vt+u*vx+v*vy)+gp[:,2:3]
        -c.eta_s*(vxx+2.0*vyy+uyx)
        -(c.eta_p/c.lam)*(gb12[:,1:2]+gb22[:,2:3])-force[:,1:2])
    div=ux+vy
    B11=(gb11[:,0:1]+u*gb11[:,1:2]+v*gb11[:,2:3]
         -2.0*(ux*b11+uy*b12)+(b11-1.0)/c.lam-c.alpha*lapb11-GB[:,0:1])
    B12=(gb12[:,0:1]+u*gb12[:,1:2]+v*gb12[:,2:3]
         -(ux*b12+uy*b22+vx*b11+vy*b12)+b12/c.lam-c.alpha*lapb12-GB[:,1:2])
    B22=(gb22[:,0:1]+u*gb22[:,1:2]+v*gb22[:,2:3]
         -2.0*(vx*b12+vy*b22)+(b22-1.0)/c.lam-c.alpha*lapb22-GB[:,2:3])
    return torch.cat((m1,m2),dim=1),torch.cat((B11,B12,B22),dim=1),div


def outlet_residuals(uvec:Tensor,p:Tensor,B:Tensor,X:Tensor,c:Config,
                     traction_exact:Tensor) -> tuple[Tensor,Tensor]:
    u,v=uvec[:,0:1],uvec[:,1:2]
    ux=dd(u,X)[:,1:2]
    uy=dd(u,X)[:,2:3]
    vx=dd(v,X)[:,1:2]
    b11,b12=B[:,0:1],B[:,1:2]
    g1=-p+2*c.eta_s*ux+(c.eta_p/c.lam)*(b11-1.0)
    g2=c.eta_s*(uy+vx)+(c.eta_p/c.lam)*b12
    traction=torch.cat((g1,g2),dim=1)-traction_exact
    bn=c.alpha*torch.cat([dd(B[:,i:i+1],X)[:,1:2] for i in range(3)],dim=1)
    return traction,bn


def sq_vec(r: Tensor) -> Tensor:
    return torch.sum(r.square(),dim=1).sum()


def sq_sym(r: Tensor) -> Tensor:
    """Frobenius squared: B11^2 + 2*B12^2 + B22^2, NOT mean of 3 entries."""
    return (r[:,0].square()+2.0*r[:,1].square()+r[:,2].square()).sum()


LOSS_NAMES=("mom","constitutive","div","u_D","B_D","traction","B_N","u_init","B_init")


def loss_components(name:str,X:Tensor,ds:dict,st:int,ed:int,model:OldroydB_PINN,c:Config)->dict:
    vel,p,B=model(X)
    mul=ds["measure"]
    if name=="interior":
        mom,con,div=strong_residuals(vel,p,B,X,c,ds["force"][st:ed],ds["GB"][st:ed])
        return {"mom":c.w_mom*mul*sq_vec(mom),
                "constitutive":c.w_const*mul*sq_sym(con),
                "div":c.w_div*mul*sq_vec(div)}
    if name in ("inlet","bottom","top"):
        return {"u_D":c.w_u_D*mul*sq_vec(vel-ds["u_exact"][st:ed]),
                "B_D":c.w_B_D*mul*sq_sym(B-ds["B_exact"][st:ed])}
    if name=="outlet":
        rT,rN=outlet_residuals(vel,p,B,X,c,ds["traction_exact"][st:ed])
        return {"traction":c.w_traction*mul*sq_vec(rT),
                "B_N":c.w_B_N*mul*sq_sym(rN)}
    if name=="initial":
        return {"u_init":c.w_init_u*mul*sq_vec(vel-ds["u_exact"][st:ed]),
                "B_init":c.w_init_B*mul*sq_sym(B-ds["B_exact"][st:ed])}
    raise ValueError(name)


def compute_full_loss(model:OldroydB_PINN, data:dict,c:Config,
                      backward:bool) -> tuple[float,dict]:
    """Computes exactly the same FULL midpoint objective, chunked for low memory.

    With backward=True: backward each additive chunk BEFORE optimizer.step;
    the accumulated gradient equals the gradient of the complete discrete loss.
    """
    total_metric=torch.zeros(len(LOSS_NAMES),device=next(model.parameters()).device,
                             dtype=next(model.parameters()).dtype)
    for name,ds in data.items():
        Xall=ds["X"]
        for st in range(0,len(Xall),c.chunk):
            ed=min(st+c.chunk,len(Xall))
            X=Xall[st:ed].detach().clone().requires_grad_(name in ("interior","outlet"))
            pieces=loss_components(name,X,ds,st,ed,model,c)
            L=sum(pieces.values())
            if backward:
                L.backward()
            with torch.no_grad():
                for key,val in pieces.items():
                    total_metric[LOSS_NAMES.index(key)] += val.detach()
    values=total_metric.detach().cpu().tolist()
    return sum(values),dict(zip(LOSS_NAMES,values))


# ---------- Independent analytical-manufactured-residual test ----------

def verify_manufactured_solution(c:Config) -> dict:
    dev=torch.device("cpu")
    dtype=torch.float64
    torch.manual_seed(c.seed)
    X=torch.rand(45,3,device=dev,dtype=dtype)
    X[:,0]*=c.T;X[:,1]*=c.length;X[:,2]*=c.height
    X.requires_grad_(True)
    exact=mms_analytic(X,c)
    force,GB=mms_sources(X,c)
    m,b,div=strong_residuals(exact["vel"],exact["p"],exact["B"],X,c,force,GB)
    # Compare exact boundary values with prescribed exact traction and B-Neumann.
    outlet_X=torch.cat((X[:,0:1].detach(),
                        torch.full_like(X[:,1:2],c.length),
                        X[:,2:3].detach()),dim=1).requires_grad_(True)
    eo=mms_analytic(outlet_X,c)
    rt,rb=outlet_residuals(eo["vel"],eo["p"],eo["B"],outlet_X,c,
                          exact_traction(outlet_X,c))
    wall_y0=torch.cat((X[:,0:2].detach(),torch.zeros_like(X[:,2:3])),dim=1)
    wall_yH=torch.cat((X[:,0:2].detach(),torch.full_like(X[:,2:3],c.height)),dim=1)
    wall_err=max(float(mms_analytic(wall_y0,c)["vel"].abs().max()),
                 float(mms_analytic(wall_yH,c)["vel"].abs().max()))
    exB=exact["B"]
    min_eig=torch.linalg.eigvalsh(torch.stack((
        torch.stack((exB[:,0],exB[:,1]),dim=-1),
        torch.stack((exB[:,1],exB[:,2]),dim=-1)
    ),dim=-2)).min().item()
    errors={
        "momentum_max_abs":float(m.detach().abs().max().item()),
        "conformation_max_abs":float(b.detach().abs().max().item()),
        "divergence_max_abs":float(div.detach().abs().max().item()),
        "traction_max_abs":float(rt.detach().abs().max().item()),
        "B_neumann_max_abs":float(rb.detach().abs().max().item()),
        "wall_velocity_max_abs":wall_err,
        "exact_B_min_eigenvalue_samples":float(min_eig),
    }
    print("[Manufactured-solution consistency check / float64]")
    for k,v in errors.items():print(f"  {k}: {v:.5e}")
    assert max(errors[k] for k in errors if k.endswith("max_abs"))<2e-9, errors
    assert min_eig>0.0
    return errors


def save_checkpoint(model:OldroydB_PINN,optimizer:torch.optim.Optimizer,
                    c:Config,ep:int,path:Path,best_loss:float) -> None:
    torch.save({"model_state":model.state_dict(),"optimizer_state":optimizer.state_dict(),
                "config":asdict(c),"epoch":ep,"best_loss":best_loss},path)


def train(c:Config,device:torch.device,dtype:torch.dtype) -> tuple[OldroydB_PINN,list]:
    data=build_grids(c,device,dtype)
    print("[Fixed midpoint grids]")
    for key,ds in data.items():
        print(f"  {key:8s}: {len(ds['X']):6d} nodes; per-node quadrature measure={ds['measure']:.7g}")
    model=OldroydB_PINN(c).to(device=device,dtype=dtype)
    optim=torch.optim.Adam(model.parameters(),lr=c.lr)
    path=Path(c.outdir);path.mkdir(parents=True,exist_ok=True)
    history=[]
    best=float("inf")
    start_epoch=1
    if c.resume:
        pack=torch.load(c.resume,map_location=device,weights_only=False)
        previous=pack.get("config",{})
        # Resume means the SAME quadrature objective: don't silently change nodes/weights.
        fixed_keys=("nx","ny","nt","length","height","T","rho","eta_s","eta_p",
                    "lam","alpha","U0","amp_u","amp_B","amp_p","hidden")
        mismatched=[k for k in fixed_keys if k in previous and previous[k]!=getattr(c,k)]
        if mismatched:
            raise ValueError(f"Resume configuration mismatch for: {mismatched}. "
                             "Pass the same --preset and physical/grid parameters.")
        model.load_state_dict(pack["model_state"])
        if "optimizer_state" in pack:
            optim.load_state_dict(pack["optimizer_state"])
        start_epoch=pack["epoch"]+1
        best=pack.get("best_loss",float("inf"))
        old_csv=path/"loss_history.csv"
        if old_csv.exists():
            with old_csv.open(newline="",encoding="utf8") as fp:
                history=list(csv.DictReader(fp))
        print(f"[Resume] From epoch {pack['epoch']}, next epoch {start_epoch}.")
    for ep in range(start_epoch,c.epochs+1):
        model.train()
        optim.zero_grad(set_to_none=True)
        value,parts=compute_full_loss(model,data,c,backward=True)
        optim.step() # ONE update, after gradients of EVERY fixed midpoint cell.
        if ep==1 or ep%c.log_every==0 or ep==c.epochs:
            print(f"epoch={ep:6d}, full weighted midpoint loss={value:.8e} "
                  f"(mom={parts['mom']:.2e}, B={parts['constitutive']:.2e}, "
                  f"div={parts['div']:.2e}, traction={parts['traction']:.2e})")
            row={"epoch":ep,"loss":value,**parts}
            history.append(row)
            with (path/"loss_history.csv").open("w",newline="",encoding="utf8") as fp:
                writer=csv.DictWriter(fp,fieldnames=list(row))
                writer.writeheader();writer.writerows(history)
        if value<best:
            best=value
            if ep%c.save_every==0 or ep==c.epochs:
                save_checkpoint(model,optim,c,ep,path/"checkpoint_best.pth",best)
        if ep%c.save_every==0 or ep==c.epochs:
            save_checkpoint(model,optim,c,ep,path/"checkpoint_last.pth",best)
    # Final full-quadrature objective is evaluated with final trained parameters.
    model.eval()
    val,parts=compute_full_loss(model,data,c,backward=False)
    print(f"[Final full-grid quadrature loss] {val:.8e}")
    (path/"final_loss.json").write_text(json.dumps({"loss":val,"parts":parts},indent=2),encoding="utf8")
    return model,history


@torch.no_grad()
def evaluate(model:OldroydB_PINN,c:Config,dev:torch.device,dtype:torch.dtype)->list:
    from matplotlib import pyplot as plt
    path=Path(c.outdir);path.mkdir(parents=True,exist_ok=True)
    xx=np.linspace(0.0,c.length,c.eval_nx)
    yy=np.linspace(0.0,c.height,c.eval_ny)
    Xgrid,Ygrid=np.meshgrid(xx,yy,indexing="xy")
    rows=[]
    for tt in sorted(set((min(0.5,c.T),min(1.0,c.T),c.T))):
        Xnp=np.stack((np.full(Xgrid.size,tt),Xgrid.ravel(),Ygrid.ravel()),axis=1)
        Xin=torch.tensor(Xnp,device=dev,dtype=dtype)
        outputs=[]
        for part in Xin.split(2048):
            vv,pp,bb=model(part)
            outputs.append(torch.cat((vv,pp,bb),dim=1).cpu())
        pred=torch.cat(outputs).numpy()
        ex=mms_analytic(Xin,c)
        truth=torch.cat((ex["vel"],ex["p"],ex["B"]),dim=1).cpu().numpy()
        names=("u","v","p","Bxx","Bxy","Byy")
        # Extra physics fields: tau = (eta_p/lam)*(B-I), matching the original code.
        stress_pred=(c.eta_p/c.lam)*np.stack((pred[:,3]-1.0,pred[:,4],pred[:,5]-1.0),axis=1)
        stress_exact=(c.eta_p/c.lam)*np.stack((truth[:,3]-1.0,truth[:,4],truth[:,5]-1.0),axis=1)
        pred=np.concatenate((pred,stress_pred),axis=1)
        truth=np.concatenate((truth,stress_exact),axis=1)
        names=("u","v","p","Bxx","Bxy","Byy","tau_xx","tau_xy","tau_yy")
        # Use independent dense validation grid, not training midpoint cells.
        for j,key in enumerate(names):
            err=pred[:,j]-truth[:,j]
            rmse=float(np.sqrt(np.mean(err**2)))
            rel=float(np.sqrt(np.sum(err**2)/(np.sum(truth[:,j]**2)+1e-30)))
            rows.append({"t":tt,"field":key,"rmse":rmse,"relative_L2":rel,
                         "max_abs_error":float(np.max(np.abs(err)))})
        for key,j in (("u",0),("v",1),("p",2),("Bxx",3),("Bxy",4),("Byy",5),
                      ("tau_xx",6),("tau_xy",7),("tau_yy",8)):
            p=pred[:,j].reshape(Ygrid.shape);e=truth[:,j].reshape(Ygrid.shape)
            lo,hi=min(p.min(),e.min()),max(p.max(),e.max())
            fig,ax=plt.subplots(3,1,figsize=(9,7),constrained_layout=True,sharex=True,sharey=True)
            cp=ax[0].contourf(Xgrid,Ygrid,p,levels=np.linspace(lo,hi,36),cmap="viridis")
            ax[0].set_title(f"{key} prediction, t={tt:g}")
            ax[1].contourf(Xgrid,Ygrid,e,levels=np.linspace(lo,hi,36),cmap="viridis")
            ax[1].set_title(f"{key} exact (same colour range)")
            fig.colorbar(cp,ax=ax[:2].tolist(),fraction=0.03,pad=0.02)
            ce=ax[2].contourf(Xgrid,Ygrid,np.abs(p-e),levels=35,cmap="magma")
            ax[2].set_title(f"{key} absolute error")
            fig.colorbar(ce,ax=ax[2],fraction=0.03,pad=0.02)
            for a in ax: a.set_ylabel("y")
            ax[-1].set_xlabel("x")
            fig.savefig(path/f"{key}_t{tt:g}.png",dpi=180)
            plt.close(fig)
        # Save independent-grid data for paper plots, including exact/pred velocity, p and B.
        np.savez_compressed(path/f"fields_t{tt:g}.npz",X=Xgrid,Y=Ygrid,pred=pred.reshape(*Ygrid.shape,len(names)),
                            exact=truth.reshape(*Ygrid.shape,len(names)),fields=np.asarray(names))
    with (path/"validation_errors.csv").open("w",newline="",encoding="utf8") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print("[Validation errors on an INDEPENDENT grid]")
    for row in rows:
        if row["t"]==c.T:
            print(f"  t={c.T:g} {row['field']:4s}: relL2={row['relative_L2']:.4e}, "
                  f"RMSE={row['rmse']:.4e}")
    return rows


def get_args()->argparse.Namespace:
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--preset",choices=("config","quick","paper"),default="config",
                    help="config=use only Config; quick/paper=explicit template overrides")
    ap.add_argument("--check-only",action="store_true",help="Verify manufactured forcing and BCs; exit.")
    ap.add_argument("--epochs",type=int,default=None)
    ap.add_argument("--nx",type=int,default=None)
    ap.add_argument("--ny",type=int,default=None)
    ap.add_argument("--nt",type=int,default=None)
    ap.add_argument("--hidden",type=int,default=None)
    ap.add_argument("--chunk",type=int,default=None)
    ap.add_argument("--lr",type=float,default=None)
    ap.add_argument("--amp-u",type=float,default=None)
    ap.add_argument("--amp-B",type=float,default=None)
    ap.add_argument("--amp-p",type=float,default=None)
    ap.add_argument("--alpha",type=float,default=None)
    ap.add_argument("--lam",type=float,default=None)
    ap.add_argument("--eta-s",type=float,default=None)
    ap.add_argument("--eta-p",type=float,default=None)
    ap.add_argument("--rho",type=float,default=None)
    ap.add_argument("--resume",default=None,help="Resume model AND Adam state from checkpoint_last.pth")
    ap.add_argument("--outdir",default=None)
    ap.add_argument("--device",default=None)
    ap.add_argument("--dtype",choices=("float32","float64"),default=None)
    ap.add_argument("--log-every",type=int,default=None)
    ap.add_argument("--save-every",type=int,default=None)
    return ap.parse_args()


def main()->None:
    a=get_args()
    c=Config()
    # No implicit changes for the default 'config' preset.
    if a.preset=="quick":
        c.hidden=96;c.nx=16;c.ny=8;c.nt=8;c.epochs=1000;c.chunk=192
    elif a.preset=="paper":
        c.hidden=128;c.nx=30;c.ny=30;c.nt=60;c.epochs=50000;c.chunk=128
    for attr,opt in (("epochs",a.epochs),("nx",a.nx),("ny",a.ny),("nt",a.nt),
                     ("hidden",a.hidden),("chunk",a.chunk),("lr",a.lr),
                     ("amp_u",a.amp_u),("amp_B",a.amp_B),("amp_p",a.amp_p),
                     ("alpha",a.alpha),("lam",a.lam),("eta_s",a.eta_s),
                     ("eta_p",a.eta_p),("rho",a.rho)):
        if opt is not None:setattr(c,attr,opt)
    # Command-line options override ONLY when explicitly supplied.
    for attr,value in (("outdir",a.outdir),("device",a.device),("dtype",a.dtype),
                       ("resume",a.resume),("log_every",a.log_every),
                       ("save_every",a.save_every)):
        if value is not None:
            setattr(c,attr,value)
    assert min(c.nx,c.ny,c.nt,c.chunk,c.epochs)>0
    assert c.alpha>0 and c.eta_s>0 and c.lam>0
    # C has eigenvalues (3+-sqrt(2))/2, positive SPD condition:
    assert c.amp_B*(3+math.sqrt(2))/2<1, "B_exact would not be uniformly SPD."
    configure_seed(c.seed)
    # Self-test is done in 64-bit on CPU, independently of chosen training precision.
    verify_manufactured_solution(c)
    if a.check_only:
        print("Self-check passed; --check-only requested. No training.")
        return
    dev=get_device(c.device);dtype=get_dtype(c.dtype)
    print(f"Training on {dev} / {dtype}; model parameters use three tanh subnetworks")
    p=Path(c.outdir);p.mkdir(parents=True,exist_ok=True)
    (p/"config.json").write_text(json.dumps(asdict(c),indent=2),encoding="utf8")
    model,_=train(c,dev,dtype)
    evaluate(model,c,dev,dtype)
    print(f"Complete; outputs under: {p.resolve()}")


if __name__=="__main__":
    main()
