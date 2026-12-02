"""Full 2D diffusive Oldroyd-B PINN for transient plane Couette flow.
No dimension reduction or interior exact-field supervision.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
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
    hidden: int = 128
    nx: int = 8
    ny: int = 8
    nt: int = 16
    chunk: int = 64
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
    cholesky_epsilon: float = 1e-5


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
        # Same near-identity initialization as MMS (not exact-field initialization).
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

def exact_fields(X: Tensor, c: Config) -> Dict[str, Tensor]:
    """X = (t,x,y). Fixed lambda=1, gamma0=1, delta_gamma=1, ramp a=1.
    Keep zero-valued graph connections for the independent AD residual test.
    """
    t, x, y = X[:,0:1], X[:,1:2], X[:,2:3]
    z = 0.0*(t.square()+x.square()+y.square())
    e = torch.exp(-t)
    gamma = 2.0-e
    b11 = 9.0-(2.0+8.0*t+2.0*t.square())*e-2.0*(t+2.0)*e.square()+z
    b12 = 2.0-(1.0+t)*e+z
    b22 = 1.0+z
    return {"vel":torch.cat((gamma*y,z),dim=1),"p":z,
            "B":torch.cat((b11,b12,b22),dim=1),"gamma":gamma}


def sources(X: Tensor, c: Config) -> tuple[Tensor, Tensor]:
    # Only a momentum source; no conformation forcing.
    fx = c.rho*X[:,2:3]*torch.exp(-X[:,0:1])
    return torch.cat((fx,torch.zeros_like(fx)),dim=1), X.new_zeros((len(X),3))


def exact_traction(X: Tensor, c: Config) -> Tensor:
    e=exact_fields(X,c)
    return torch.cat(((c.eta_p/c.lam)*(e['B'][:,0:1]-1.0),
                      c.eta_s*e['gamma']+(c.eta_p/c.lam)*e['B'][:,1:2]),dim=1)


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
        datasets["interior"]["force"],datasets["interior"]["GB"] = sources(datasets["interior"]["X"],c)
        for name in ("inlet","bottom","top","initial"):
            e=exact_fields(datasets[name]["X"],c)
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

def verify_exact_solution(c:Config) -> dict:
    dev=torch.device("cpu")
    dtype=torch.float64
    torch.manual_seed(c.seed)
    X=torch.rand(45,3,device=dev,dtype=dtype)
    X[:,0]*=c.T;X[:,1]*=c.length;X[:,2]*=c.height
    X.requires_grad_(True)
    exact=exact_fields(X,c)
    force,GB=sources(X,c)
    m,b,div=strong_residuals(exact["vel"],exact["p"],exact["B"],X,c,force,GB)
    # Compare exact boundary values with prescribed exact traction and B-Neumann.
    outlet_X=torch.cat((X[:,0:1].detach(),
                        torch.full_like(X[:,1:2],c.length),
                        X[:,2:3].detach()),dim=1).requires_grad_(True)
    eo=exact_fields(outlet_X,c)
    rt,rb=outlet_residuals(eo["vel"],eo["p"],eo["B"],outlet_X,c,
                          exact_traction(outlet_X,c))
    wall_y0=torch.cat((X[:,0:2].detach(),torch.zeros_like(X[:,2:3])),dim=1)
    wall_yH=torch.cat((X[:,0:2].detach(),torch.full_like(X[:,2:3],c.height)),dim=1)
    lo=exact_fields(wall_y0,c)['vel']
    hi=exact_fields(wall_yH,c)['vel']
    target_top=torch.cat((2.0-torch.exp(-wall_yH[:,0:1]),torch.zeros_like(wall_yH[:,0:1])),dim=1)
    wall_err=max(float(lo.abs().max()),float((hi-target_top).abs().max()))
    x0=X.detach().clone(); x0[:,0]=0
    ini=exact_fields(x0,c)
    init_err=max(float((ini['vel']-torch.cat((x0[:,2:3],torch.zeros_like(x0[:,2:3])),1)).abs().max()),
                 float((ini['B']-X.new_tensor([3.,1.,1.])).abs().max()))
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
        "initial_max_abs":init_err,
        "exact_B_min_eigenvalue_samples":float(min_eig),
    }
    print("[Couette exact-solution consistency check / float64]")
    for k,v in errors.items():print(f"  {k}: {v:.5e}")
    assert max(errors[k] for k in errors if k.endswith("max_abs"))<2e-9, errors
    assert min_eig>0.0
    return errors

