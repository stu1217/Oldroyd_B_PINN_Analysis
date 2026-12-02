# -*- coding: utf-8 -*-
"""Fully-developed Oldroyd-B start-up Poiseuille benchmark, full channel.

- Full transverse interval Y in [-1, 1] (not half-channel).
- Two hidden tanh layers in both independent MLPs.
- SOFT initial condition B=I, U=0; SOFT no-slip at BOTH walls.
- NO imposed centreline symmetry, parity mask, wall factor or time ramp.
- The triangular-factor / Softplus conformation parameterization enforces SPD.
- Incompressibility is identically satisfied by the fully-developed ansatz
  u=(U(Y,T),0), not learned. No explicit pressure subnetwork needed: G=3.
- Governing E-dependent equations solve standard Oldroyd-B (alpha=0):
      U_T/E = G + beta*U_YY+(1-beta)*S_Y
      S_T = U_Y-S
      N_T = 2 U_Y*S-N
  with S=Bxy/E, N=(Bxx-1)/E^2, Byy=1.

Physical normalization: rho=h=eta0=ubar_infinity=1,
eta_s=beta=1/9, eta_p=1-beta=8/9; E=Wi=lambda, Re=1.
Waters-King analytic series is used for POST-TRAIN evaluation only.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    E: float = 1.0
    Tmax: float = 8.0
    beta: float = 1.0 / 9
    G: float = 3.0
    hidden: int = 128
    depth: int = 2
    ny: int = 40
    time_slices: tuple = field(default_factory=lambda: ((0., 0.5, 24), (0.5, 2., 32), (2., 8., 64)))
    adam_steps: int = 50000
    adam_lr: float = 1e-3
    lbfgs_steps: int = 20000
    lbfgs_lr: float = 0.5
    lbfgs_history: int = 30
    lbfgs_patience: int = 0  # 0: do not early-stop before requested L-BFGS count
    chunk: int = 128
    # Six manuscript loss weights: w1 mass (identically 0), w2 momentum,
    # w3 conformation, w4 initial, w5 Dirichlet walls, w6 Neumann (unused).
    w1: float = 1.0
    w2: float = 1.0
    w3: float = 1.0
    w4: float = 1.0
    w5: float = 1.0
    w6: float = 1.0
    # Inner component coefficient; fixed at 1 in these experiments.
    normal_weight: float = 1.0
    # SPD parameterization bias only; NOT an initial or boundary condition.
    # At raw a=0, the excess N-S^2 starts near softplus(-5) = 0.0067.
    spd_offset: float = -5.0
    focus_strength: float = 0.0
    focus_tau: float = 0.3
    seed: int = 42
    device: str = 'auto'
    adam_dtype: str = 'float32'
    lbfgs_dtype: str = 'float64'
    log_every: int = 200
    save_every: int = 1000
    lbfgs_log_every: int = 5
    lbfgs_save_every: int = 25
    outdir: str = 'startup_soft_result'
    resume: str = ''
    eval_only: bool = False
    reference_modes: int = 384

    @property
    def lam(self):
        return self.E  # rho=h=eta0=ubar_steady=1

    @property
    def Wi(self):
        return self.E


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_of(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    return torch.device(name)


def dtype_of(name):
    return {'float32': torch.float32, 'float64': torch.float64}[name]


class MLP(nn.Module):
    def __init__(self, width, depth, out_dim):
        super().__init__()
        layers = []
        last = 7
        for _ in range(depth):
            linear = nn.Linear(last, width)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.extend((linear, nn.Tanh()))
            last = width
        linear = nn.Linear(last, out_dim)
        nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TwoFieldSoftPINN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.depth != 2:
            raise ValueError('This version requires exactly 2 hidden layers per subnetwork')
        self.E = cfg.E
        self.Tmax = cfg.Tmax
        self.spd_offset = cfg.spd_offset
        self.u_net = MLP(cfg.hidden, cfg.depth, 1)
        self.B_net = MLP(cfg.hidden, cfg.depth, 2)

    def forward(self, yt):
        y, T = yt[:, :1], yt[:, 1:2]
        early = self.E * T
        # IMPORTANT: Y is signed/raw in [-1,1], not Y**2 (no forced parity).
        # Temporal features are NOT zeroing masks of network outputs.
        z = torch.cat((y, T/self.Tmax,
                       torch.exp(-early/0.2), torch.exp(-early),
                       torch.exp(-T/0.2), torch.exp(-T), torch.exp(-T/4)), dim=1)
        U = self.u_net(z)
        a, S = self.B_net(z).split(1, dim=1)
        # Reduced Cholesky-Softplus structure for B_yy=1.
        # B = [[1+E^2*N, E*S], [E*S, 1]],
        # N=S^2+softplus(a+offset) => det(B)=1+E^2*softplus(...)>0.
        # No output is multiplied by Y, T, wall distance or an initial ramp.
        N = S.square() + F.softplus(a + self.spd_offset)
        return U, N, S


def grad(v, x):
    return torch.autograd.grad(v, x, grad_outputs=torch.ones_like(v),
                               create_graph=True, retain_graph=True)[0]


def pde_parts(model, yt, cfg):
    z = yt.detach().requires_grad_(True)
    U, N, S = model(z)
    gU = grad(U, z)
    Uy, UT = gU[:, :1], gU[:, 1:2]
    Uyy = grad(Uy, z)[:, :1]
    gS = grad(S, z)
    Sy, ST = gS[:, :1], gS[:, 1:2]
    NT = grad(N, z)[:, 1:2]
    Rm = UT/cfg.E - cfg.G - cfg.beta*Uyy - (1-cfg.beta)*Sy
    Rxy = ST - Uy + S
    Rxx = NT - 2*Uy*S + N
    return {'mom': cfg.w2*Rm.square(),
            'Bxy': cfg.w3*Rxy.square(),
            'Bxx': cfg.w3*cfg.normal_weight*Rxx.square()}


def build_grids(cfg, dev, dtype):
    if cfg.ny <= 0 or cfg.Tmax <= 0:
        raise ValueError('ny and Tmax must be positive')
    spans = [(float(a), float(b), int(n)) for a,b,n in cfg.time_slices]
    if not spans or abs(spans[0][0]) > 1e-12 or abs(spans[-1][1]-cfg.Tmax) > 1e-10:
        raise ValueError('time_slices must exactly cover [0,Tmax]')
    for j,(a,b,n) in enumerate(spans):
        if not (0 <= a < b <= cfg.Tmax+1e-10) or n <= 0:
            raise ValueError('invalid time slice')
        if j and abs(a-spans[j-1][1]) > 1e-10:
            raise ValueError('time_slices have gaps or overlaps')
    Y = -1.0+2.0*(torch.arange(cfg.ny,device=dev,dtype=dtype)+0.5)/cfg.ny
    times, time_w = [], []
    for a,b,n in spans:
        times.append(a+(torch.arange(n,device=dev,dtype=dtype)+0.5)*(b-a)/n)
        time_w.append(torch.full((n,), (b-a)/n,device=dev,dtype=dtype))
    T = torch.cat(times)
    w = torch.cat(time_w)
    if cfg.focus_strength < 0 or cfg.focus_tau <= 0:
        raise ValueError('focus_strength must be >=0 and focus_tau >0')
    w = w * (1+cfg.focus_strength*torch.exp(-T/cfg.focus_tau))
    w = w/w.sum()  # normalized, may intentionally use early-time weights
    tt, yy = torch.meshgrid(T,Y,indexing='ij')
    pde_xy = torch.stack((yy.reshape(-1),tt.reshape(-1)),dim=1)
    pde_w = (w[:,None].expand(-1,cfg.ny)/cfg.ny).reshape(-1)
    initial = torch.stack((Y,torch.zeros_like(Y)),dim=1)
    # Both walls, equally weighted; no Y=0 artificial centreline boundary.
    right_wall = torch.stack((torch.ones_like(T), T), dim=1)
    left_wall = torch.stack((-torch.ones_like(T), T), dim=1)
    wall = torch.cat((left_wall, right_wall), dim=0)
    wall_weight = torch.cat((0.5*w, 0.5*w), dim=0)
    assert abs(float(pde_w.sum())-1.) < 1e-6
    return {'pde':(pde_xy,pde_w), 'init':(initial,torch.full_like(Y,1./cfg.ny)),
            'wall':(wall,wall_weight)}


def loss_terms(model,kind,z,cfg):
    if kind=='pde':
        return pde_parts(model,z,cfg)
    if kind=='init':
        U,N,S = model(z)
        return {'init':cfg.w4*(U.square()+S.square()+cfg.normal_weight*N.square())}
    if kind=='wall':
        U,_,_ = model(z)
        return {'wall':cfg.w5*U.square()}
    raise ValueError(kind)


def objective(model, grids, cfg, backward=False, collect=False):
    p=next(model.parameters())
    total=torch.zeros((),device=p.device,dtype=p.dtype)
    parts={'mom':0.,'Bxy':0.,'Bxx':0.,'init':0.,'wall':0.} if collect else None
    for kind,(coords,weights) in grids.items():
        for j in range(0,len(coords),cfg.chunk):
            z=coords[j:j+cfg.chunk]
            w=weights[j:j+cfg.chunk,None]
            sq=loss_terms(model,kind,z,cfg)
            q=sum((w*v).sum() for v in sq.values())
            if backward:
                q.backward()
            total = total+q.detach()
            if collect:
                for key,val in sq.items():
                    parts[key]+=float((w*val).sum().detach())
    return total,parts


def grad_norm(model):
    return math.sqrt(sum(float(p.grad.detach().square().sum()) for p in model.parameters()
                         if p.grad is not None))


def boundary_errors(model,dev,dtype):
    yy=torch.linspace(-1,1,51,device=dev,dtype=dtype)
    tt=torch.linspace(0,model.Tmax,51,device=dev,dtype=dtype)
    with torch.no_grad():
        U0,N0,S0=model(torch.stack((yy,torch.zeros_like(yy)),1))
        Utop,_,_=model(torch.stack((torch.ones_like(tt),tt),1))
        Ubottom,_,_=model(torch.stack((-torch.ones_like(tt),tt),1))
    return {"init_U":float(U0.abs().max()),"init_N":float(N0.abs().max()),
            "init_S":float(S0.abs().max()),
            "wall_Y_minus1":float(Ubottom.abs().max()),
            "wall_Y_plus1":float(Utop.abs().max())}


def csv_log(path,values):
    header=['stage','step','loss','mom','Bxy','Bxx','init','wall','lr',
            'closure_calls','grad_norm','param_delta','seconds']
    fpath=Path(path)
    with fpath.open('a',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        if f.tell()==0:
            w.writerow(header)
        w.writerow(values)


def save_ckpt(path,cfg,model,opt,stage,astep,lstep,calls):
    data={'format':'fully_developed_fullY_soft_2layers_v1','config':asdict(cfg),
          'model':model.state_dict(),'optimizer':opt.state_dict() if opt else None,
          'stage':stage,'adam_step':astep,'lbfgs_step':lstep,'closures':calls}
    dst=Path(path);temp=dst.with_suffix('.tmp')
    torch.save(data,temp)
    temp.replace(dst)


def load_ckpt(filename):
    ck=torch.load(filename,map_location='cpu',weights_only=False)
    if ck.get('format')!='fully_developed_fullY_soft_2layers_v1':
        raise ValueError('Not a compatible soft-BC/SPD checkpoint; old hard-BC or non-SPD checkpoints cannot be resumed.')
    return ck


def validate_resume(cfg,old):
    keys=['E','Tmax','beta','G','hidden','depth','ny','time_slices',
          'w1','w2','w3','w4','w5','w6','normal_weight',
          'spd_offset','focus_strength','focus_tau']
    for key in keys:
        a=getattr(cfg,key);b=old[key]
        if key=='time_slices':
            equal=tuple(tuple(x) for x in a)==tuple(tuple(x) for x in b)
        elif isinstance(a,(float,int)):
            equal=math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12)
        else:
            equal=a==b
        if not equal:
            raise ValueError(f'Checkpoint/config differ at {key}: {a} versus {b}')


def train(cfg):
    if not (cfg.E>0 and 0<cfg.beta<1 and cfg.chunk>0 and cfg.depth==2 and cfg.normal_weight>0):
        raise ValueError('E>0, 0<beta<1, chunk>0, depth=2 and normal_weight>0 required')
    seed_all(cfg.seed)
    dev=device_of(cfg.device)
    out=Path(cfg.outdir)
    out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(asdict(cfg),indent=2),encoding='utf-8')
    logfile=out/'loss_history_soft.csv'
    state=load_ckpt(cfg.resume) if cfg.resume else None
    if state: validate_resume(cfg,state['config'])
    if cfg.eval_only and state is None:
        raise ValueError('eval-only needs a soft checkpoint (--resume)')
    stage=state['stage'] if state else 'adam'
    adam_done=int(state['adam_step']) if state else 0
    lbfgs_done=int(state['lbfgs_step']) if state else 0
    closures=int(state.get('closures',0)) if state else 0
    dtype=dtype_of(cfg.lbfgs_dtype if stage=='lbfgs' else cfg.adam_dtype)
    model=TwoFieldSoftPINN(cfg).to(device=dev,dtype=dtype)
    if state: model.load_state_dict(state['model'])
    print(f'[START] FULL Y=[-1,1], SOFT IC/walls, NO CENTER BC, E={cfg.E:g}; '
          f'device={dev}, width={cfg.hidden}, depth={cfg.depth}, '
          f'PDE midpoints={cfg.ny*sum(n for _,_,n in cfg.time_slices)}, '
          'SPD triangular-factor/Softplus ON',flush=True)
    if cfg.eval_only:
        return model
    start_time=time.time()
    if stage=='adam':
        optim=torch.optim.Adam(model.parameters(),lr=cfg.adam_lr)
        if state and state['optimizer'] is not None:
            optim.load_state_dict(state['optimizer'])
        grids=build_grids(cfg,dev,dtype)
        for step in range(adam_done+1,cfg.adam_steps+1):
            # Constant Adam learning rate throughout, as specified for this benchmark.
            for g in optim.param_groups:g['lr']=cfg.adam_lr
            optim.zero_grad(set_to_none=True)
            objective(model,grids,cfg,backward=True)
            optim.step()
            if step==adam_done+1 or step%cfg.log_every==0 or step==cfg.adam_steps:
                L,parts=objective(model,grids,cfg,collect=True)
                csv_log(logfile,['adam',step,float(L),*[parts[k] for k in ('mom','Bxy','Bxx','init','wall')],
                                  optim.param_groups[0]['lr'],0,'','',time.time()-start_time])
                print(f'[ADAM] {step} L={float(L):.6e} PDE={parts["mom"]+parts["Bxy"]+parts["Bxx"]:.3e} '
                      f'IC={parts["init"]:.3e} walls={parts["wall"]:.3e}',flush=True)
            if step%cfg.save_every==0 or step==cfg.adam_steps:
                save_ckpt(out/'checkpoint_last.pth',cfg,model,optim,'adam',step,0,closures)
        save_ckpt(out/'checkpoint_adam_final.pth',cfg,model,optim,'adam',cfg.adam_steps,0,closures)
        model=model.to(dtype=dtype_of(cfg.lbfgs_dtype))
        dtype=dtype_of(cfg.lbfgs_dtype)
        grids=build_grids(cfg,dev,dtype)
        lbfgs_done=0
        print('[STAGE] Switching to fresh float64 L-BFGS optimizer',flush=True)
    else:
        model=model.to(dtype=dtype_of(cfg.lbfgs_dtype))
        dtype=dtype_of(cfg.lbfgs_dtype)
        grids=build_grids(cfg,dev,dtype)
    if lbfgs_done>=cfg.lbfgs_steps:
        print('[DONE] L-BFGS already reached requested step total',flush=True)
        return model
    optim=torch.optim.LBFGS(model.parameters(),lr=cfg.lbfgs_lr,
                            max_iter=1,max_eval=12,history_size=cfg.lbfgs_history,
                            line_search_fn='strong_wolfe',
                            tolerance_grad=1e-11,tolerance_change=1e-14)
    if stage=='lbfgs' and state and state['optimizer'] is not None:
        optim.load_state_dict(state['optimizer'])
    previous=float(objective(model,grids,cfg)[0])
    stalled=0
    for step in range(lbfgs_done+1,cfg.lbfgs_steps+1):
        old=[p.detach().clone() for p in model.parameters()]
        start_closures=closures
        def closure():
            nonlocal closures
            closures+=1
            optim.zero_grad(set_to_none=True)
            val,_=objective(model,grids,cfg,backward=True)
            if not torch.isfinite(val).item():
                raise FloatingPointError('Nonfinite closure loss')
            return val
        optim.step(closure)
        L=float(objective(model,grids,cfg)[0])
        movement=math.sqrt(sum(float((p.detach()-p0).square().sum()) for p,p0 in zip(model.parameters(),old)))
        dL=previous-L
        stalled=0 if dL>max(1e-12,1e-9*abs(previous)) else stalled+1
        if step==lbfgs_done+1 or step%cfg.lbfgs_log_every==0 or step==cfg.lbfgs_steps or (cfg.lbfgs_patience>0 and stalled>=cfg.lbfgs_patience):
            optim.zero_grad(set_to_none=True)
            chk,parts=objective(model,grids,cfg,backward=True,collect=True)
            gn=grad_norm(model)
            csv_log(logfile,['lbfgs',step,float(chk),*[parts[k] for k in ('mom','Bxy','Bxx','init','wall')],
                              optim.param_groups[0]['lr'],closures,gn,movement,time.time()-start_time])
            print(f'[LBFGS] {step} L={L:.6e} dL={dL:+.2e} grad={gn:.2e} '
                  f'dTheta={movement:.2e} calls={closures-start_closures} stalled={stalled}',flush=True)
        previous=L
        if step%cfg.lbfgs_save_every==0 or step==cfg.lbfgs_steps or (cfg.lbfgs_patience>0 and stalled>=cfg.lbfgs_patience):
            save_ckpt(out/'checkpoint_last.pth',cfg,model,optim,'lbfgs',cfg.adam_steps,step,closures)
        if cfg.lbfgs_patience>0 and stalled>=cfg.lbfgs_patience:
            print('[STOP] L-BFGS no effective progress; stopped early',flush=True)
            break
    errors=boundary_errors(model,dev,dtype)
    (out/'soft_boundary_errors.json').write_text(json.dumps(errors,indent=2),encoding='utf8')
    print('[FINAL] Soft IC and two-wall errors:',errors,flush=True)
    return model


@torch.no_grad()
def predict(model,Y,T,batch=4096):
    Y,T=np.broadcast_arrays(np.asarray(Y,dtype=np.float64),np.asarray(T,dtype=np.float64))
    pts=np.stack((Y.ravel(),T.ravel()),1)
    p=next(model.parameters())
    pred=[]
    model.eval()
    for j in range(0,len(pts),batch):
        Z=torch.as_tensor(pts[j:j+batch],device=p.device,dtype=p.dtype)
        pred.append(torch.cat(model(Z),1).detach().cpu().numpy())
    data=np.concatenate(pred,axis=0).reshape(*Y.shape,3)
    return data[...,0],data[...,1],data[...,2]  # U,N,S


def coefficients(E,mode_count=384,beta=1/9):
    n=(2*np.arange(1,mode_count+1)-1)*np.pi
    a=1+beta*E*n*n/4
    gamma=1-(2-beta)*E*n*n/4
    d=np.lib.scimath.sqrt(a*a-E*n*n).astype(np.complex128)
    r1=(-a+d)/2
    r2=(-a-d)/2
    c1=(1+gamma/d)/2
    c2=(1-gamma/d)/2
    return n,r1,r2,c1,c2


def exact_u(y,T,E,modes=384,beta=1/9):
    y,T=np.broadcast_arrays(np.asarray(y,dtype=float),np.asarray(T,dtype=float))
    yy=y.ravel(); tt=T.ravel()
    n,r1,r2,c1,c2=coefficients(E,modes,beta)
    answer=np.empty(len(yy))
    for j in range(0,len(yy),1600):
        sl=slice(j,j+1600)
        phi=(c1*np.exp(tt[sl,None]*r1)+c2*np.exp(tt[sl,None]*r2)).real
        spatial=np.sin((1+yy[sl,None])*n[None,:]/2)/n[None,:]**3
        answer[sl]=1.5*(1-yy[sl]**2)-48*(phi*spatial).sum(axis=1)
    return answer.reshape(y.shape)


def configure_cli(cfg):
    p=argparse.ArgumentParser(description='Fully developed Oldroyd-B SOFT-BC benchmark')
    for key,k in [('hidden',int),('ny',int),('adam-steps',int),('adam-lr',float),
                  ('lbfgs-steps',int),('lbfgs-lr',float),('chunk',int),('w2',float),('w3',float),
                  ('w4',float),('w5',float),('device',str),('outdir',str),
                  ('resume',str),('seed',int)]:
        p.add_argument('--'+key,type=k,default=None)
    p.add_argument('--eval-only',action='store_true')
    p.add_argument('--quick-test',action='store_true')
    args=p.parse_args()
    for key,val in vars(args).items():
        if key not in ('eval_only','quick_test') and val is not None:
            setattr(cfg,key,val)
    cfg.eval_only=args.eval_only
    if args.quick_test:
        cfg.hidden=12
        cfg.depth=2
        cfg.ny=5
        cfg.time_slices=tuple((a,b,2) for a,b,_ in cfg.time_slices)
        cfg.adam_steps=2
        cfg.lbfgs_steps=3
        cfg.chunk=16
        cfg.log_every=1
        cfg.save_every=1
        cfg.lbfgs_log_every=1
        cfg.lbfgs_save_every=1
    return cfg
