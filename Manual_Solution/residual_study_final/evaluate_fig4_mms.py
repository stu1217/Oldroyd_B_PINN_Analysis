#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig-4-style three-curve mean±SD: Training Loss, physical E, Bound.

Training Loss: final selected optimizer state, own midpoint quadrature.
E: fixed independent 151x151 spatial midpoint grid at final time t=1.
Bound: NON-CERTIFIED unit-coefficient reference indicator from the grouped estimate.
No fitted constants, no use of E to tune Bound, no shared PDE-residual grid.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

import mms_core as core
import torch.nn.functional as F
from train_fig4_mms import GRID, LOSS_KEYS, DEFAULT_ROOT, DEFAULT_SEEDS, CHECKPOINT_VERSION, RESUME_CONFIG_KEYS


@torch.no_grad()
def measure_final_time_error(model: core.OldroydB_PINN, c: core.Config,
                             device: torch.device, dtype: torch.dtype,
                             eval_nx: int, eval_ny: int, chunk: int = 4096) -> dict:
    """Actual 2D t=T spatial midpoint integral, not a relative-MSE surrogate.

    The exact B inverse/determinant are analytic 2x2 expressions. log(det Btheta)
    is evaluated from Cholesky *diagonals* to avoid determinant cancellation.
    The evaluated model is never changed or converted to a different dtype.
    """
    model.eval()
    xs = core.midpoints(eval_nx, c.length, device, dtype)
    ys = core.midpoints(eval_ny, c.height, device, dtype)
    tt = torch.tensor([c.T], dtype=dtype, device=device)
    all_points = core.mesh_txy(tt, xs, ys)
    accum = torch.zeros(6, dtype=torch.float64, device=device)
    # [velocity error squared, B Frobenius error squared, entropy density,
    #  exact velocity squared, exact B Frobenius squared, max negative entropy]
    for X in all_points.split(chunk):
        up, _, bp = model(X)
        exact = core.mms_analytic(X.to(torch.float64), c)
        ue, be = exact["vel"], exact["B"]
        up, bp = up.double(), bp.double()
        eu = up-ue
        eb = bp-be
        accum[0] += eu.square().sum()
        accum[1] += (eb[:, 0].square()+2*eb[:, 1].square()+eb[:, 2].square()).sum()
        accum[3] += ue.square().sum()
        accum[4] += (be[:, 0].square()+2*be[:, 1].square()+be[:, 2].square()).sum()

        a,b,cc = be[:, 0], be[:, 1], be[:, 2]
        de = a*cc-b*b
        if torch.any(de <= 0):
            raise RuntimeError("Manufactured exact B is not positive definite")
        tr = (bp[:, 0]*cc + bp[:, 2]*a-2*bp[:, 1]*b)/de

        # Reconstruct exactly the same Cholesky diagonals used in the model.
        normalized = torch.cat((2*X[:,0:1]/c.T-1,
                                2*X[:,1:2]/c.length-1,
                                2*X[:,2:3]/c.height-1), dim=1)
        raw = model.net_B(normalized)
        l11 = (F.softplus(raw[:,0:1])+c.cholesky_epsilon).double().squeeze(1)
        l22 = (F.softplus(raw[:,2:3])+c.cholesky_epsilon).double().squeeze(1)
        logdet_bp = 2*(torch.log(l11)+torch.log(l22))
        h = tr-logdet_bp+torch.log(de)-2.0
        accum[5] = torch.minimum(accum[5], h.min())
        # Values below -1e-9 indicate serious numerical or implementation problems.
        if h.min().item() < -1e-6:
            raise RuntimeError(f"Relative entropy became substantially negative: {h.min().item()}")
        accum[2] += torch.clamp(h, min=0.0).sum()

    ds = c.length*c.height / (eval_nx*eval_ny)
    squared_u = float(ds*accum[0].item())
    squared_B = float(ds*accum[1].item())
    E1 = 0.5*c.rho*squared_u
    E2 = (c.eta_p/(2*c.lam))*ds*float(accum[2].item())
    return dict(E_total=E1+E2,E_kinetic=E1,E_entropy=E2,
                u_L2=math.sqrt(max(0,squared_u)),
                B_L2=math.sqrt(max(0,squared_B)),
                u_relative_L2=math.sqrt(squared_u/max(ds*float(accum[3].item()),1e-30)),
                B_relative_L2=math.sqrt(squared_B/max(ds*float(accum[4].item()),1e-30)))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--root', default=DEFAULT_ROOT)
    p.add_argument('--outdir', default='', help='Default: ROOT/summary')
    p.add_argument('--device', default='auto')
    p.add_argument('--eval-nx', type=int, default=151)
    p.add_argument('--eval-ny', type=int, default=151)
    p.add_argument('--chunk', type=int, default=64)
    p.add_argument('--seed-start', type=int, default=100)
    p.add_argument('--expected-seeds', type=int, default=DEFAULT_SEEDS)
    p.add_argument('--require-adam', type=int, default=50000)
    p.add_argument('--require-lbfgs', type=int, default=20000)
    p.add_argument('--require-width', type=int, default=128, help='Expected network width')
    p.add_argument('--allow-incomplete', action='store_true',
                   help='Preview completed seeds without requiring all groups and seeds')
    return p.parse_args()


def config_from(saved):
    cfg = core.Config()
    for f in fields(cfg):
        if f.name in saved:
            setattr(cfg, f.name, saved[f.name])
    return cfg


def save_csv(path,rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader();w.writerows(rows)


def find_checkpoints(root, a):
    found=[]
    expected=set(range(a.seed_start,a.seed_start+a.expected_seeds))
    for g,(nx,ny,nt) in GRID.items():
        gd = root / f'group_{g}_M{nx*ny*nt}'
        for seed in sorted(expected):
            path=gd/f'seed_{seed}'/'checkpoint_last.pth'
            if path.is_file():
                found.append((g,seed,path))
            elif not a.allow_incomplete:
                raise FileNotFoundError(f'Missing checkpoint: {path}')
            else:
                print(f'[missing] group={g}, seed={seed}: {path}',flush=True)
    if not found:
        raise FileNotFoundError('No requested checkpoints found')
    return found


def full_loss_parts(model, c, dev):
    data=core.build_grids(c,dev,torch.float64)
    with torch.enable_grad():
        v,parts=core.compute_full_loss(model,data,c,backward=False)
    del data
    if not math.isfinite(v) or not all(math.isfinite(float(q)) for q in parts.values()):
        raise FloatingPointError('Nonfinite loss or residual component')
    return float(v),{name:float(parts[name]) for name in LOSS_KEYS}


def estimate_bound(c, own_value):
    """Unit-coefficient reference indicator, NOT a certified upper bound.

    For d=2 and d_s=3, set all multiplicative coefficients of the
    grouped estimate and the entire exponential prefactor to one.
    No residual reevaluation on refined grids and no true-error fitting.
    """
    if not math.isfinite(own_value) or own_value < 0:
        raise FloatingPointError('Training loss must be finite and nonnegative')
    M_int = c.nx*c.ny*c.nt
    M_D = (2*c.nx+c.ny)*c.nt
    M_N = c.ny*c.nt
    M_init = c.nx*c.ny
    if min(M_int, M_D, M_N, M_init) <= 0:
        raise ValueError('All quadrature point counts must be positive')
    terms = dict(bound_int_sq=M_int**(-2.0/3.0),
                 bound_int_linear=M_int**(-1.0/3.0),
                 bound_D_sq=M_D**(-1.0),
                 bound_D_linear=M_D**(-0.5),
                 bound_N_sq=M_N**(-1.0),
                 bound_init_sq=M_init**(-1.0))
    sampling = sum(terms.values())
    root_loss = math.sqrt(own_value)
    return dict(Bound=own_value+root_loss+sampling,
                bound_sqrt_loss=root_loss,
                bound_sampling_sum=sampling, **terms)


def model_for(chk, c, dev):
    model=core.OldroydB_PINN(c).to(device=dev,dtype=torch.float64)
    model.load_state_dict(chk['model_state'],strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def evaluate_one(path, g, seed, a, device):
    chk=torch.load(path,map_location='cpu',weights_only=False)
    if chk.get('version')!=CHECKPOINT_VERSION:
        raise ValueError(f'Unexpected checkpoint format: {path}')
    c=config_from(chk['config'])
    if (c.nx,c.ny,c.nt)!=GRID[g] or c.seed!=seed:
        raise ValueError(f'Grid or seed mismatch: {path}')
    if c.T!=1 or c.length!=1 or c.height!=1 or c.hidden!=a.require_width:
        raise ValueError(f'Unexpected final settings in checkpoint {path}')
    if (chk['phase']!='lbfgs' or chk['adam_done']!=a.require_adam or
        chk['lbfgs_done']!=a.require_lbfgs):
        if a.allow_incomplete:
            print(f'[skip unfinished] {path}', flush=True)
            return None
        raise ValueError(f'Incomplete optimization steps in {path}: '
                         f'adam={chk["adam_done"]},lbfgs={chk["lbfgs_done"]}')
    # Enforce identical model/physics/loss/optimizer settings across all seeds/grids.
    signature = {k: chk['config'][k] for k in RESUME_CONFIG_KEYS if k not in ('nx','ny','nt','seed')}
    signature['optimizer_settings'] = chk['settings']
    if getattr(a, '_signature', None) is None:
        a._signature = signature
    elif a._signature != signature:
        raise ValueError(f'Inconsistent physics/network/optimizer configuration: {path}')
    model=model_for(chk,c,device)
    test_err=measure_final_time_error(model,c,device,torch.float64,
                                      a.eval_nx,a.eval_ny,a.chunk)
    c.chunk=a.chunk
    with torch.enable_grad():
        # Use float64, evaluate the SAVED LAST model at its own training nodes.
        final_loss,own_parts=full_loss_parts(model,c,device)
    bound=estimate_bound(c,final_loss)
    r=dict(group=g,seed=seed,nx=c.nx,ny=c.ny,nt=c.nt,
           M_int=c.nx*c.ny*c.nt,
           M_D=(2*c.nx+c.ny)*c.nt,M_N=c.ny*c.nt,M_init=c.nx*c.ny,
           width=c.hidden,T=c.T,adam_done=chk['adam_done'],
           lbfgs_done=chk['lbfgs_done'],
           lbfgs_effective=chk['lbfgs_effective'],
           lbfgs_closure_total=chk['lbfgs_closure_total'],
           checkpoint=str(path),
           Training_Loss=final_loss,epsilon=test_err['E_total'],
           E_kinetic=test_err['E_kinetic'],E_entropy=test_err['E_entropy'],
           u_L2=test_err['u_L2'],B_L2=test_err['B_L2'],
           **bound,**{'train_'+k:own_parts[k] for k in LOSS_KEYS})
    print(f'[result] g={g} seed={seed} loss={final_loss:.5e} '
          f'E={r["epsilon"]:.5e} Bound_est={r["Bound"]:.5e}',flush=True)
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    return r


def mean_sd(rows, key):
    arr=np.array([float(r[key]) for r in rows],dtype=float)
    if not np.all(np.isfinite(arr)):
        return float('nan'),float('nan')
    return float(arr.mean()),float(arr.std(ddof=1)) if len(arr)>1 else 0.0


def plot(rows,out, a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.asarray([r['M_int'] for r in rows],dtype=float)
    fig,ax=plt.subplots(figsize=(8.2,5.6),layout='constrained')
    for key,label,marker in [('Bound','Bound','^'),
                             ('Training_Loss','Training Loss','s'),
                             ('epsilon',r'$\varepsilon$','o')]:
        y=np.array([r[key+'_mean'] for r in rows],dtype=float)
        s=np.array([r[key+'_sd'] for r in rows],dtype=float)
        if not np.isfinite(y).all():
            continue
        lower=np.minimum(s,0.95*y)  # avoid non-positive lower whisker on a log axis
        upper=s
        if np.any(s>=y):
            print(f'[warning] {key}: mean-SD <=0 at some groups; lower error bar clipped for log scale',flush=True)
        ax.errorbar(x,y,yerr=np.vstack((lower,upper)),marker=marker,
                    capsize=5,lw=1.7,ms=6,label=label)
    ax.set_xscale('log');ax.set_yscale('log')
    ax.set_xticks(x, [f'{int(v):,}' for v in x])
    ax.minorticks_off()
    ax.set_xlabel('Number of interior midpoint residual points')
    ax.set_ylabel('Value (logarithmic scale)')
    ax.set_title('Oldroyd-B MMS | independent runs: mean ± SD')
    ax.grid(True,alpha=.25,which='major')
    ax.legend(loc='best')
    fig.savefig(out/'Fig4_three_curves.png',dpi=240)
    fig.savefig(out/'Fig4_three_curves.svg')
    plt.close(fig)


def main():
    a=parse_args()
    if min(a.eval_nx,a.eval_ny,a.chunk,a.expected_seeds)<1:
        raise ValueError('Test sizes, chunk and expected seeds must be positive')
    root=Path(a.root).expanduser()
    if not root.is_absolute():
        root=Path(__file__).resolve().parent/root
    root=root.resolve()
    found=find_checkpoints(root,a)
    out=Path(a.outdir).expanduser() if a.outdir else root/'summary'
    out.mkdir(parents=True,exist_ok=True)
    device=core.get_device(a.device)
    rows=[]
    print(f'[COMMON TEST] {a.eval_nx}x{a.eval_ny} fixed spatial midpoints '
          f'at t=1. No common PDE-residual grid. Bound: unit-coefficient reference indicator.',flush=True)
    for g,seed,path in found:
        result=evaluate_one(path,g,seed,a,device)
        if result is not None:
            rows.append(result)
    if not rows:
        raise RuntimeError('No fully completed models to evaluate')
    rows.sort(key=lambda r:(r['group'],r['seed']))
    save_csv(out/'all_runs.csv',rows)
    summary=[]
    for g,(nx,ny,nt) in GRID.items():
        vals=[r for r in rows if r['group']==g]
        if not vals:
            continue
        agg={'group':g,'nx':nx,'ny':ny,'nt':nt,'M_int':nx*ny*nt,
             'n_runs':len(vals),'seeds':','.join(str(v['seed']) for v in vals)}
        for key in ['Training_Loss','epsilon','Bound','u_L2','B_L2',
                    'E_kinetic','E_entropy','bound_sampling_sum','bound_sqrt_loss']:
            agg[key+'_mean'],agg[key+'_sd']=mean_sd(vals,key)
        summary.append(agg)
    save_csv(out/'mean_std_by_grid.csv',summary)
    summary.sort(key=lambda r:r['M_int'])
    plot(summary,out,a)
    (out/'summary_manifest.json').write_text(json.dumps({
        'domain':{'x':[0,1],'y':[0,1],'t':[0,1]},
        'training_grids':{str(g):list(v) for g,v in GRID.items()},
        'test':{'nx':a.eval_nx,'ny':a.eval_ny,'time':1,
                'points':'same fixed uniform cell-centre tensor grid for every model',
                'weights':'uniform 1/(nx*ny) to approximate spatial integrals'},
        'loss':'full weighted squared midpoint loss on OWN training grid after LAST optimization step',
        'epsilon':'kinetic-error integral + conformation matrix relative entropy on common test points',
        'bound':{
            'label':'Bound',
            'status':'unit-coefficient reference indicator; not a guaranteed upper bound',
            'formula':'L+sqrt(L)+M_int^(-2/3)+M_int^(-1/3)+M_D^(-1)+M_D^(-1/2)+M_N^(-1)+M_init^(-1)',
            'coefficients':'All multiplicative coefficients in the grouped estimate, including the entire exponential prefactor, are set to one.',
            'point_counts':'M_int=nx*ny*nt; M_D=(2*nx+ny)*nt; M_N=ny*nt; M_init=nx*ny',
            'warning':'Not a certified theorem bound. No refined residual grid or true-error fitting. The sampling terms decrease by construction.'},
        'summary_statistic':'untransformed arithmetic mean and sample standard deviation; log plot',
        'seeds':[a.seed_start,a.seed_start+a.expected_seeds-1],
        'groups_found':[r['group'] for r in rows],
        'n_models_evaluated':len(rows),
        'complete':len(rows)==len(GRID)*a.expected_seeds,
        'shared_experiment_config':a._signature,
    },ensure_ascii=False,indent=2),encoding='utf8')
    print('[FINISHED]',out.resolve(),flush=True)

if __name__=='__main__':
    main()
