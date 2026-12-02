#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Three Adam trajectories, 25 post-update samples each; no regression.
The core is the original manufactured-solution implementation.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import mms_core as core

COLS = ('seed', 'epoch', 'epsilon_loss', 'epsilon', 'E_kinetic', 'E_entropy')


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def write_csv(path, rows):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return [dict(seed=int(r['seed']), epoch=int(r['epoch']),
                     **{k: float(r[k]) for k in COLS[2:]}) for r in csv.DictReader(f)]


def parse_seeds(s):
    v = [int(x.strip()) for x in s.split(',') if x.strip()]
    if not v or len(v) != len(set(v)) or min(v) < 0:
        raise ValueError('Seeds must be unique nonnegative integers.')
    return v


def config(a, seed):
    c = core.Config()
    # Spatial domain is defined by core.Config; keep one source of truth.
    c.T = a.T
    c.hidden, c.nx, c.ny, c.nt = a.width, a.nx, a.ny, a.nt
    c.epochs, c.lr, c.chunk = a.epochs, a.lr, a.chunk
    c.dtype, c.device, c.seed = a.dtype, a.device, seed
    c.eval_nx, c.eval_ny = a.eval_nx, a.eval_ny
    return c


def signature(c, a):
    d = asdict(c)
    for k in ('seed', 'device', 'outdir', 'resume', 'log_every', 'save_every'):
        d.pop(k, None)
    return dict(version=1, config=d, record_every=a.record_every,
                error_rule='spatial_midpoint_at_T_float64', optimizer='Adam',
                loss_rule='original_weighted_full_midpoint_squared_residual')


@torch.no_grad()
def energy(model, c, device, eval_model, points, chunk):
    # Use the same parameter values, evaluated in double precision to avoid
    # subtractive cancellation in tr(Btheta B^{-1}) - logdet(...) - 2.
    # Never change the training model or its optimizer.
    eval_model.load_state_dict(model.state_dict())
    eval_model.eval()
    su = torch.zeros((), dtype=torch.float64, device=device)
    sh = torch.zeros_like(su)
    for X in points.split(chunk):
        up, _, bp = eval_model(X)
        e = core.mms_analytic(X, c)
        su += (up - e['vel']).square().sum()
        # Symmetric relative matrix C=L_exact^{-1} Btheta L_exact^{-T},
        # with the same positive eigenvalues as Btheta B_exact^{-1}.
        def matrix(b):
            return torch.stack((torch.stack((b[:, 0], b[:, 1]), -1),
                                torch.stack((b[:, 1], b[:, 2]), -1)), -2)
        be = matrix(e['B'])
        L = torch.linalg.cholesky(be)
        # Compute C-I from the difference directly, for small errors.
        D = torch.linalg.solve_triangular(L, matrix(bp)-be, upper=False)
        D = torch.linalg.solve_triangular(L, D.transpose(-1, -2), upper=False).transpose(-1, -2)
        z = torch.linalg.eigvalsh(0.5*(D+D.transpose(-1,-2)))
        if not torch.isfinite(z).all() or (z <= -1).any():
            raise FloatingPointError('Nonpositive or nonfinite relative conformation eigenvalue')
        # g(1+z)=z-log1p(z). Taylor evaluation near zero.
        small = z.abs() < 1e-4
        h = torch.where(small, z*z*(0.5-z/3+z*z/4-z*z*z/5), z-torch.log1p(z))
        if not torch.isfinite(h).all() or (h < -1e-14).any():
            raise FloatingPointError('Invalid relative entropy')
        sh += h.clamp_min(0).sum()
    ds = c.length*c.height / len(points)
    e1 = float(0.5*c.rho*ds*su)
    e2 = float(c.eta_p/(2*c.lam)*ds*sh)
    return e1, e2


def validate_rows(rows, seed, epochs, interval, complete=False):
    expected = list(range(interval, epochs+1, interval))
    actual = [r['epoch'] for r in rows]
    if actual != expected[:len(actual)] or (complete and actual != expected):
        raise ValueError(f'Seed {seed}: invalid/missing checkpoint steps: {actual}')
    for r in rows:
        if r['seed'] != seed or not all(math.isfinite(r[k]) for k in COLS[2:]):
            raise ValueError(f'Seed {seed}: invalid record {r}')
        if r['epsilon_loss'] <= 0 or r['epsilon'] <= 0 or min(r['E_kinetic'],r['E_entropy']) < 0:
            raise ValueError(f'Seed {seed}: nonpositive log-axis value or negative component {r}')
        if not math.isclose(r['epsilon'],r['E_kinetic']+r['E_entropy'],rel_tol=1e-12,abs_tol=1e-20):
            raise ValueError(f'Seed {seed}: inconsistent energy {r}')


def train_one(a, seed):
    c = config(a, seed)
    device, dtype = core.get_device(c.device), core.get_dtype(c.dtype)
    core.configure_seed(seed)
    run = Path(a.outdir)/f'seed_{seed}'
    run.mkdir(parents=True, exist_ok=True)
    sig = signature(c, a)
    manifest = run/'settings.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != sig:
        raise ValueError(f'{run}: experiment settings changed. Use a new outdir.')
    atomic_json(manifest,sig)
    model = core.OldroydB_PINN(c).to(device=device,dtype=dtype)
    opt = torch.optim.Adam(model.parameters(),lr=c.lr)
    ck = run/'checkpoint_last.pth'
    rows, start = [], 0
    if ck.exists():
        state = torch.load(ck, map_location=device, weights_only=False)
        if state['signature'] != sig or state['seed'] != seed:
            raise ValueError('Checkpoint settings mismatch')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        start, rows = state['epoch'], state['rows']
        validate_rows(rows,seed,start,a.record_every,complete=True)
        if start % a.record_every or start > a.epochs:
            raise ValueError('Unexpected checkpoint step')
        write_csv(run/'checkpoints.csv',rows)
        del state
    elif (run/'checkpoints.csv').exists():
        raise RuntimeError(f'{run}: CSV exists without matching checkpoint; refusing overwrite.')
    if start == a.epochs:
        print(f'[seed {seed}] already complete', flush=True); return
    data = core.build_grids(c,device,dtype)
    eval_model = core.OldroydB_PINN(c).to(device=device,dtype=torch.float64)
    pts = core.mesh_txy(torch.tensor([c.T], device=device,dtype=torch.float64),
                        core.midpoints(c.eval_nx,c.length,device,torch.float64),
                        core.midpoints(c.eval_ny,c.height,device,torch.float64))
    for ep in range(start+1,a.epochs+1):
        model.train(); opt.zero_grad(set_to_none=True)
        pre, _ = core.compute_full_loss(model,data,c,backward=True)
        if not math.isfinite(pre):
            raise FloatingPointError(f'seed={seed} epoch={ep}: nonfinite loss')
        opt.step()
        if ep == 1 or ep % a.log_every == 0:
            print(f'[seed {seed}] step {ep}/{a.epochs} pre-update loss={pre:.8e}',flush=True)
        if ep % a.record_every == 0:
            # Residual derivatives require autograd even for evaluation.
            model.eval()
            loss, _ = core.compute_full_loss(model,data,c,backward=False)
            e1,e2 = energy(model,c,device,eval_model,pts,a.eval_chunk)
            row = dict(seed=seed,epoch=ep,epsilon_loss=loss,epsilon=e1+e2,E_kinetic=e1,E_entropy=e2)
            rows.append(row)
            validate_rows(rows,seed,ep,a.record_every,complete=True)
            tmp = ck.with_suffix('.pth.tmp')
            torch.save(dict(signature=sig,seed=seed,epoch=ep,rows=rows,
                            model=model.state_dict(),optimizer=opt.state_dict()),tmp)
            os.replace(tmp,ck)
            write_csv(run/'checkpoints.csv',rows)
            print(f'  [record] seed={seed} step={ep} epsilon_loss={loss:.12e} epsilon={e1+e2:.12e}',flush=True)


def plot(a, seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    root = Path(a.outdir)
    rows=[]; ref=None
    for seed in seeds:
        run = root/f'seed_{seed}'
        sig = json.loads((run/'settings.json').read_text(encoding='utf-8'))
        if ref is None: ref=sig
        if sig != ref:
            raise ValueError('Seed configurations differ; cannot combine.')
        part = read_csv(run/'checkpoints.csv')
        validate_rows(part,seed,sig['config']['epochs'],sig['record_every'],complete=True)
        rows.extend(part)
    target = Path(a.plot_dir) if a.plot_dir else root/'summary'
    target.mkdir(parents=True,exist_ok=True)
    write_csv(target/'scatter_75_samples.csv',rows)
    fig, ax = plt.subplots(figsize=(6.4,4.9),layout='constrained')
    # Log-transform explicitly, preserving the former negative exponent tick style.
    if a.color_by_seed:
        for s in seeds:
            part=[r for r in rows if r['seed']==s]
            ax.scatter(np.log10([r['epsilon_loss'] for r in part]),
                       np.log10([r['epsilon'] for r in part]),s=32,alpha=.84,label=f'Seed {s}')
        ax.legend(frameon=False)
    else:
        ax.scatter(np.log10([r['epsilon_loss'] for r in rows]),
                   np.log10([r['epsilon'] for r in rows]),s=32,alpha=.84)
    ax.set_xlabel(r'$\log_{10}\varepsilon_{\mathrm{loss}}$',fontsize=13)
    ax.set_ylabel(r'$\log_{10}\varepsilon(T)$',fontsize=13)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.grid(True,alpha=.22); ax.set_axisbelow(True)
    for ext in ('png','pdf','svg'):
        fig.savefig(target/f'Fig6_energy_vs_training_loss.{ext}',dpi=300)
    plt.close(fig)
    atomic_json(target/'manifest.json',dict(settings=ref,seeds=seeds,n_samples=len(rows),
                 independent_trajectories=len(seeds),points_are_independent=False,
                 axes='log10(epsilon_loss), log10(epsilon(T)); no fit'))
    print(f'[plot] {len(rows)} samples from {len(seeds)} trajectories -> {target}',flush=True)


def main():
    defaults = core.Config()
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--seeds',default='100,101,102')
    p.add_argument('--width',type=int,default=defaults.hidden)
    p.add_argument('--T',type=float,default=defaults.T)
    p.add_argument('--nx',type=int,default=defaults.nx);p.add_argument('--ny',type=int,default=defaults.ny);p.add_argument('--nt',type=int,default=defaults.nt)
    p.add_argument('--epochs',type=int,default=defaults.epochs);p.add_argument('--record-every',type=int,default=2000)
    p.add_argument('--lr',type=float,default=defaults.lr)
    p.add_argument('--eval-nx',type=int,default=defaults.eval_nx);p.add_argument('--eval-ny',type=int,default=defaults.eval_ny)
    p.add_argument('--chunk',type=int,default=defaults.chunk);p.add_argument('--eval-chunk',type=int,default=4096)
    p.add_argument('--log-every',type=int,default=defaults.log_every)
    p.add_argument('--device',default='auto');p.add_argument('--dtype',choices=('float32','float64'),default='float32')
    p.add_argument('--outdir',default='mms_scatter_75_width128_runs');p.add_argument('--plot-dir',default=None)
    p.add_argument('--plot-only',action='store_true');p.add_argument('--train-only',action='store_true')
    p.add_argument('--color-by-seed',action='store_true');p.add_argument('--check-only',action='store_true')
    a=p.parse_args(); seeds=parse_seeds(a.seeds)
    if a.plot_only:
        plot(a,seeds);return
    if min(a.width,a.nx,a.ny,a.nt,a.epochs,a.record_every,a.eval_nx,a.eval_ny,a.chunk,a.eval_chunk,a.log_every)<=0 or a.T<=0 or a.lr<=0 or a.epochs%a.record_every:
        p.error('Positive settings required; epochs must be divisible by record-every.')
    core.verify_manufactured_solution(config(a,seeds[0]))
    if a.check_only:return
    for s in seeds:train_one(a,s)
    if not a.train_only:plot(a,seeds)

if __name__=='__main__':main()
