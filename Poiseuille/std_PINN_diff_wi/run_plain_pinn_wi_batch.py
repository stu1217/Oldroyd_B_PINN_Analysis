#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-network, no-Cholesky PINN benchmark for Wi=1,3,5,7,10.
Read Wi=1 proposed-run settings only as a FAIR EXPERIMENT CONFIG template,
never reuse its model parameters. Every Wi is independently trained from scratch.
The same strong PDEs, midpoint grids, integral weights and initial/boundary
losses are retained. Collects relative L2 errors and measured training time.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import poiseuille_plain_one_net as core

WIS_IN_TABLE = (1, 3, 5, 7, 10)
TABLE_FIELDS = (
    'Wi', 'lambda', 'status', 'epochs_completed', 'configured_epochs', 'seed', 'param_count',
    'hidden_width', 'nx', 'ny', 'nt', 'interior_midpoints', 'test_nx', 'test_ny',
    'u_relative_L2', 'tau_xx_relative_L2', 'tau_xy_relative_L2',
    'u_relative_L2_percent', 'tau_xx_relative_L2_percent', 'tau_xy_relative_L2_percent',
    'u_absolute_L2', 'tau_xx_absolute_L2', 'tau_xy_absolute_L2',
    'training_seconds_measured', 'training_seconds_complete',
    'evaluation_seconds', 'checkpoint', 'notes',
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--proposed-wi1-dir', required=True,
                   help='Original proposed-model Wi=1 checkpoint folder, used ONLY to copy experiment settings (no weight reuse)')
    p.add_argument('--outdir', default='poiseuille_Wi_sweep',
                   help='Separate root for all new Wi outputs and summaries')
    p.add_argument('--wis', default='1,3,5,7,10',
                   help='All Wi values to train including Wi=1 for the plain baseline')
    p.add_argument('--plain-width', type=int, default=444,
                   help='Hidden width matched to the original 3x256 two-layer parameter count')
    p.add_argument('--device', default='auto')
    p.add_argument('--skip-plots', action='store_true',
                   help='Only suppress 2D plots; scalar relative L2 still calculated')
    p.add_argument('--summary-only', action='store_true',
                   help='Rebuild five-Wi table from existing checkpoints; no training')
    p.add_argument('--check-only', action='store_true',
                   help='Verify each exact PDE and outlet condition; no training')
    p.add_argument('--fresh', action='store_true',
                   help='Reject any existing checkpoint for a requested Wi')
    return p.parse_args()


def resolve_wi1_dir(value):
    p = Path(value).expanduser()
    possibilities = [p]
    if not p.is_absolute():
        possibilities.append(Path(__file__).resolve().parent / p)
        possibilities.append(Path(__file__).resolve().parent.parent / p)
    for candidate in possibilities:
        if (candidate / 'checkpoint_last.pth').is_file():
            return candidate.resolve()
    options = '\n  '.join(str(s.resolve()) for s in possibilities)
    raise FileNotFoundError(
        'Wi=1 checkpoint not found. Please use --wi1-dir to point to the '
        'existing proposed-model Wi=1 output directory. Checked:\n  ' + options)


def load_trusted_checkpoint(path, device='cpu'):
    # torch.load uses Python object unpickling. Only use checkpoints created
    # by your own trusted Poiseuille training script.
    state = torch.load(path, map_location=device, weights_only=False)
    for key in ('config', 'model_state', 'epoch'):
        if key not in state:
            raise ValueError(f'Checkpoint missing {key}: {path}')
    return state


def original_config(wi1dir):
    saved = load_trusted_checkpoint(wi1dir / 'checkpoint_last.pth')
    vals = asdict(core.Config())
    unknown = sorted(set(saved['config']) - set(vals))
    if unknown:
        raise ValueError(f'Wi=1 checkpoint has unexpected Config keys: {unknown}')
    vals.update(saved['config'])
    base = core.Config(**vals)
    if not math.isclose(base.lam, 1, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f'Expected an actual Wi=1 checkpoint, found lam={base.lam}')
    return base


def parse_wi_list(value):
    wis = [int(v.strip()) for v in value.split(',') if v.strip()]
    if not wis or len(set(wis)) != len(wis) or any(wi <= 0 for wi in wis):
        raise ValueError('--wis must contain unique positive integer Wi values')
    return wis


def train_config(base, wi, folder, device_name):
    # All physics, quadrature resolutions, loss coefficients, model layout,
    # seed, time horizon and testing settings are inherited from Wi=1.
    return replace(base, lam=float(wi), outdir=str(folder), device=device_name)


def calculate_relative_errors(model, c, dev):
    """Same fixed spatial midpoint test grid for EVERY Wi. Full L2 ratios.

    ||q-q*||_L2 / ||q*||_L2, with q = u, tau_xx, tau_xy.
    Uniform area element cancels in ratios. Absolute L2 uses sqrt(L*H).
    """
    xs = core.midpoints(c.test_nx, 0, c.L)
    ys = core.midpoints(c.test_ny, 0, c.H)
    t = torch.tensor([c.T], dtype=xs.dtype)
    z = core.cartesian_txy(t, xs, ys)
    with torch.no_grad():
        uv, p, B = core.batch_forward(model, z, dev, c.plot_batch)
    uv_star, p_star, B_star = core.exact_fields(z, c)
    # Cast BEFORE subtracting 1 or multiplying by eta_p/lambda.
    u = uv[:, 0].double(); ue = uv_star[:, 0].double()
    tau_xx = (c.eta_p / c.lam) * (B[:, 0].double() - 1.0)
    tau_xx_star = (c.eta_p / c.lam) * (B_star[:, 0].double() - 1.0)
    tau_xy = (c.eta_p / c.lam) * B[:, 1].double()
    tau_xy_star = (c.eta_p / c.lam) * B_star[:, 1].double()

    area = c.L * c.H
    def pair(pred, exact, key):
        error_sq = float(torch.mean((pred-exact)**2))
        reference_sq = float(torch.mean(exact**2))
        if not math.isfinite(error_sq) or not math.isfinite(reference_sq):
            raise FloatingPointError(f'Nonfinite {key} L2 error')
        if reference_sq < 1.e-24:
            raise ZeroDivisionError(f'{key} reference L2 norm too small to normalize')
        return math.sqrt(error_sq/reference_sq), math.sqrt(area * error_sq)

    u_rel, u_abs = pair(u, ue, 'u')
    xx_rel, xx_abs = pair(tau_xx, tau_xx_star, 'tau_xx')
    xy_rel, xy_abs = pair(tau_xy, tau_xy_star, 'tau_xy')
    return {
        'u_relative_L2':u_rel, 'tau_xx_relative_L2':xx_rel,
        'tau_xy_relative_L2':xy_rel,
        'u_relative_L2_percent':100*u_rel,
        'tau_xx_relative_L2_percent':100*xx_rel,
        'tau_xy_relative_L2_percent':100*xy_rel,
        'u_absolute_L2':u_abs, 'tau_xx_absolute_L2':xx_abs,
        'tau_xy_absolute_L2':xy_abs,
    }


def load_model_for_evaluation(c, path, dev):
    state = load_trusted_checkpoint(path, dev)
    # Check that this is the intended physical/model problem. Allowed changes
    # (e.g. plot settings and outdir) are handled by the original function.
    core.assert_same_problem(state['config'], c)
    model = core.PlainOneNetOldroydB(c).to(dev)
    model.load_state_dict(state['model_state'], strict=True)
    model.eval()
    return model, int(state['epoch'])


def get_training_time(runtime_file, wi1_time_override=None):
    if wi1_time_override is not None:
        return float(wi1_time_override), True, 'provided measured training duration'
    if runtime_file.is_file():
        rec = json.loads(runtime_file.read_text(encoding='utf8'))
        if rec.get('training_seconds_complete'):
            return float(rec['training_seconds_measured']), True, 'measured full training time'
        if rec.get('training_seconds_measured') is not None:
            return float(rec['training_seconds_measured']), False, 'partial measured time only'
    return None, False, 'training time not recorded; do not report as zero'


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def collect_one(wi, c, checkpoint_path, runtime_path, dev, wi1_override=None):
    row = {key:'' for key in TABLE_FIELDS}
    row.update(Wi=wi, **{'lambda':c.lam}, seed=c.seed, hidden_width=c.hidden,
               nx=c.nx,ny=c.ny,nt=c.nt,interior_midpoints=c.nx*c.ny*c.nt,
               test_nx=c.test_nx,test_ny=c.test_ny,
               configured_epochs=c.epochs,checkpoint=str(checkpoint_path),
               param_count=c.hidden*c.hidden+11*c.hidden+6)
    if not checkpoint_path.is_file():
        row['status']='missing'
        row['notes']='No checkpoint yet'
        return row
    model, ep = load_model_for_evaluation(c, checkpoint_path, dev)
    row['epochs_completed'] = ep
    start=time.perf_counter()
    row.update(calculate_relative_errors(model, c, dev))
    if dev.type=='cuda':torch.cuda.synchronize(dev)
    row['evaluation_seconds']=time.perf_counter()-start
    timed, complete, timing_note = get_training_time(runtime_path, wi1_override)
    row['training_seconds_measured'] = timed if timed is not None else ''
    row['training_seconds_complete'] = complete
    row['status'] = 'complete' if ep >= c.epochs else 'incomplete'
    row['notes'] = timing_note
    return row


def write_comparison_template(rows, out):
    cols=('Wi','Method','u_relative_L2','tau_xx_relative_L2',
          'tau_xy_relative_L2','training_seconds','solve_seconds','hardware',
          'trainable_parameters','mesh_or_collocation','status','notes')
    data=[]
    for r in rows:
        for method in ('Proposed PINN','Plain PINN','FEM/FVM'):
            if method=='Plain PINN':
                item={'Wi':r['Wi'],'Method':method,
                      'u_relative_L2':r['u_relative_L2'],
                      'tau_xx_relative_L2':r['tau_xx_relative_L2'],
                      'tau_xy_relative_L2':r['tau_xy_relative_L2'],
                      'training_seconds':r['training_seconds_measured'] if r['training_seconds_complete'] else '',
                      'solve_seconds':'','hardware':'',
                      'trainable_parameters':r['param_count'],
                      'mesh_or_collocation':r['interior_midpoints'],
                      'status':r['status'],
                      'notes':'No Cholesky, direct symmetric B; time only when fully measured'}
            else:
                item={'Wi':r['Wi'],'Method':method,'status':'NOT COMPUTED',
                      'notes':'Fill with real independently measured results'}
            data.append(item)
    write_csv(out, data, cols)


def rebuild_table(base, root, dev):
    records=[]
    for wi in WIS_IN_TABLE:
        directory=root/f'Wi_{wi}'
        c=train_config(base, wi, directory, str(dev))
        ck=directory/'checkpoint_last.pth'
        runtime=directory/'training_runtime.json'
        record=collect_one(wi,c,ck,runtime,dev)
        records.append(record)
    out=root/'plain_pinn_relative_L2_by_Wi.csv'
    write_csv(out, records, TABLE_FIELDS)
    write_comparison_template(records,root/'reviewer17_plain_pinn_comparison_template.csv')
    print('[TABLE] '+str(out.resolve()), flush=True)
    for row in records:
        print(f"Wi={row['Wi']:>2}: status={row['status']:<10} "
              f"u={str(row['u_relative_L2']):>18} "
              f"tau_xx={str(row['tau_xx_relative_L2']):>18} "
              f"tau_xy={str(row['tau_xy_relative_L2']):>18}",flush=True)
    return records


def train_wi(wi, base, root, dev, skip_plots=False, fresh=False):
    folder=root/f'Wi_{wi}'
    c=train_config(base, wi, folder, str(dev))
    core.validate_exact(c)
    folder.mkdir(parents=True, exist_ok=True)
    core.write_config(c, folder)
    ck=folder/'checkpoint_last.pth'
    if fresh and ck.is_file():
        raise FileExistsError('Refusing to overwrite existing checkpoint: '+str(ck))
    start_ep = (int(load_trusted_checkpoint(ck)['epoch']) if ck.is_file() else 0)
    if start_ep >= c.epochs:
        print(f'[SKIP Wi={wi}] checkpoint already completed {start_ep}/{c.epochs} epochs; '
              'no retraining or timing changes. Use --summary-only to rebuild tables.',flush=True)
        return
    print(f'\n[START Wi={wi}] epochs={c.epochs}, completed={start_ep}, '
          f'nx,ny,nt={c.nx},{c.ny},{c.nt}, width={c.hidden}, seed={c.seed}',flush=True)
    if dev.type=='cuda':torch.cuda.synchronize(dev)
    t_start=time.perf_counter()
    model=core.train(c,folder,dev,fresh=False)
    if dev.type=='cuda':torch.cuda.synchronize(dev)
    train_sec=time.perf_counter()-t_start
    end_ep=int(load_trusted_checkpoint(ck)['epoch'])
    prev=folder/'training_runtime.json'
    previous=json.loads(prev.read_text(encoding='utf8')) if prev.is_file() else {}
    prior=float(previous.get('training_seconds_measured',0.0) or 0.0)
    prev_coverage=bool(previous.get('training_seconds_complete',False))
    complete_coverage=((start_ep==0 or prev_coverage) and end_ep>=c.epochs)
    runtime={
        'Wi':wi,'lambda':c.lam,'epochs_before_run':start_ep,
        'epochs_after_run':end_ep,'epochs_configured':c.epochs,
        'training_seconds_this_invocation':train_sec,
        'training_seconds_measured':prior+train_sec,
        'training_seconds_complete':complete_coverage,
        'note':'Training-only wall-clock in this launcher, excluding plotting and error evaluation. '
               'If an earlier job was interrupted before writing timing, this is partial.',
        'last_completed_at':datetime.now().astimezone().isoformat(),
    }
    prev.write_text(json.dumps(runtime,indent=2,ensure_ascii=False),encoding='utf8')
    model.eval()
    metrics=core.true_err_metrics(model,c,dev)
    (folder/'metrics_t2.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    if not skip_plots:
        limits=core.generate_plots(model,c,folder,dev)
        (folder/'shared_color_limits.json').write_text(json.dumps(limits,indent=2),encoding='utf8')
    extra=calculate_relative_errors(model,c,dev)
    (folder/'relative_component_errors.json').write_text(json.dumps(extra,indent=2),encoding='utf8')
    print(f'[DONE Wi={wi}] wall training seconds in this invocation={train_sec:.2f}, '
          f'epochs={end_ep}, u_rel={extra["u_relative_L2"]:.6e}, '
          f'tau_xx_rel={extra["tau_xx_relative_L2"]:.6e}, '
          f'tau_xy_rel={extra["tau_xy_relative_L2"]:.6e}',flush=True)


def main():
    a=parse_args()
    requested=parse_wi_list(a.wis)
    if a.plain_width<=0:
        raise ValueError('--plain-width must be positive')
    proposed=resolve_wi1_dir(a.proposed_wi1_dir)
    base=original_config(proposed)
    if base.hidden != 256:
        print(f'[WARN] Proposed checkpoint width={base.hidden} (original expected 256); '
              'compare actual parameter counts before publication.',flush=True)
    # Only change architecture: the one-network width is matched to parameter
    # count; retain all physics, grids, loss coefficients and optimizer config.
    base=replace(base,hidden=a.plain_width)
    w=original_config(proposed).hidden
    original_count=3*((3+1)*w+(w+1)*w)+(w+1)*6
    plain_count=a.plain_width**2+11*a.plain_width+6
    print(f'[ARCHITECTURE] proposed 3x{w} model: {original_count:,} parameters; '
          f'plain width={a.plain_width}: {plain_count:,} parameters; '
          f'difference={(plain_count/original_count-1)*100:+.5f}%',flush=True)
    dev=core.device_for(a.device)
    out=Path(a.outdir).expanduser().resolve()
    if out==proposed or proposed in out.parents:
        raise ValueError('Use a SEPARATE baseline directory; never overwrite proposed checkpoints')
    out.mkdir(parents=True, exist_ok=True)
    (out/'plain_baseline_config.json').write_text(json.dumps({
        'copied_from_proposed_wi1_checkpoint':str(proposed/'checkpoint_last.pth'),
        'config':{k:v for k,v in asdict(base).items() if k!='outdir'},
        'proposed_param_count':original_count, 'plain_param_count':plain_count,
        'architecture':'shared 3->H->H->6; raw Bxx,Bxy,Byy; no SPD reparameterization',
        'identical_midpoint_sets':True,
        'note':'Uniform loss quadrature; no triple sampling; fixed physics and boundary conditions'
    },indent=2),encoding='utf8')
    if a.check_only:
        for wi in requested:
            core.validate_exact(train_config(base,wi,out/f'Wi_{wi}',str(dev)))
        print('[CHECK ONLY] exact solutions verified; no training',flush=True)
        return
    if a.summary_only:
        rebuild_table(base,out,dev)
        return
    for wi in requested:
        try:
            train_wi(wi,base,out,dev,a.skip_plots,a.fresh)
        finally:
            rebuild_table(base,out,dev)
    print('[ALL REQUESTED WI FINISHED]',flush=True)

if __name__ == '__main__':
    main()
