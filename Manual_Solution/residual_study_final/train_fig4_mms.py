#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent MMS Figure-4-style study: four midpoint densities × five seeds.

Exact MMS, source terms, fields, boundary conditions and weighted quadrature
are imported unchanged from mms_core.py.

Adam = 50000 full-grid steps, LR 1e-3, float32; then L-BFGS = 20000 outer
calls (max_iter=1) using strong-Wolfe and float64. Final model ONLY.
Each (group, seed) has its own directory and resumable optimizer checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import torch

import mms_core as core

GRID = {1: (4, 4, 4), 2: (6, 6, 6), 3: (8, 8, 8), 4: (15, 15, 15)}
DEFAULT_ROOT = "mms_fig4_final_runs"
DEFAULT_SEEDS = 5
CHECKPOINT_VERSION = 4
LOSS_KEYS = tuple(core.LOSS_NAMES)
HISTORY_KEYS = ['phase', 'step', 'loss', *LOSS_KEYS, 'closure_calls', 'param_delta']
RESUME_CONFIG_KEYS = (
    'rho', 'eta_s', 'eta_p', 'lam', 'alpha', 'length', 'height', 'T',
    'U0', 'amp_u', 'amp_B', 'amp_p', 'hidden', 'nx', 'ny', 'nt', 'seed',
    'lr', 'w_mom', 'w_const', 'w_div', 'w_u_D', 'w_B_D', 'w_B_N',
    'w_traction', 'w_init_u', 'w_init_B', 'cholesky_epsilon'
)


def args_parse():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--group', choices=[str(g) for g in GRID] + ['all'], required=True)
    p.add_argument('--seed-start', type=int, default=100)
    p.add_argument('--num-seeds', type=int, default=DEFAULT_SEEDS)
    p.add_argument('--seed-list', default='', help='Comma-separated explicit seeds, overrides seed-start/count')
    p.add_argument('--outdir', default=DEFAULT_ROOT)
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--adam-steps', type=int, default=50000)
    p.add_argument('--adam-lr', type=float, default=1e-3)
    p.add_argument('--lbfgs-steps', type=int, default=20000,
                   help='Number of outer calls; closures may run multiple times')
    p.add_argument('--lbfgs-lr', type=float, default=0.5)
    p.add_argument('--lbfgs-history', type=int, default=20)
    p.add_argument('--lbfgs-stop-patience', type=int, default=0,
                   help='0 means no early stop; optional number of unchanged outer calls')
    p.add_argument('--chunk', type=int, default=64)
    p.add_argument('--adam-log-every', type=int, default=500)
    p.add_argument('--adam-save-every', type=int, default=1000)
    p.add_argument('--lbfgs-log-every', type=int, default=50)
    p.add_argument('--lbfgs-save-every', type=int, default=100)
    p.add_argument('--device', default='auto')
    p.add_argument('--alpha', type=float, default=0.001)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--fresh', action='store_true', help='Fail if a checkpoint already exists')
    return p.parse_args()


def config(a, g, seed):
    c = core.Config()
    c.nx, c.ny, c.nt = GRID[g]
    c.length, c.height, c.T = 1.0, 1.0, 1.0
    c.rho, c.eta_s, c.eta_p, c.lam, c.alpha = 1.0, 0.1, 0.9, 1.0, a.alpha
    c.U0, c.amp_u, c.amp_B, c.amp_p = 0.4, 0.25, 0.05, 0.02
    c.hidden, c.seed, c.chunk, c.lr = a.width, seed, a.chunk, a.adam_lr
    return c


def atomic_save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')
    os.replace(tmp, path)


def pack_model(model, optim, c, a, phase, n_adam, n_lbfgs, loss, parts, effective=0, total_closures=0):
    return {
        'version': CHECKPOINT_VERSION, 'phase': phase, 'adam_done': n_adam,
        'lbfgs_done': n_lbfgs, 'lbfgs_effective': effective,
        'lbfgs_closure_total': total_closures, 'model_state': model.state_dict(),
        'optimizer_state': optim.state_dict() if optim else None,
        'loss_final': float(loss),
        'parts_final': {k: float(parts[k]) for k in LOSS_KEYS},
        'config': asdict(c),
        'settings': {'adam_steps': a.adam_steps, 'adam_lr': a.adam_lr,
                     'lbfgs_steps': a.lbfgs_steps, 'lbfgs_lr': a.lbfgs_lr,
                     'lbfgs_history': a.lbfgs_history},
    }


def verify_checkpoint(chk, c, a):
    if chk.get('version') != CHECKPOINT_VERSION:
        raise ValueError('Incorrect checkpoint version. Use a new outdir for this experiment.')
    differences = [key for key in RESUME_CONFIG_KEYS
                   if chk['config'].get(key) != getattr(c, key)]
    if differences:
        raise ValueError(f'Checkpoint experiment settings changed: {differences}')
    old = chk['settings']
    if old['lbfgs_lr'] != a.lbfgs_lr or old['lbfgs_history'] != a.lbfgs_history:
        raise ValueError('L-BFGS optimizer settings changed during resume')
    if old['adam_steps'] != a.adam_steps:
        raise ValueError('Adam step budget changed during resume; this release fixes 50000 Adam steps')
    if a.lbfgs_steps < chk['lbfgs_done']:
        raise ValueError('Requested L-BFGS steps fewer than completed')


def loss_and_parts(model, grids, c):
    val, parts = core.compute_full_loss(model, grids, c, backward=False)
    if not math.isfinite(val) or any(not math.isfinite(float(v)) for v in parts.values()):
        raise FloatingPointError('Nonfinite loss or loss component')
    return float(val), parts


def log_row(path, phase, step, loss, parts, eval_count=0, delta=''):
    exists = path.exists()
    with path.open('a', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_KEYS)
        if not exists:
            writer.writeheader()
        writer.writerow({'phase': phase, 'step': step, 'loss': loss, **parts,
                         'closure_calls': eval_count, 'param_delta': delta})


def process(a, g, seed):
    c = config(a, g, seed)
    root = Path(a.outdir).expanduser()
    if not root.is_absolute():
        root = Path(__file__).resolve().parent / root
    base = root / f'group_{g}_M{c.nx*c.ny*c.nt}' / f'seed_{seed}'
    print(f'[MMS] group={g}, seed={seed}, grid={GRID[g]}, domain=[0,1]^3, '
          f'width={c.hidden}, Adam={a.adam_steps}, LBFGS={a.lbfgs_steps}', flush=True)
    if a.check_only:
        report = core.verify_manufactured_solution(c)
        print('[check-only]', report, flush=True)
        return
    base.mkdir(parents=True, exist_ok=True)
    target = base / 'checkpoint_last.pth'
    if a.fresh and target.exists():
        raise FileExistsError(f'Existing checkpoint {target}. Choose another outdir or resume.')
    device = core.get_device(a.device)
    core.configure_seed(seed)
    chk = torch.load(target, map_location='cpu', weights_only=False) if target.exists() else None
    if chk:
        verify_checkpoint(chk, c, a)
    dtype = torch.float64 if chk and chk['phase'] == 'lbfgs' else torch.float32
    model = core.OldroydB_PINN(c).to(device=device, dtype=dtype)
    if chk:
        model.load_state_dict(chk['model_state'], strict=True)
    adam_done = int(chk['adam_done']) if chk else 0
    lbfgs_done = int(chk['lbfgs_done']) if chk else 0
    hist = base / 'loss_history_two_stage.csv'
    if chk and hist.exists():
        with hist.open(newline='', encoding='utf8') as f:
            records = list(csv.DictReader(f))
        records = [r for r in records if int(r['step']) <= (adam_done if r['phase']=='adam' else lbfgs_done)]
        with hist.open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_KEYS)
            writer.writeheader(); writer.writerows(records)
    atomic_json({'group': g, 'seed': seed, 'grid': list(GRID[g]),
                 'counts': {'M_int': c.nx*c.ny*c.nt,
                            'M_D': (2*c.nx+c.ny)*c.nt,
                            'M_N': c.ny*c.nt,
                            'M_init': c.nx*c.ny},
                 'config': asdict(c), 'optimizer_settings': {
                     'adam_steps': a.adam_steps, 'adam_lr': a.adam_lr,
                     'lbfgs_steps': a.lbfgs_steps, 'lbfgs_lr': a.lbfgs_lr},
                 'model_selection': 'LAST MODEL (never best checkpoint)'},
                base / 'manifest.json')

    if adam_done < a.adam_steps:
        optimizer = torch.optim.Adam(model.parameters(), lr=a.adam_lr)
        if chk and chk['phase'] == 'adam':
            optimizer.load_state_dict(chk['optimizer_state'])
        grids = core.build_grids(c, device, torch.float32)
        for step in range(adam_done+1, a.adam_steps+1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            pre, _ = core.compute_full_loss(model, grids, c, backward=True)
            if not math.isfinite(pre):
                raise FloatingPointError(f'Adam pre-step loss nonfinite, step={step}')
            optimizer.step()
            record = step == 1 or step == a.adam_steps or step % a.adam_log_every == 0
            save = step == a.adam_steps or step % a.adam_save_every == 0
            if record or save:
                model.eval()
                post, parts = loss_and_parts(model, grids, c)
                if record:
                    log_row(hist, 'adam', step, post, parts)
                    print(f'[Adam] group={g} seed={seed} step={step}/{a.adam_steps} '
                          f'loss={post:.7e}', flush=True)
                if save:
                    pkg = pack_model(model, optimizer, c, a, 'adam', step, 0, post, parts)
                    atomic_save(pkg, target)
                    if step == a.adam_steps:
                        atomic_save(pkg, base / 'checkpoint_adam_final.pth')
            adam_done = step
        del grids, optimizer
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if a.lbfgs_steps == 0:
        print('[end Adam-only test] Final model is checkpoint_last.pth', flush=True)
        return

    if chk and chk['phase'] == 'lbfgs':
        print(f'[resume L-BFGS] group={g} seed={seed} outer_step={lbfgs_done}', flush=True)
    else:
        print(f'[transition] LAST Adam step {adam_done} -> float64 L-BFGS; no best-state substitution',
              flush=True)
    model.to(device=device, dtype=torch.float64)
    grids = core.build_grids(c, device, torch.float64)
    optimizer = torch.optim.LBFGS(model.parameters(), lr=a.lbfgs_lr,
                                 max_iter=1, max_eval=15,
                                 history_size=a.lbfgs_history,
                                 line_search_fn='strong_wolfe',
                                 tolerance_grad=1e-10,
                                 tolerance_change=1e-12)
    if chk and chk['phase'] == 'lbfgs':
        optimizer.load_state_dict(chk['optimizer_state'])

    effective = int(chk.get('lbfgs_effective', 0)) if chk else 0
    total_closures = int(chk.get('lbfgs_closure_total', 0)) if chk else 0
    unchanged = 0
    early_stopped = False
    for step in range(lbfgs_done+1, a.lbfgs_steps+1):
        before = torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()
        old_eval = int(optimizer.state.get(optimizer._params[0],{}).get('func_evals',0))

        def closure():
            with torch.enable_grad():
                optimizer.zero_grad(set_to_none=True)
                scalar, _ = core.compute_full_loss(model, grids, c, backward=True)
                if not math.isfinite(scalar):
                    raise FloatingPointError(f'L-BFGS closure nonfinite at outer step {step}')
                # All .grad values were accumulated over ALL quadrature chunks.
                return torch.tensor(scalar, device=device, dtype=torch.float64)

        optimizer.step(closure)
        after = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        delta = float(torch.linalg.vector_norm(after-before).item())
        scale = max(1.0, float(torch.linalg.vector_norm(after).item()))
        unchanged = unchanged+1 if delta <= 1e-14*scale else 0
        calls = (int(optimizer.state.get(optimizer._params[0],{}).get('func_evals',0))
                 - old_eval)
        effective += int(delta > 1e-14*scale)
        total_closures += calls
        lbfgs_done = step
        record = step == 1 or step == a.lbfgs_steps or step % a.lbfgs_log_every == 0
        save = step == a.lbfgs_steps or step % a.lbfgs_save_every == 0
        stop = a.lbfgs_stop_patience > 0 and unchanged >= a.lbfgs_stop_patience
        if record or save or stop:
            model.eval()
            post, parts = loss_and_parts(model, grids, c)
            if record or stop:
                log_row(hist, 'lbfgs', step, post, parts, calls, delta)
                print(f'[LBFGS] group={g} seed={seed} outer={step}/{a.lbfgs_steps} '
                      f'loss={post:.7e} closures={calls} param_delta={delta:.2e} '
                      f'unchanged={unchanged}', flush=True)
            if save or stop:
                atomic_save(pack_model(model, optimizer, c, a, 'lbfgs', adam_done,
                                       step, post, parts, effective, total_closures), target)
        if stop:
            early_stopped = True
            print(f'[EARLY STOP] effective parameter updates stopped; only {step} '
                  f'out of requested {a.lbfgs_steps} outer steps completed.', flush=True)
            break

    # If the requested L-BFGS budget has already been satisfied on a resume,
    # checkpoint_last.pth is already the exact final model; do not modify it.
    if not target.exists():
        raise RuntimeError('Last checkpoint missing')
    final = torch.load(target, map_location='cpu', weights_only=False)
    if final['phase'] != 'lbfgs':
        raise RuntimeError('Expected an L-BFGS final checkpoint')
    atomic_json({'group': g, 'seed': seed, 'grid': GRID[g],
                 'M_int': c.nx*c.ny*c.nt,
                 'adam_done': final['adam_done'],
                 'lbfgs_done': final['lbfgs_done'],
                 'lbfgs_effective': final['lbfgs_effective'],
                 'lbfgs_closure_total': final['lbfgs_closure_total'],
                 'adam_requested': a.adam_steps,
                 'lbfgs_requested': a.lbfgs_steps,
                 'early_stopped': early_stopped,
                 'final_loss': final['loss_final'],
                 'model_checkpoint': 'checkpoint_last.pth',
                 'model_selection': 'LAST OPTIMIZER STATE ONLY'},
                base / 'training_result.json')
    print(f'[COMPLETE] group={g} seed={seed}, Adam={final["adam_done"]}, '
          f'L-BFGS={final["lbfgs_done"]}, FINAL loss={final["loss_final"]:.7e}', flush=True)


def main():
    a = args_parse()
    if a.seed_list:
        seeds = [int(v.strip()) for v in a.seed_list.split(',') if v.strip()]
    else:
        seeds = list(range(a.seed_start, a.seed_start+a.num_seeds))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be non-empty and unique')
    for v in [a.width,a.adam_steps,a.chunk,a.adam_log_every,a.adam_save_every,
              a.lbfgs_log_every,a.lbfgs_save_every,a.lbfgs_history]:
        if v < 1:
            raise ValueError('Positive width/step/log/save/chunk values required')
    if a.lbfgs_steps < 0 or a.adam_lr <= 0 or a.lbfgs_lr <= 0:
        raise ValueError('Invalid step budget or learning rate')
    for g in (list(GRID) if a.group=='all' else [int(a.group)]):
        if a.check_only:
            process(a,g,seeds[0])
        else:
            for seed in seeds:
                process(a,g,seed)

if __name__=='__main__':
    main()
