#!/usr/bin/env python3
"""Experiment B: three Adam trajectories, one terminal-energy scatter plot."""
import argparse
import csv
import json
import math
import numpy as np
import torch
import couette_core as core
import training as tr


def merge(a,strict=True):
    root=tr.root_dir(a);rows=[];signatures=[]
    for seed in range(a.merge_seed_start,a.merge_seed_start+a.expected_seeds):
        path=root/f'seed_{seed}'/'checkpoint_last.pth'
        if not path.exists():
            if strict:raise FileNotFoundError(path)
            print(f'[merge] waiting for completed seed {seed}; use --merge-only after all runs',flush=True);return
        chk=torch.load(path,map_location='cpu',weights_only=False)
        sig=chk['signature'];cfg=dict(sig['config']);cfg.pop('seed')
        expected=tr.signature(a,tr.config(a,seed),'B')
        if chk['version']!=tr.VERSION or sig!=expected:raise ValueError(f'Mismatched run settings: {path}')
        if chk['adam_done']!=a.adam_steps or chk['lbfgs_done']!=0:
            if strict:raise ValueError(f'Unfinished run {path}')
            print(f'[merge] seed {seed} unfinished',flush=True);return
        obs=chk['records'];steps=list(range(a.record_every,a.adam_steps+1,a.record_every))
        if [int(r['epoch']) for r in obs]!=steps or any(int(r['seed'])!=seed for r in obs):
            raise ValueError(f'Incorrect observation records: {path}')
        rows+=obs
    for r in rows:
        if not all(math.isfinite(r[k]) and r[k]>0 for k in ('Training_Loss','epsilon')):
            raise ValueError(f'Cannot log-transform nonpositive/nonfinite observation {r}')
    out=root/'summary';out.mkdir(parents=True,exist_ok=True)
    tr.write_csv(out/'all_observations.csv',rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig,ax=plt.subplots(figsize=(6.6,5),layout='constrained')
    color='C0'
    fits=[]
    for i,seed in enumerate(range(a.merge_seed_start,a.merge_seed_start+a.expected_seeds)):
        part=[r for r in rows if r['seed']==seed]
        x=np.log10([r['Training_Loss'] for r in part]);y=np.log10([r['epsilon'] for r in part])
        ax.scatter(x,y,marker='o',color=color,s=32,alpha=.8)
        # Optional diagnostic only, never drawn. Within-run samples are correlated.
        if len(x)>=2 and np.ptp(x)>1e-12:
            slope,intercept=np.polyfit(x,y,1);den=np.sum((y-y.mean())**2)
            r2=1-np.sum((y-(slope*x+intercept))**2)/den if den>0 else float('nan')
        else:slope=intercept=r2=float('nan')
        fits.append(dict(seed=seed,n_observations=len(x),log_loss_span=float(np.ptp(x)),slope=slope,intercept=intercept,R2=r2))
    ax.set(xlabel=r'$\log_{10}\varepsilon_{\mathrm{loss}}$', ylabel=r'$\log_{10}\varepsilon(T)$')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=7));ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=7))
    ax.grid(alpha=.2)
    for ext in ('png','svg'):fig.savefig(out/f'error_vs_training_loss.{ext}',dpi=300)
    plt.close(fig);tr.write_csv(out/'empirical_slopes_diagnostic.csv',fits)
    tr.write_json(out/'summary_manifest.json',dict(n_runs=a.expected_seeds,n_observations=len(rows),
        record_every=a.record_every,adam_steps=a.adam_steps,test_grid=[a.eval_nx,a.eval_ny],T=2,
        error='terminal kinetic energy + conformation relative entropy; no time integration',
        statistics='Within-run checkpoints are correlated; slopes are descriptive only; no regression lines plotted.'))
    print(f'[merged] {len(rows)} observations, {a.expected_seeds} independent runs -> {out}',flush=True)


def main():
    p=tr.add_args(argparse.ArgumentParser(description=__doc__),'B')
    p.add_argument('--seed-start',type=int,default=100);p.add_argument('--num-seeds',type=int,default=3)
    p.add_argument('--record-every',type=int,default=2000)
    p.add_argument('--expected-seeds',type=int,default=3);p.add_argument('--merge-seed-start',type=int,default=100)
    p.add_argument('--merge-only',action='store_true');p.add_argument('--no-merge',action='store_true',help='Use for separate parallel seed jobs')
    a=p.parse_args();c=tr.config(a,a.seed_start)
    if min(a.record_every,a.num_seeds,a.expected_seeds)<1 or a.adam_steps%a.record_every:
        raise ValueError('Positive counts required; Adam steps must be divisible by record interval')
    if a.check_only:core.verify_exact_solution(c);return
    if a.merge_only:merge(a);return
    for seed in range(a.seed_start,a.seed_start+a.num_seeds):
        tr.train(a,seed,'B')
        if torch.cuda.is_available():torch.cuda.empty_cache()
    if not a.no_merge:merge(a,strict=False)

if __name__=='__main__':main()
