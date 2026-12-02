#!/usr/bin/env python3
"""Experiment A: final Adam + L-BFGS model vs analytical Couette solution."""
import argparse
import numpy as np
import torch
import couette_core as core
import training as tr


@torch.no_grad()
def output_profiles(model,c,d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    model=model.double().eval();dev=next(model.parameters()).device
    def predict(t,x,y):
        z=torch.as_tensor(np.column_stack((t,x,y)),device=dev,dtype=torch.float64)
        u,p,b=model(z);e=core.exact_fields(z,c)
        return u.cpu().numpy(),b.cpu().numpy(),e['vel'].cpu().numpy(),e['B'].cpu().numpy()
    y=np.linspace(0,1,151);times=[0.,0.5,1.,2.];rows=[]
    fig,ax=plt.subplots(figsize=(6.2,5),layout='constrained')
    for t in times:
        u,b,ue,be=predict(np.full_like(y,t),np.full_like(y,0.5),y)
        line,=ax.plot(ue[:,0],y,label=f't={t:g}')
        ax.scatter(u[::10,0],y[::10],s=22,facecolors='none',edgecolors=line.get_color())
        rows.extend(dict(t=t,x=0.5,y=float(yy),u_exact=float(ee),u_pred=float(pp)) for yy,ee,pp in zip(y,ue[:,0],u[:,0]))
    ax.set(xlabel=r'$u(x=0.5,y,t)$',ylabel='$y$');ax.legend(title='Exact: lines; PINN: symbols');ax.grid(alpha=.2)
    for ext in ('png','svg'):fig.savefig(d/f'velocity_profiles.{ext}',dpi=300)
    plt.close(fig);tr.write_csv(d/'velocity_profiles.csv',rows)
    t=np.linspace(0,2,201);u,b,ue,be=predict(t,np.full_like(t,.5),np.full_like(t,.5));rows=[]
    fig,ax=plt.subplots(figsize=(6.2,5),layout='constrained')
    for j,lab in enumerate([r'$B_{xx}$',r'$B_{xy}$',r'$B_{yy}$']):
        line,=ax.plot(t,be[:,j],label=lab);ax.scatter(t[::10],b[::10,j],s=22,facecolors='none',edgecolors=line.get_color())
    for k,tt in enumerate(t):
        row=dict(t=float(tt),x=.5,y=.5)
        for j,lab in enumerate(('Bxx','Bxy','Byy')):row[lab+'_exact']=float(be[k,j]);row[lab+'_pred']=float(b[k,j])
        rows.append(row)
    ax.set(xlabel='$t$',ylabel='Conformation components');ax.legend(title='Exact: lines; PINN: symbols');ax.grid(alpha=.2)
    for ext in ('png','svg'):fig.savefig(d/f'conformation_evolution.{ext}',dpi=300)
    plt.close(fig);tr.write_csv(d/'conformation_evolution.csv',rows)


def main():
    p=tr.add_args(argparse.ArgumentParser(description=__doc__),'A')
    p.add_argument('--seed',type=int,default=100);p.add_argument('--lbfgs-steps',type=int,default=20000)
    p.add_argument('--lbfgs-lr',type=float,default=.5);p.add_argument('--lbfgs-history',type=int,default=20)
    a=p.parse_args();c=tr.config(a,a.seed)
    if a.lbfgs_steps<1 or a.lbfgs_lr<=0 or a.lbfgs_history<1:raise ValueError('Invalid L-BFGS settings')
    if a.check_only:core.verify_exact_solution(c);return
    model,c,d,_=tr.train(a,a.seed,'A');output_profiles(model,c,d)

if __name__=='__main__':main()
