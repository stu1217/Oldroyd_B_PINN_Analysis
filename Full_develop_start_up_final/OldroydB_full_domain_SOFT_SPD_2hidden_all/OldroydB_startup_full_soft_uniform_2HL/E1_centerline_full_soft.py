# -*- coding: utf-8 -*-
"""E=1 centerline experiment A, fully-developed standard Oldroyd-B, SOFT BCs."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from startup_full_soft_core import Config, configure_cli, train, predict, exact_u

CONFIG=Config(E=1.0,Tmax=8.,hidden=128,depth=2,ny=40,
              time_slices=((0.,0.5,24),(0.5,2.,32),(2.,8.,64)),
              adam_steps=50000,adam_lr=1e-3,lbfgs_steps=20000,lbfgs_lr=.5,
              w1=1.,w2=1.,w3=1.,w4=1.,w5=1.,w6=1.,
              normal_weight=1.,focus_strength=0.,lbfgs_patience=0,outdir='E1_centerline_FULL_SOFT_2HL')

def main():
    c=configure_cli(CONFIG)
    model=train(c)
    out=Path(c.outdir)
    out.mkdir(parents=True,exist_ok=True)
    t=np.linspace(0.,8.,501)
    u,_,_=predict(model,np.zeros_like(t),t)
    reference=exact_u(np.zeros_like(t),t,E=c.E,modes=c.reference_modes,beta=c.beta)
    with (out/'centerline_E1_full_soft_2hl.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['T','U_PINN','U_WatersKing','signed_error','absolute_error'])
        w.writerows(zip(t,u,reference,u-reference,np.abs(u-reference)))
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(t,reference,lw=2,label='Waters–King analytical')
    ax.scatter(t[::8],u[::8],s=14,label='PINN, SOFT BC')
    ax.set(xlabel='Dimensionless time T=t/λ',ylabel='Centerline velocity U(0,T)',
           title='E=1 start-up Poiseuille flow (soft constraints)')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(out/'Fig11_E1_centerline_FULL_SOFT_2HL.png',dpi=220);plt.close(fig)
    metrics={'E':c.E,'centerline_rmse':float(np.sqrt(np.mean((u-reference)**2))),
             'centerline_max_abs':float(np.max(np.abs(u-reference))),
             'U_T8_pred':float(u[-1]),'U_T8_ref':float(reference[-1])}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    print('[RESULT]',metrics)

if __name__=='__main__':main()
