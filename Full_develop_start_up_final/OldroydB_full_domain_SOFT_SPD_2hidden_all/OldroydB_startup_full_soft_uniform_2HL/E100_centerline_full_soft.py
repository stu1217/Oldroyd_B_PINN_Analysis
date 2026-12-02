# -*- coding: utf-8 -*-
"""E=100 centerline with NO hard initial/boundary/symmetry transformations."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from startup_full_soft_core import Config,configure_cli,train,predict,exact_u

CONFIG=Config(E=100.,Tmax=8.,hidden=128,depth=2,ny=56,
              time_slices=((0.,.002,20),(.002,.015,28),(.015,.1,64),(.1,.35,64),(.35,1.5,40),(1.5,8.,24)),
              adam_steps=50000,adam_lr=1e-3,lbfgs_steps=20000,lbfgs_lr=.5,
              w1=1.,w2=1.,w3=1.,w4=1.,w5=1.,w6=1.,
              normal_weight=1.,focus_strength=0.,lbfgs_patience=0,outdir='E100_centerline_FULL_SOFT_2HL')

def main():
    c=configure_cli(CONFIG);model=train(c);out=Path(c.outdir)
    out.mkdir(parents=True,exist_ok=True)
    T=np.unique(np.r_[np.linspace(0,.25,601),np.linspace(.25,1,301),np.linspace(1.,8.,351)])
    U,_,_=predict(model,np.zeros_like(T),T)
    ref=exact_u(np.zeros_like(T),T,E=c.E,modes=c.reference_modes,beta=c.beta)
    with (out/'centerline_E100_full_soft_2hl.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['T','U_PINN','U_WatersKing','signed_error','absolute_error'])
        w.writerows(zip(T,U,ref,U-ref,np.abs(U-ref)))
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(T,ref,lw=2,label='Waters–King analytical')
    ax.scatter(T[::16],U[::16],s=15,label='PINN, SOFT BC')
    ax.set(xlabel='Dimensionless time T=t/λ',ylabel='Centerline velocity U(0,T)',
           title='E=100 start-up Poiseuille flow (soft constraints)')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(out/'Fig11_E100_centerline_FULL_SOFT_2HL.png',dpi=220);plt.close(fig)
    metrics={'E':c.E,'centerline_rmse':float(np.sqrt(np.mean((U-ref)**2))),
             'centerline_max_abs':float(np.max(np.abs(U-ref))),
             'U_T8_pred':float(U[-1]),'U_T8_ref':float(ref[-1])}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    print('[RESULT]',metrics)

if __name__=='__main__':main()
