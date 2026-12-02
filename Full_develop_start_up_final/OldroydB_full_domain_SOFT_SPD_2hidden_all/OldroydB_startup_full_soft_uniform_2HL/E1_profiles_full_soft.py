# -*- coding: utf-8 -*-
"""E=1 velocity profiles experiment B, SOFT initial/two-wall penalties, no centreline loss."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from startup_full_soft_core import Config, configure_cli, train, predict, exact_u

CONFIG=Config(E=1.,Tmax=15.,hidden=128,depth=2,ny=48,
              time_slices=((0.,0.5,28),(.5,2.,40),(2.,15.,88)),
              adam_steps=50000,adam_lr=1e-3,lbfgs_steps=20000,lbfgs_lr=.5,
              w1=1.,w2=1.,w3=1.,w4=1.,w5=1.,w6=1.,
              normal_weight=1.,focus_strength=0.,lbfgs_patience=0,outdir='E1_profiles_FULL_SOFT_2HL')
TIMES=(.05,.1,1.,3.,5.,15.)

def main():
    c=configure_cli(CONFIG)
    model=train(c)
    out=Path(c.outdir)
    out.mkdir(parents=True,exist_ok=True)
    # Train and evaluate on the FULL channel [-1,1].
    Y=np.linspace(-1,1,401)
    fig,ax=plt.subplots(figsize=(8.5,5.5))
    err=[]
    with (out/'profiles_E1_full_soft_2hl.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['T','Y','U_PINN','U_WatersKing','abs_error'])
        for i,T in enumerate(TIMES):
            pred,_,_=predict(model,Y,np.full_like(Y,T))
            ref=exact_u(Y,np.full_like(Y,T),E=1,modes=c.reference_modes,beta=c.beta)
            w.writerows(zip(np.full_like(Y,T),Y,pred,ref,np.abs(pred-ref)))
            # Duarte Fig.12 displays only the upper half; training uses both halves.
            upper=Y>=0
            ax.plot(ref[upper],Y[upper],lw=1.7,color=f'C{i}',label=f'T={T:g}')
            ax.scatter(pred[upper][::9],Y[upper][::9],color=f'C{i}',s=13)
            err.append({'T':T,'U_rmse':float(np.sqrt(np.mean((pred-ref)**2))),
                        'U_relative_rms':float(np.linalg.norm(pred-ref)/max(np.linalg.norm(ref),1e-14))})
    ax.set(xlabel='Axial velocity U(Y,T)',ylabel='Y=y/h (upper half shown)',
           title='Start-up Poiseuille E=1: analytical lines, soft-PINN points')
    ax.grid(alpha=.2);ax.legend(ncol=3);fig.tight_layout()
    fig.savefig(out/'Fig12_E1_profiles_FULL_SOFT_2HL.png',dpi=220);plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(err,indent=2),encoding='utf8')
    for x in err:print('[RESULT]',x)

if __name__=='__main__':main()
