# -*- coding: utf-8 -*-
"""Plot E=1 velocity profiles at T=0.05,0.1,1,3,5,15 + digitized Duarte FVM.

Plot directly from saved CSV: no network training or checkpoint loading.
By default show upper half Y>=0 to match Duarte et al. (2008), Fig. 12.
Optional --full-channel shows Y in [-1,1] and mirrors FVM markers about Y=0.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
DEFAULT_PINN = ROOT/'E1_profiles_FULL_SOFT_2HL'/'profiles_E1_full_soft_2hl.csv'
DEFAULT_FVM = ROOT/'duarte_FVM_digitized'/'Fig12_Duarte_FVM_velocity_profiles.csv'
TIMES = (0.05, 0.1, 1.0, 3.0, 5.0, 15.0)
COLORS = ('#2271B2', '#D55E00', '#009E73', '#CC79A7', '#7A52A1', '#7B6B46')


def resolve_user_path(value: str) -> Path:
    p = Path(value).expanduser()
    if p.is_absolute() or p.exists():
        return p
    return ROOT/p


def load_csv(path: Path, required: tuple[str, ...]) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing CSV: {path}\nExpected completed training output. '
            'Move plotting script beside the result folders or pass --pinn/--fvm.')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = [x for x in required if x not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f'{path}: missing columns {missing}; found {reader.fieldnames}')
        return list(reader)


def rows_for_time(rows: list[dict], time_key: str, target: float) -> list[dict]:
    return [r for r in rows if np.isclose(float(r[time_key]), target, atol=1e-7, rtol=1e-7)]


def xy(rows: list[dict], x_key: str, y_key: str):
    a = np.asarray([(float(r[x_key]), float(r[y_key])) for r in rows], dtype=float)
    a = a[np.isfinite(a).all(axis=1)]
    if len(a) == 0:
        raise ValueError(f'No finite values in {x_key}, {y_key}')
    return a[:, 0], a[:, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pinn', default=str(DEFAULT_PINN), help='profiles_E1_full_soft_2hl.csv from completed training')
    ap.add_argument('--fvm', default=str(DEFAULT_FVM), help='Digitized Duarte Fig12 CSV')
    ap.add_argument('--out', default=str(ROOT/'Fig12_E1_Exact_PINN_FVM_profiles.png'))
    ap.add_argument('--pdf', default='', help='Optional output PDF path')
    ap.add_argument('--max-pinn-points', type=int, default=27, help='Displayed PINN circles per time')
    ap.add_argument('--full-channel', action='store_true', help='Show Y in [-1,1] with mirrored FVM dots')
    ap.add_argument('--only-clear-fvm', action='store_true', help='Only include unambiguous visible red FVM markers')
    ap.add_argument('--show-title', action='store_true', help='Add figure title')
    args = ap.parse_args()
    if args.max_pinn_points < 1:
        ap.error('--max-pinn-points must be positive')

    pinn_rows = load_csv(resolve_user_path(args.pinn), ('T', 'Y', 'U_PINN', 'U_WatersKing'))
    fvm_rows = load_csv(resolve_user_path(args.fvm), ('time_T', 'Y', 'U_FVM'))

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    fig.subplots_adjust(left=.075, bottom=.075, right=.985, top=.985)
    for t, color in zip(TIMES, COLORS):
        pred = rows_for_time(pinn_rows, 'T', t)
        if not pred:
            raise ValueError(f'PINN results missing T={t:g}. Check profiles CSV; available T values: '
                             f'{sorted({float(r["T"]) for r in pinn_rows})}')
        if not args.full_channel:
            pred = [r for r in pred if float(r['Y']) >= -1e-9]
        pred.sort(key=lambda r: float(r['Y']))
        Y = np.asarray([float(r['Y']) for r in pred])
        Up = np.asarray([float(r['U_PINN']) for r in pred])
        Ue = np.asarray([float(r['U_WatersKing']) for r in pred])
        ax.plot(Ue, Y, color=color, lw=1.8, zorder=2)
        idx = np.unique(np.linspace(0, len(Y)-1,
                                    min(args.max_pinn_points, len(Y)), dtype=int))
        ax.scatter(Up[idx], Y[idx], marker='o', s=18, facecolors='white',
                   edgecolors=color, linewidths=.9, zorder=3)

        ref = rows_for_time(fvm_rows, 'time_T', t)
        if args.only_clear_fvm:
            ref = [r for r in ref if r.get('digitization_flag', '') == 'visible_red_marker']
        if ref:
            uf, yf = xy(ref, 'U_FVM', 'Y')
            ax.scatter(uf, yf, marker='x', color=color, s=42,
                       linewidths=1.25, zorder=5)
            if args.full_channel:
                ax.scatter(uf, -yf, marker='x', color=color, s=42,
                           linewidths=1.25, zorder=5)
        else:
            print(f'[WARN] T={t:g}: no Duarte FVM points after filtering')
        print(f'[T={t:g}] PINN/exact={len(pred)}; digitized FVM upper-half markers={len(ref)}')

    ax.set_xlabel(r'$u/U_c$', fontsize=15)
    ax.set_ylabel(r'y/h', fontsize=15)
    ax.set_xlim(left=-.045)
    if args.full_channel:
        ax.set_ylim(-1.02,1.02)
    else:
        ax.set_ylim(0, 1.02)
    if args.show_title:
        ax.set_title(r'Start-up Poiseuille flow, $E=1$, $\beta=1/9$')
    ax.grid(color='0.8', linestyle=':', linewidth=.6, alpha=.55)
    ax.tick_params(labelsize=10)

    method_handles = [
        Line2D([0], [0], color='0.2', lw=1.9, label='Exact'),
        Line2D([0], [0], linestyle='none', marker='o', markerfacecolor='white',
               markeredgecolor='0.25', markersize=5.5, label='PINN'),
        Line2D([0], [0], linestyle='none', marker='x', color='0.25', markersize=7,
               markeredgewidth=1.35, label='FVM (Duarte et al.)'),
    ]
    legend_methods = ax.legend(handles=method_handles, loc='upper right',
                               bbox_to_anchor=(0.985, 0.985), borderaxespad=0,
                               frameon=False, fontsize=15)
    ax.add_artist(legend_methods)
    time_handles = [Line2D([0], [0], color=color, lw=2, label=f'$T={t:g}$')
                    for t, color in zip(TIMES, COLORS)]
    ax.legend(handles=time_handles, loc='upper right', bbox_to_anchor=(0.985,.73),
              title='Time', title_fontsize=15, frameon=False, fontsize=15, borderaxespad=0)

    out = resolve_user_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.02, facecolor='white')
    print(f'[SAVED] {out.resolve()}')
    if args.pdf:
        pdf = resolve_user_path(args.pdf)
        pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf, bbox_inches='tight', pad_inches=0.02, facecolor='white')
        print(f'[SAVED] {pdf.resolve()}')
    plt.close(fig)
    print('[NOTE] The FVM markers were digitized from Duarte et al. (2008), Fig. 12, not downloaded original data.')
    print('[NOTE] T=5 and T=15 partly overlap in the source plot; ambiguous digitization flags are retained by default.')


if __name__ == '__main__':
    main()
