# -*- coding: utf-8 -*-
"""Plot independently trained E=1,10,100 centerline results + digitized Duarte FVM.

Place this script at the SAME directory level as the four experiment output
folders and duarte_FVM_digitized/. It reads saved CSV files only: no training,
no model checkpoints, and no import of startup_full_soft_core is needed.

Legend: Exact / PINN / FVM (Duarte et al.), with separate color legend for E.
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
CENTERLINE_FILES = {
    1: ROOT/'E1_centerline_FULL_SOFT_2HL'/'centerline_E1_full_soft_2hl.csv',
    10: ROOT/'E10_centerline_FULL_SOFT_2HL'/'centerline_E10_full_soft_2hl.csv',
    100: ROOT/'E100_centerline_FULL_SOFT_2HL'/'centerline_E100_full_soft_2hl.csv',
}
DEFAULT_FVM = ROOT/'duarte_FVM_digitized'/'Fig11_Duarte_FVM_centerline_E1_E10_E100.csv'
COLORS = {1: '#2271B2', 10: '#D55E00', 100: '#009E73'}


def resolve_user_path(value: str) -> Path:
    """Prefer explicit existing relative paths from CWD; otherwise script folder."""
    p = Path(value).expanduser()
    if p.is_absolute() or p.exists():
        return p
    return ROOT/p


def load_csv(path: Path, required: tuple[str, ...]) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing CSV: {path}\nPlace this script beside the experiment folders, '
            'or specify --E1/--E10/--E100/--fvm paths.')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = [k for k in required if k not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f'{path}: missing CSV columns: {missing}; found {reader.fieldnames}')
        return list(reader)


def finite_pairs(rows: list[dict], xkey: str, ykey: str):
    pts = []
    for row in rows:
        x, y = float(row[xkey]), float(row[ykey])
        if np.isfinite(x) and np.isfinite(y):
            pts.append((x, y))
    if not pts:
        raise ValueError(f'CSV contains no finite {xkey}/{ykey} data points.')
    pts = np.asarray(pts, dtype=float)
    return pts[np.argsort(pts[:, 0]), 0], pts[np.argsort(pts[:, 0]), 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--E1', default=str(CENTERLINE_FILES[1]))
    ap.add_argument('--E10', default=str(CENTERLINE_FILES[10]))
    ap.add_argument('--E100', default=str(CENTERLINE_FILES[100]))
    ap.add_argument('--fvm', default=str(DEFAULT_FVM), help='Fig11 digitized Duarte FVM CSV')
    ap.add_argument('--out', default=str(ROOT/'Fig11_Exact_PINN_FVM_E1_E10_E100.png'))
    ap.add_argument('--pdf', default='', help='Optional output PDF path')
    ap.add_argument('--max-pinn-points', type=int, default=90, help='Displayed PINN marker count per E (not data loss)')
    ap.add_argument('--only-clear-fvm', action='store_true', help='Exclude FVM digitization flags containing overlap')
    ap.add_argument('--show-title', action='store_true', help='Add figure title (normally omitted in papers)')
    args = ap.parse_args()
    if args.max_pinn_points < 1:
        ap.error('--max-pinn-points must be positive')

    fvm_rows = load_csv(resolve_user_path(args.fvm), ('E', 'T', 'U0_FVM'))
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    fig.subplots_adjust(left=.065, bottom=.075, right=.985, top=.985)

    for E in (1, 10, 100):
        c = COLORS[E]
        rows = load_csv(resolve_user_path(getattr(args, f'E{E}')),
                        ('T', 'U_PINN', 'U_WatersKing'))
        t_exact, u_exact = finite_pairs(rows, 'T', 'U_WatersKing')
        t_pred, u_pred = finite_pairs(rows, 'T', 'U_PINN')
        ax.plot(t_exact, u_exact, color=c, linewidth=1.75, zorder=2)

        ids = np.unique(np.linspace(0, len(t_pred)-1, min(args.max_pinn_points, len(t_pred)), dtype=int))
        ax.scatter(t_pred[ids], u_pred[ids], s=16, facecolors='white', edgecolors=c,
                   marker='o', linewidths=.85, zorder=3)

        selected = [r for r in fvm_rows if int(float(r['E'])) == E]
        if args.only_clear_fvm:
            selected = [r for r in selected if r.get('digitization_flag', '') in
                        ('clear_marker', 'overlapping_initial_point', 'visible_red_marker')]
        if selected:
            fvm_t, fvm_u = finite_pairs(selected, 'T', 'U0_FVM')
            ax.scatter(fvm_t, fvm_u, marker='x', color=c, s=50, linewidths=1.35,
                       zorder=5)
        else:
            print(f'[WARN] E={E}: no FVM data after filtering')
        print(f'[E={E}] PINN/exact samples={len(rows)}, digitized FVM markers={len(selected)}')

    ax.set_xlim(0, 8)
    ax.set_ylim(bottom=0, top=10.4)
    ax.set_xlabel(r'$t/\lambda$', fontsize=15)
    ax.set_ylabel(r'$u/U_c$', fontsize=15)
    if args.show_title:
        ax.set_title('Start-up Poiseuille flow')
    ax.grid(color='0.8', linestyle=':', linewidth=.6, alpha=.55)
    ax.tick_params(labelsize=10)

    method_handles = [
        Line2D([0], [0], color='0.22', lw=1.9, label='Exact'),
        Line2D([0], [0], linestyle='none', marker='o', markerfacecolor='white',
               markeredgecolor='0.25', markersize=5, label='PINN'),
        Line2D([0], [0], linestyle='none', marker='x', color='0.25',
               markersize=7, markeredgewidth=1.35, label='FVM (Duarte et al.)'),
    ]
    legend_methods = ax.legend(handles=method_handles, loc='upper right',
                               bbox_to_anchor=(0.985, 0.985), frameon=False,
                               fontsize=15, borderaxespad=0)
    ax.add_artist(legend_methods)
    elasticity_handles = [Line2D([0], [0], color=COLORS[E], lw=2, label=f'$E={E}$')
                          for E in (1,10,100)]
    ax.legend(handles=elasticity_handles, loc='upper right',
              bbox_to_anchor=(0.985, .73), title='Elasticity', frameon=False,
              fontsize=15, title_fontsize=15, borderaxespad=0)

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
    print('[NOTE] FVM points are approximate values digitized from Duarte et al. (2008), Fig. 11.')
    print('[NOTE] The original figure has no separable E=100 FVM markers at the first peak; no points were invented.')


if __name__ == '__main__':
    main()
