#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge already-measured proposed/one-network relative-L2 errors and times.

Does not recalculate, fabricate, or backfill missing training runtimes.
"""
import argparse
import csv
from pathlib import Path

FIELDS=('Wi','proposed_u_relL2','plain_u_relL2','proposed_tau_xx_relL2',
        'plain_tau_xx_relL2','proposed_tau_xy_relL2','plain_tau_xy_relL2',
        'proposed_train_s','plain_train_s','plain_to_proposed_time_ratio',
        'proposed_status','plain_status','notes')


def load(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        rs=list(csv.DictReader(f))
    if len({int(r['Wi']) for r in rs})!=len(rs):
        raise ValueError(f'Duplicate Wi values in {path}')
    return {int(r['Wi']):r for r in rs}


def metric(row,key):
    return row.get(key,'') if row else ''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--proposed-table',required=True,help='Existing relative_L2_by_Wi.csv')
    p.add_argument('--plain-table',required=True,help='New plain_pinn_relative_L2_by_Wi.csv')
    p.add_argument('--out',default='reviewer17_proposed_vs_plain.csv')
    a=p.parse_args()
    proposed=load(a.proposed_table); plain=load(a.plain_table)
    rows=[]
    for wi in sorted(set(proposed)|set(plain)):
        one=proposed.get(wi,{}); other=plain.get(wi,{})
        one_time=(one.get('training_seconds_measured','') if str(one.get('training_seconds_complete','')).lower()=='true' else '')
        plain_time=(other.get('training_seconds_measured','') if str(other.get('training_seconds_complete','')).lower()=='true' else '')
        ratio=''
        if one_time and plain_time and float(one_time)>0:
            ratio=float(plain_time)/float(one_time)
        note='Only measured FULL training durations are reported. Same GPU/hardware required for fair time comparison.'
        rows.append(dict(Wi=wi,
            proposed_u_relL2=metric(one,'u_relative_L2'),plain_u_relL2=metric(other,'u_relative_L2'),
            proposed_tau_xx_relL2=metric(one,'tau_xx_relative_L2'),plain_tau_xx_relL2=metric(other,'tau_xx_relative_L2'),
            proposed_tau_xy_relL2=metric(one,'tau_xy_relative_L2'),plain_tau_xy_relL2=metric(other,'tau_xy_relative_L2'),
            proposed_train_s=one_time,plain_train_s=plain_time,
            plain_to_proposed_time_ratio=ratio,
            proposed_status=one.get('status','missing'),plain_status=other.get('status','missing'),notes=note))
    dest=Path(a.out);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
    print(f'[saved] {dest.resolve()}')
    for r in rows:
        print(f"Wi={r['Wi']:>2} proposed u={r['proposed_u_relL2']!s:>15} "
              f"plain u={r['plain_u_relL2']!s:>15} "
              f"plain/proposed time={r['plain_to_proposed_time_ratio']!s:>10}")

if __name__=='__main__':main()
