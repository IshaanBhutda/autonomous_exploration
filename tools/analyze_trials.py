#!/usr/bin/env python3
"""
Summarise trials recorded by run_trials.py.

    python3 analyze_trials.py runs/

Coverage is the number of free cells in the map divided by a reference count.
By default the reference is the world's ground-truth free-cell count from
reference_cells.yaml (reference_area.py), the world being taken from the folder
name (runs/<world>_<mode>_s<k>); pass --ref N to override it. Only if neither is
available does it fall back to the median final free-cell count of completed runs.

Outputs in the runs folder:
    results.csv          per-condition statistics
    results_table.tex    rows ready to paste into Table III of the paper
    per_run.csv          one line per run
    coverage.pdf/.png    mean coverage over time with a +/-1 s.d. band
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

THRESHOLDS = (0.5, 0.8, 0.9)
ORDER = ['NF', 'LF', 'EL', 'WS', 'FA', 'WSNE', 'K025', 'K1', 'K2']


def load_runs(root: Path):
    runs = []
    for d in sorted(root.iterdir()):
        status_f, series_f = d / 'status.json', d / 'series.csv'
        if not (d.is_dir() and status_f.exists() and series_f.exists()):
            continue
        status = json.load(open(status_f))
        if status.get('result') not in ('complete', 'timeout') or status.get('t_first_goal') is None:
            continue
        data = np.genfromtxt(series_f, delimiter=',', names=True)
        if data.size < 2:
            continue
        runs.append({'name': d.name, 'condition': d.name.rsplit('_', 1)[0],
                     'status': status, 'series': np.atleast_1d(data)})
    return runs


def first_crossing(t, cov, level):
    idx = np.nonzero(cov >= level)[0]
    return float(t[idx[0]]) if idx.size else None


def mean_sd(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return None, None, 0
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0, int(v.size)


def fmt(m, s):
    return '--' if m is None else f'{m:.1f} $\\pm$ {s:.1f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', nargs='?', default='runs')
    ap.add_argument('--ref', type=float, default=None, help='reference free-cell count')
    args = ap.parse_args()
    root = Path(args.root)

    runs = load_runs(root)
    if not runs:
        raise SystemExit(f'No finished runs found in {root}')

    world = root.resolve().name.split('_')[0]
    ref_file = Path(__file__).resolve().parent / 'reference_cells.yaml'
    truth = {}
    if ref_file.exists():
        import yaml
        truth = yaml.safe_load(open(ref_file)) or {}
    if args.ref:
        ref, src = args.ref, '--ref'
    elif world in truth:
        ref, src = float(truth[world]), f'ground truth for {world} (reference_cells.yaml)'
    else:
        finals = [r['status']['final_free_cells'] for r in runs
                  if r['status']['result'] == 'complete']
        ref = float(np.median(finals)) if finals else \
            float(max(r['status']['final_free_cells'] for r in runs))
        src = 'median of completed runs (WARNING: not ground truth)'
    print(f'Reference free cells: {ref:.0f}  [{src}]')

    per_run = []
    curves = defaultdict(list)
    for r in runs:
        s, st = r['series'], r['status']
        t = s['t'] - st['t_first_goal']
        cov = s['free'] / ref
        keep = t >= 0
        t, cov = t[keep], cov[keep]
        row = {'run': r['name'], 'condition': r['condition'], 'result': st['result'],
               'completion_s': st['completion_s'], 'goals_sent': st['goals_sent'],
               'goals_failed': st['goals_failed'], 'distance_m': st['distance_m'],
               'final_coverage': round(float(st['final_free_cells']) / ref * 100, 1)}
        for lv in THRESHOLDS:
            row[f'T{int(lv*100)}_s'] = first_crossing(t, cov, lv)
        per_run.append(row)
        curves[r['condition']].append((t, cov))

    with open(root / 'per_run.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(per_run[0].keys()))
        w.writeheader()
        w.writerows(per_run)

    conds = [c for c in ORDER if c in curves] + sorted(c for c in curves if c not in ORDER)
    stats = {}
    for c in conds:
        rows = [r for r in per_run if r['condition'] == c]
        done = [r for r in rows if r['result'] == 'complete']
        stats[c] = {
            'runs': len(rows), 'completed': len(done),
            'completion': mean_sd([r['completion_s'] for r in done]),
            **{f'T{int(lv*100)}': mean_sd([r[f'T{int(lv*100)}_s'] for r in rows]) for lv in THRESHOLDS},
            'coverage': mean_sd([r['final_coverage'] for r in rows]),
            'distance': mean_sd([r['distance_m'] for r in rows]),
            'failed': mean_sd([r['goals_failed'] for r in rows]),
        }

    # console + CSV
    keys = ['completion', 'T50', 'T80', 'T90', 'coverage', 'distance', 'failed']
    with open(root / 'results.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['condition', 'runs', 'completed'] + [f'{k}_{x}' for k in keys for x in ('mean', 'sd', 'n')])
        for c in conds:
            st = stats[c]
            w.writerow([c, st['runs'], st['completed']] +
                       [('' if v is None else round(v, 2)) for k in keys for v in st[k]])
    print(f'\n{"cond":6}{"done":>8}{"complete (s)":>18}{"T50":>14}{"T80":>14}{"T90":>14}'
          f'{"cov %":>14}{"dist (m)":>14}{"failed":>12}')
    for c in conds:
        st = stats[c]
        cell = lambda k: '--' if st[k][0] is None else f'{st[k][0]:.1f}±{st[k][1]:.1f}'
        print(f'{c:6}{st["completed"]:>4}/{st["runs"]:<3}{cell("completion"):>18}{cell("T50"):>14}'
              f'{cell("T80"):>14}{cell("T90"):>14}{cell("coverage"):>14}{cell("distance"):>14}'
              f'{cell("failed"):>12}')

    # LaTeX rows for Table III (metrics as rows, conditions as columns)
    labels = [('T50', '$T_{50}$ (s)'), ('T80', '$T_{80}$ (s)'), ('T90', '$T_{90}$ (s)'),
              ('completion', 'Completion (s)'), ('coverage', 'Final coverage (\\%)'),
              ('distance', 'Distance (m)'), ('failed', 'Failed goals')]
    with open(root / 'results_table.tex', 'w') as f:
        f.write('Metric & ' + ' & '.join(conds) + ' \\\\\n\\midrule\n')
        for k, lab in labels:
            f.write(lab + ' & ' + ' & '.join(fmt(*stats[c][k][:2]) for c in conds) + ' \\\\\n')
        f.write('Completed runs & ' + ' & '.join(f'{stats[c]["completed"]}/{stats[c]["runs"]}' for c in conds) + ' \\\\\n')

    # coverage plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('\nmatplotlib not installed: skipping plot (pip install matplotlib)')
        return
    t_max = max(float(t[-1]) for c in curves for t, _ in curves[c])
    grid = np.linspace(0, t_max, 400)
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for c in conds:
        ys = np.array([np.interp(grid, t, cov, right=cov[-1]) for t, cov in curves[c]]) * 100
        m, s = ys.mean(0), ys.std(0)
        ax.plot(grid, m, lw=1.2, label=f'{c} (n={len(ys)})')
        ax.fill_between(grid, m - s, m + s, alpha=0.2)
    ax.set_xlabel('Time since first goal (s, simulated)')
    ax.set_ylabel('Coverage (%)')
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3, lw=0.4)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(root / 'coverage.pdf')
    fig.savefig(root / 'coverage.png', dpi=200)
    print(f'\nWrote results.csv, results_table.tex, per_run.csv, coverage.pdf/png in {root}')


if __name__ == '__main__':
    main()
