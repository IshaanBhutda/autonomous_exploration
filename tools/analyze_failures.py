#!/usr/bin/env python3
"""
How accurate is the failure classifier? Checks every classified navigation failure against
the world's ground truth.

    python3 analyze_failures.py runs/doors_dynamic_s0 [more run folders ...] [--window 10]

Needs failure rows with the robot pose (decisions.csv detail 'robot=(x;y)', logged since
29 Nov 2026 in every mode) and dynamics_poses.csv (true door states and people positions).

Ground truth for a failure at time t, robot R, target G (first rule that applies):

  geometric         G is unreachable from R in the true world geometry with every door open,
                    at the robot's radius (0.18 m, as check_worlds.py)
  dynamic_passage   reachable with all doors open, but not with the doors as they really were
                    at some moment in [t - window, t] (opening / closing counts as closed)
  dynamic_obstacle  a person came within (person half-diagonal + robot radius) of the robot's
                    true shortest path, within its first `ahead` metres, in [t - window, t]
  controller        none of the above: the way was physically clear

The window matters because a failure is declared only after the goal times out or stalls; the
person or door that caused it may have moved by then. Results are given for window 0 (state
at the moment of failure only) and the chosen window.

'unobservable' failures are not navigation failures (the target was reached but never seen) and
are listed separately. Rows from before 29 Nov have no robot pose and are skipped.

Outputs (in the first run folder): failures_labelled.csv, failures_confusion.csv.
"""
import argparse
import csv
import math
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_worlds as cw          # noqa: E402
import generate_worlds as gen      # noqa: E402

try:
    from scipy import ndimage as ndi
except ImportError:                # pragma: no cover
    ndi = None

CAUSES = ['geometric', 'dynamic_passage', 'dynamic_obstacle', 'controller']
R_ROBOT = cw.R_MIN                 # 0.18 m
SEARCH = 0.35                      # m: nearest free cell to robot / goal, as failure_aware.py
POSE_RE = re.compile(r'robot=\(([-\d.]+);([-\d.]+)\)')
SCEN = Path(__file__).resolve().parents[1] / 'scenarios'


class WorldTruth:
    """Rasterised world with cached reachability per combination of door states."""

    def __init__(self, name):
        self.world = next(w for w in (m() for m in gen.WORLDS) if w['name'] == name)
        self.grid = cw.Grid(self.world)
        self.doors = [d['name'] for d in self.world['doors']]
        self._labels = {}
        sc = yaml.safe_load(open(SCEN / f'{name}.yaml'))
        self.half_diag = {o['name']: math.hypot(o['len'], o['th']) / 2
                          for o in sc.get('obstacles', [])}

    def occ(self, states):
        key = tuple(states.get(n, 'open') for n in self.doors)
        if key not in self._labels:
            occ = cw.occupancy(self.world, self.grid, dict(zip(self.doors, key)), R_ROBOT)
            free = ~occ
            if ndi is not None:
                lab, _ = ndi.label(free)
            else:                                  # slow fallback
                lab = np.zeros(free.shape, int)
                k = 0
                for r, c in zip(*np.nonzero(free)):
                    if not lab[r, c]:
                        k += 1
                        lab[cw.flood(occ, (r, c))] = k
            self._labels[key] = (occ, lab)
        return self._labels[key]

    def near_free(self, occ, x, y):
        """Nearest free cell within SEARCH of (x, y), or None."""
        r0, c0 = self.grid.cell(x, y)
        k = int(math.ceil(SEARCH / cw.RES))
        best, bd = None, None
        for dr in range(-k, k + 1):
            for dc in range(-k, k + 1):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < occ.shape[0] and 0 <= c < occ.shape[1] and not occ[r, c]:
                    d = dr * dr + dc * dc
                    if d <= k * k and (bd is None or d < bd):
                        best, bd = (r, c), d
        return best

    def reachable(self, states, robot, goal):
        occ, lab = self.occ(states)
        s, g = self.near_free(occ, *robot), self.near_free(occ, *goal)
        return s is not None and g is not None and lab[s] == lab[g] and lab[s] != 0

    def path(self, states, robot, goal):
        """Shortest 8-connected path (list of world points), or None."""
        occ, _ = self.occ(states)
        s, g = self.near_free(occ, *robot), self.near_free(occ, *goal)
        if s is None or g is None:
            return None
        prev = {s: None}
        q = deque([s])
        H, W = occ.shape
        while q:
            cur = q.popleft()
            if cur == g:
                break
            r, c = cur
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    n = (r + dr, c + dc)
                    if (dr or dc) and 0 <= n[0] < H and 0 <= n[1] < W and not occ[n] \
                            and n not in prev:
                        prev[n] = cur
                        q.append(n)
        if g not in prev:
            return None
        out, cur = [], g
        while cur is not None:
            r, c = cur
            out.append((self.grid.x0 + (c + 0.5) * cw.RES, self.grid.y0 + (r + 0.5) * cw.RES))
            cur = prev[cur]
        return out[::-1]


def load_poses(run):
    f = run / 'dynamics_poses.csv'
    by = defaultdict(list)
    if f.exists():
        for row in csv.DictReader(open(f)):
            by[row['entity']].append((float(row['t']), float(row['x']), float(row['y']),
                                      row['state']))
    return {k: sorted(v) for k, v in by.items()}


def samples(track, t0, t1):
    """Pose samples in [t0, t1], plus the last one before t0 (the state then)."""
    ts = [s[0] for s in track]
    i = int(np.searchsorted(ts, t0, side='right')) - 1
    j = int(np.searchsorted(ts, t1, side='right'))
    return track[max(i, 0):max(j, 1)]


def truth(wt, poses, t, robot, goal, window, ahead):
    if not wt.reachable({}, robot, goal):
        return 'geometric'
    door_tracks = {n: poses.get(n, []) for n in wt.doors}
    times = sorted({s[0] for n in wt.doors for s in samples(door_tracks[n], t - window, t)}
                   | {t - window, t})           # t - window: the state the window starts in
    times = [x for x in times if t - window <= x <= t] or [t]
    combos = set()
    for x in times:
        st = {}
        for n in wt.doors:
            ss = samples(door_tracks[n], x, x)
            st[n] = 'open' if ss and ss[-1][3] == 'open' else ('closed' if ss else 'open')
        combos.add(tuple(sorted(st.items())))
    for combo in combos:
        if not wt.reachable(dict(combo), robot, goal):
            return 'dynamic_passage'
    path = wt.path({}, robot, goal)
    if path:
        pts, run_len = [path[0]], 0.0
        for a, b in zip(path, path[1:]):
            run_len += math.hypot(b[0] - a[0], b[1] - a[1])
            if run_len > ahead:
                break
            pts.append(b)
        P = np.array(pts)
        for name, hd in wt.half_diag.items():
            band = hd + R_ROBOT
            for _, px, py, _ in samples(poses.get(name, []), t - window, t):
                if np.min(np.hypot(P[:, 0] - px, P[:, 1] - py)) <= band:
                    return 'dynamic_obstacle'
    return 'controller'


def failures(run):
    out = []
    f = run / 'decisions.csv'
    if not f.exists():
        return out
    for row in csv.DictReader(open(f)):
        if row['event'] != 'failure':
            continue
        m = POSE_RE.search(row.get('detail') or '')
        out.append(dict(t=float(row['t']), pred=row['kind'], goal=(float(row['x']), float(row['y'])),
                        robot=(float(m.group(1)), float(m.group(2))) if m else None))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folders', nargs='+', help='run folders (runs/<world>_..., or one run)')
    ap.add_argument('--window', type=float, default=10.0, help='s before the failure (default 10)')
    ap.add_argument('--ahead', type=float, default=3.0, help='m of path checked for people')
    args = ap.parse_args()

    runs = []
    for f in map(Path, args.folders):
        runs += [f] if (f / 'decisions.csv').exists() else sorted(
            d for d in f.iterdir() if (d / 'decisions.csv').exists())
    worlds = {}
    rows, skipped, unobs = [], 0, Counter()
    for run in runs:
        world = run.resolve().parent.name.split('_')[0]
        wt = worlds.setdefault(world, WorldTruth(world))
        poses = load_poses(run)
        cond = run.name.rsplit('_', 1)[0]
        for fl in failures(run):
            if fl['pred'] == 'unobservable':
                unobs[cond] += 1
                continue
            if fl['robot'] is None or not poses:
                skipped += 1
                continue
            t0 = truth(wt, poses, fl['t'], fl['robot'], fl['goal'], 0.0, args.ahead)
            tw = truth(wt, poses, fl['t'], fl['robot'], fl['goal'], args.window, args.ahead)
            rows.append(dict(run=f'{run.parent.name}/{run.name}', condition=cond, t=fl['t'],
                             robot_x=fl['robot'][0], robot_y=fl['robot'][1],
                             goal_x=fl['goal'][0], goal_y=fl['goal'][1], predicted=fl['pred'],
                             truth_now=t0, truth_window=tw))

    print(f'{len(runs)} runs, {len(rows)} failures with robot pose, {skipped} without '
          f'(logged before 29 Nov), unobservable (not scored): {dict(unobs)}')
    if not rows:
        return
    out = Path(args.folders[0])
    out = out if out.is_dir() and not (out / 'decisions.csv').exists() else out.parent
    with open(out / 'failures_labelled.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def report(key, label):
        labels = CAUSES + sorted({r['predicted'] for r in rows} - set(CAUSES))
        cm = Counter((r[key], r['predicted']) for r in rows)
        n = len(rows)
        acc = sum(cm[(c, c)] for c in CAUSES) / n
        print(f'\n== truth = {label}   accuracy {acc * 100:.0f} % ({n} failures)')
        print('truth \\ predicted'.ljust(20) + ''.join(f'{c[:12]:>13}' for c in labels) + '   recall')
        for tc in CAUSES:
            tot = sum(cm[(tc, p)] for p in labels)
            rec = f'{cm[(tc, tc)] / tot * 100:5.0f} %' if tot else '    --'
            print(tc.ljust(20) + ''.join(f'{cm[(tc, p)]:>13}' for p in labels) + f'   {rec}')
        prec = []
        for pc in CAUSES:
            tot = sum(cm[(t, pc)] for t in CAUSES)
            prec.append(f'{cm[(pc, pc)] / tot * 100:.0f} %' if tot else '--')
        print('precision'.ljust(20) + ''.join(f'{p:>13}' for p in prec))
        return cm, labels

    cm0, labels = report('truth_now', 'state at the moment of failure')
    cmw, _ = report('truth_window', f'anything in the last {args.window:.0f} s')
    with open(out / 'failures_confusion.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['truth_definition', 'truth'] + labels)
        for name, cm in (('now', cm0), (f'window_{args.window:.0f}s', cmw)):
            for tc in CAUSES:
                w.writerow([name, tc] + [cm[(tc, p)] for p in labels])
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r['condition']].append(r['predicted'] == r['truth_window'])
    print('\naccuracy per condition (window truth): ' +
          ', '.join(f'{c} {sum(v) / len(v) * 100:.0f} % (n={len(v)})' for c, v in sorted(by_cond.items())))
    print(f'\nWrote failures_labelled.csv, failures_confusion.csv in {out}')


if __name__ == '__main__':
    main()
