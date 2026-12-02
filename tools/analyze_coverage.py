#!/usr/bin/env python3
"""
Where is the missing coverage? Per room, from each run's final_map.npz and trajectory.csv
(written by trial_logger.py since 30 Nov; earlier runs have neither and are skipped).

Rooms = connected parts of the ground-truth free space (tools/reference_area.py: reachable
from start 0 with every door open) once every door is closed. A room is named after the
door(s) on its boundary; the part holding start 0 is 'main'. For each room:

  area      m^2 of ground-truth free cells
  mapped    share of them the final SLAM map holds as free (value 0), as in analyze_trials
  entered   whether the robot's trajectory ever went inside

Map alignment (1 Dec, user's decision: report both): SLAM maps drift on long drives (maze), so
the final map is first aligned to the ground truth by a rigid transform (rotation about the
map's centroid + shift, searched within +-8 deg / +-1.5 m, maximising the share of SLAM free
cells on true free space). Per run:
  explored  SLAM free cells / reference cells, NO alignment (can exceed 100 % when a drifted
            map holds corridors twice)
  mapped    coverage of the reference AFTER alignment (used for rooms, available, >= 95 %)
  raw       the same without alignment (the old 'mapped')
  accuracy  share of SLAM free cells on true free space (0.1 m tolerance) after alignment

    python3 analyze_coverage.py runs/doors_dynamic_x/FA_01 [...]
    python3 analyze_coverage.py runs/doors_dynamic_x/*_*        # per-condition summary too
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_worlds as cw          # noqa: E402
import generate_worlds as gen      # noqa: E402
from worlds_lib import door_box    # noqa: E402

try:
    from scipy import ndimage as ndi
except ImportError:                # pragma: no cover
    ndi = None

HALF_CELL = cw.RES / 2             # same rasterisation as reference_area.py


def world_by_name(name):
    return next(w for w in (m() for m in gen.WORLDS) if w['name'] == name)


ALIGN_TOL = 2                      # cells (0.1 m) tolerance for 'on true free space'
ALIGN_SHIFT = 4.0                  # m, +- shift searched
ALIGN_ROT = 15.0                   # deg, +- rotation searched
ALIGN_ROT_STEP = 0.5               # deg


def _rot(pts, th, c):
    co, si = math.cos(th), math.sin(th)
    d = pts - c
    return np.stack([co * d[:, 0] - si * d[:, 1], si * d[:, 0] + co * d[:, 1]], 1) + c


class Aligner:
    """Rigid alignment of a SLAM map (map frame) onto the reference grid (world frame)."""

    def __init__(self, rooms):
        self.g = rooms.grid
        self.ref = rooms.ref
        self.ref_tol = ndi.binary_dilation(rooms.ref, iterations=ALIGN_TOL)

    def _on(self, q, mask):
        r = np.floor((q[..., 1] - self.g.y0) / cw.RES).astype(int)
        c = np.floor((q[..., 0] - self.g.x0) / cw.RES).astype(int)
        ok = (r >= 0) & (r < mask.shape[0]) & (c >= 0) & (c < mask.shape[1])
        out = np.zeros(q.shape[:-1], bool)
        out[ok] = mask[r[ok], c[ok]]
        return out

    def _scores(self, pts, cen, th):
        """Share of pts on ref_tol for EVERY shift within +-ALIGN_SHIFT (one FFT
        cross-correlation): -> (best share, dx, dy) in metres."""
        P = int(round(ALIGN_SHIFT / cw.RES))
        H, W = self.ref.shape[0] + 4 * P, self.ref.shape[1] + 4 * P
        q = _rot(pts, th, cen)
        r = np.floor((q[:, 1] - self.g.y0) / cw.RES).astype(int) + 2 * P
        c = np.floor((q[:, 0] - self.g.x0) / cw.RES).astype(int) + 2 * P
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        S = np.zeros((H, W))
        np.add.at(S, (r[ok], c[ok]), 1.0)
        R = np.zeros((H, W))
        R[2 * P:2 * P + self.ref.shape[0], 2 * P:2 * P + self.ref.shape[1]] = self.ref_tol
        # corr[dy, dx] = sum S(r, c) R(r + dy, c + dx)
        corr = np.fft.irfft2(np.conj(np.fft.rfft2(S)) * np.fft.rfft2(R), s=(H, W))
        corr = np.roll(np.roll(corr, P, 0), P, 1)[:2 * P + 1, :2 * P + 1]   # dy, dx in -P..P
        k = np.unravel_index(int(corr.argmax()), corr.shape)
        return corr[k] / len(pts), (k[1] - P) * cw.RES, (k[0] - P) * cw.RES

    def align(self, grid, info):
        """-> dict(th, tx, ty, cen, accuracy, accuracy_raw); transform q = R(th)(p - cen) + cen + t.
        Rotation searched in ALIGN_ROT_STEP deg steps within +-ALIGN_ROT deg (then 0.1 deg
        around the best), every 0.05 m shift within +-ALIGN_SHIFT m."""
        ox, oy, res, w, h = info
        rr, cc = np.nonzero(grid == 0)
        pts = np.stack([ox + (cc + 0.5) * res, oy + (rr + 0.5) * res], 1)
        if len(pts) < 50:
            return dict(th=0.0, tx=0.0, ty=0.0, cen=np.zeros(2), accuracy=float('nan'),
                        accuracy_raw=float('nan'))
        cen = pts.mean(0)
        best = (-1.0,)
        for th in np.radians(np.arange(-ALIGN_ROT, ALIGN_ROT + 1e-6, ALIGN_ROT_STEP)):
            sc, dx, dy = self._scores(pts, cen, th)
            if sc > best[0]:
                best = (sc, th, dx, dy)
        for th in best[1] + np.radians(np.arange(-ALIGN_ROT_STEP, ALIGN_ROT_STEP + 1e-6, 0.1)):
            sc, dx, dy = self._scores(pts, cen, th)
            if sc > best[0]:
                best = (sc, th, dx, dy)
        # identity stays unless the transform is clearly better (+0.5 points): ties within the
        # 0.1 m tolerance must not move a correct map
        a0 = float(self._on(pts, self.ref_tol).mean())
        T = dict(th=best[1], tx=best[2], ty=best[3], cen=cen)
        a1 = float(self._on(_rot(pts, T['th'], cen) + [T['tx'], T['ty']], self.ref_tol).mean())
        if a1 < a0 + 0.005:
            T, a1 = dict(th=0.0, tx=0.0, ty=0.0, cen=cen), a0
        T.update(accuracy=a1, accuracy_raw=a0)
        return T

    def to_map(self, xy, T):
        """world-frame points -> map frame (inverse transform)."""
        return _rot(np.asarray(xy, float) - [T['tx'], T['ty']], -T['th'], T['cen'])

    def to_world(self, xy, T):
        return _rot(np.asarray(xy, float), T['th'], T['cen']) + [T['tx'], T['ty']]


class Rooms:
    def __init__(self, world):
        self.world = world
        self.grid = g = cw.Grid(world)
        s0 = world['starts'][0]
        start = g.cell(s0[0], s0[1])
        self.ref = cw.flood(cw.occupancy(world, g, 'open', HALF_CELL), start)
        closed = cw.occupancy(world, g, 'closed', HALF_CELL)
        lab, n = ndi.label(self.ref & ~closed)
        # doorway cells (free open, wall closed) belong to the room they lead into: give each
        # to the label of its nearest room cell
        if (self.ref & closed).any():
            _, (ir, ic) = ndi.distance_transform_edt(lab == 0, return_indices=True)
            lab = np.where(self.ref, lab[ir, ic], 0)
        self.lab = lab
        self.names = {}
        main = int(lab[start])
        for k in range(1, n + 1):
            if k == main:
                self.names[k] = 'main'
                continue
            near = []
            for d in world['doors']:
                box = np.zeros_like(self.ref)
                g.fill(box, door_box(d, 'closed'), 0.3)
                if (box & (lab == k)).any():
                    near.append(d['name'])
            self.names[k] = '+'.join(near) or f'room{k}'
        self.cells = {k: int((lab == k).sum()) for k in self.names}

    def label_at(self, x, y):
        r, c = self.grid.cell(x, y)
        if 0 <= r < self.lab.shape[0] and 0 <= c < self.lab.shape[1]:
            return int(self.lab[r, c])
        return 0

    def coverage(self, grid, info, traj, T=None, aligner=None):
        """grid: final SLAM map (h, w), info [ox, oy, res, w, h]; traj: (N, 2) map-frame xy.
        T (from Aligner.align): score the map after that rigid transform (traj too)."""
        ox, oy, res, w, h = info
        g = self.grid
        X, Y = g.X, g.Y
        if T is not None:
            m = aligner.to_map(np.stack([X.ravel(), Y.ravel()], 1), T)
            X, Y = m[:, 0].reshape(X.shape), m[:, 1].reshape(X.shape)
            if len(traj):
                traj = aligner.to_world(traj, T)
        cc = np.floor((X - ox) / res).astype(int)
        rr = np.floor((Y - oy) / res).astype(int)
        inside = (rr >= 0) & (rr < int(h)) & (cc >= 0) & (cc < int(w))
        free = np.zeros(self.ref.shape, bool)
        free[inside] = grid[rr[inside], cc[inside]] == 0
        entered = {self.label_at(x, y) for x, y in traj}
        out = {}
        for k, name in self.names.items():
            m = self.lab == k
            out[name] = dict(area=self.cells[k] * cw.RES ** 2,
                             mapped=float((free & m).sum()) / max(1, self.cells[k]),
                             entered=k in entered)
        out['TOTAL'] = dict(area=float(self.ref.sum()) * cw.RES ** 2,
                            mapped=float((free & self.ref).sum()) / max(1, int(self.ref.sum())),
                            entered=True)
        return out


DOOR_EVENTS = ('start opening', 'open', 'start closing', 'closed')


def door_open_intervals(events, name, t_end):
    """[(t0, t1)] while door `name` was fully open, from dynamics_events.csv rows. A door with
    no events never moved: open the whole run (as WorldTruth assumes)."""
    evs = sorted((float(r['t']), r['event']) for r in events
                 if r['entity'] == name and r['event'] in DOOR_EVENTS)
    if not evs:
        return [(0.0, t_end)]
    out, t_open = [], (0.0 if evs[0][1] in ('start closing', 'closed') else None)
    for t, ev in evs:
        if ev == 'open':
            t_open = t
        elif ev == 'start closing' and t_open is not None:
            out.append((t_open, t))
            t_open = None
    if t_open is not None:
        out.append((t_open, t_end))
    return out


def available_rooms(rooms, events, traj_t, radius=8.0):
    """Room names the robot could have entered: 'main' always; a door room if one of its doors
    was open at some moment while the robot was within `radius` m of that door.
    traj_t: (N, 3) t, x, y."""
    t_end = float(traj_t[:, 0].max()) if len(traj_t) else 0.0
    ok = {}
    for d in rooms.world['doors']:
        cx, cy = d['closed'][0], d['closed'][1]
        near = np.hypot(traj_t[:, 1] - cx, traj_t[:, 2] - cy) <= radius
        ok[d['name']] = any(((traj_t[:, 0] >= t0) & (traj_t[:, 0] <= t1) & near).any()
                            for t0, t1 in door_open_intervals(events, d['name'], t_end))
    return {n for n in rooms.names.values()
            if n == 'main' or any(ok.get(part, False) for part in n.split('+'))}


def coverage_at(series, t_first, times, ref_cells):
    """Free cells / reference cells at `times` s after the first goal (last value carried
    forward when the run ended earlier), from series.csv rows."""
    pts = [(float(r['t']), int(r['free'])) for r in series]
    out = []
    for T in times:
        before = [f for t, f in pts if t <= t_first + T]
        out.append(before[-1] / ref_cells if before else 0.0)
    return out


def loop_length(decisions, radius=0.3):
    """Longest run of consecutive dispatches to (nearly) the same frontier point."""
    best = cur = 0
    prev = None
    for r in decisions:
        if r.get('event') != 'dispatch':
            continue
        try:
            p = (float(r['x']), float(r['y']))
        except ValueError:
            continue
        cur = cur + 1 if prev is not None and math.hypot(p[0] - prev[0], p[1] - prev[1]) \
            < radius else 1
        best, prev = max(best, cur), p
    return best


def load_run(run):
    m = run / 'final_map.npz'
    if not m.exists():
        return None
    z = np.load(m)
    traj = []
    tp = run / 'trajectory.csv'
    if tp.exists():
        with open(tp) as f:
            traj = [(float(r['t']), float(r['x']), float(r['y'])) for r in csv.DictReader(f)]
    return z['grid'], z['info'], np.array(traj).reshape(-1, 3)


def read_csv(path):
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


TIMES = (300, 600, 900)
LOOP_MIN = 10              # same goal dispatched this many times in a row = a loop run
TARGET = 0.95              # share of the AVAILABLE area


def analyse_run(r, rooms, ref_cells, aligner=None):
    data = load_run(r)
    if data is None:
        return None
    grid, info, traj_t = data
    aligner = aligner or Aligner(rooms)
    T = aligner.align(grid, info)
    raw = rooms.coverage(grid, info, traj_t[:, 1:])['TOTAL']['mapped']
    cov = rooms.coverage(grid, info, traj_t[:, 1:], T, aligner)
    if len(traj_t):
        traj_t = np.column_stack([traj_t[:, 0], aligner.to_world(traj_t[:, 1:], T)])
    events = read_csv(r / 'dynamics_events.csv')
    avail = available_rooms(rooms, events, traj_t)
    cells = {n: rooms.cells[k] for k, n in rooms.names.items()}
    a_cells = sum(cells[n] for n in avail)
    a_mapped = sum(cov[n]['mapped'] * cells[n] for n in avail) / max(1, a_cells)
    status = json.load(open(r / 'status.json')) if (r / 'status.json').exists() else {}
    series = read_csv(r / 'series.csv')
    t_first = status.get('t_first_goal') or 0.0
    return dict(explored=float((grid == 0).sum()) / max(1, int(rooms.ref.sum())), raw=raw,
                accuracy=T['accuracy'], accuracy_raw=T['accuracy_raw'],
                align=(math.degrees(T['th']), T['tx'], T['ty']),
                cov=cov, available=avail, entered={n for n in avail if cov[n]['entered']},
                entered_any={n for n in cov if n != 'TOTAL' and cov[n]['entered']},
                avail_mapped=a_mapped, at=coverage_at(series, t_first, TIMES, ref_cells),
                result=status.get('result'), failed=nav_failed(status),
                unobs=status.get('failure_causes', {}).get('unobservable', 0) if status else None,
                loop=loop_length(read_csv(r / 'decisions.csv')))


def nav_failed(status):
    """Failed goals WITHOUT 'unobservable' (FA: region reached twice, frontier persists: not a
    navigation failure, reported separately since v4). Works for runs before the
    goals_failed_nav field too."""
    if not status or status.get('goals_failed') is None:
        return None
    return status['goals_failed'] - status.get('failure_causes', {}).get('unobservable', 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--rooms', action='store_true', help='print the per-room table per run')
    args = ap.parse_args()
    import yaml
    ref = yaml.safe_load(open(Path(__file__).resolve().parent / 'reference_cells.yaml'))
    rooms_cache, align_cache, per_cond = {}, {}, defaultdict(list)
    for r in map(Path, args.runs):
        world = r.resolve().parent.name.split('_')[0]
        if world not in rooms_cache:
            rooms_cache[world] = Rooms(world_by_name(world))
            align_cache[world] = Aligner(rooms_cache[world])
        res = analyse_run(r, rooms_cache[world], ref[world], align_cache[world])
        if res is None:
            print(f'{r}: no final_map.npz (run before 30 Nov?), skipped')
            continue
        per_cond[(r.resolve().parent.name, r.name.rsplit('_', 1)[0])].append(res)
        cov = res['cov']
        print(f"{r}: {res['result']}, explored {res['explored'] * 100:.1f} %, mapped (aligned) "
              f"{cov['TOTAL']['mapped'] * 100:.1f} % of all (raw {res['raw'] * 100:.1f}), "
              f"accuracy {res['accuracy'] * 100:.1f} % (raw {res['accuracy_raw'] * 100:.1f}; "
              "align {:.1f} deg {:+.2f} {:+.2f} m), ".format(*res['align'])
              + f"{res['avail_mapped'] * 100:.1f} % of available; rooms entered "
              f"{len(res['entered'])}/{len(res['available'])} available "
              f"({', '.join(sorted(res['available']))}); cov@{'/'.join(map(str, TIMES))} s "
              + '/'.join(f'{c * 100:.0f}' for c in res['at'])
              + f" %; failed {res['failed']} (+{res['unobs']} unobservable); longest repeat "
              f"{res['loop']}")
        if args.rooms:
            for name, v in cov.items():
                tag = '' if name == 'TOTAL' else (
                    f"  {'entered' if v['entered'] else '-':8}"
                    f"{'available' if name in res['available'] else 'not available'}")
                print(f"  {name:16} {v['area']:6.1f} m^2  mapped {v['mapped'] * 100:5.1f} %"
                      + tag)
    if not per_cond:
        return
    print(f'\nper condition (coverage = free cells / reference, at s after the first goal; '
          f'target = {TARGET * 100:.0f} % of the available rooms\' area; loop = one goal '
          f'dispatched >= {LOOP_MIN} times in a row):')
    w = max(len(f'{f} {c}') for f, c in per_cond) + 1
    hdr = (f"  {'folder condition':{w}} {'n':>3}  " + '  '.join(f'cov@{T:<4}' for T in TIMES)
           + "  explored  final  (raw)  accuracy  (raw)  >=95%avail  (>=90%)  entered/avail  failed med (sum)  unobs (sum)  loops")
    print(hdr)
    for (folder, cond), rs in sorted(per_cond.items()):
        at = np.array([x['at'] for x in rs]) * 100
        fin = [x['cov']['TOTAL']['mapped'] * 100 for x in rs]
        med = lambda k: np.median([x[k] * 100 for x in rs])
        fails = [x['failed'] for x in rs if x['failed'] is not None]
        unobs = [x['unobs'] for x in rs if x['unobs'] is not None]
        print(f"  {folder + ' ' + cond:{w}} {len(rs):3d}  "
              + '  '.join(f'{np.median(at[:, j]):7.1f} ' for j in range(len(TIMES)))
              + f"  {med('explored'):8.1f}  {np.median(fin):5.1f}  ({med('raw'):4.1f})"
              + f"  {med('accuracy'):8.1f}  ({med('accuracy_raw'):4.1f})"
              + f"  {sum(x['avail_mapped'] >= TARGET for x in rs):5d}/{len(rs):<3d}"
              + f"  ({sum(x['avail_mapped'] >= 0.90 for x in rs):2d}/{len(rs):<2d})"
              + f"  {sum(len(x['entered']) for x in rs):6d}/"
              + f"{sum(len(x['available']) for x in rs):<6d}"
              + f"  {np.median(fails) if fails else float('nan'):6.1f} ({sum(fails):4d})"
              + f"  {np.median(unobs) if unobs else float('nan'):5.1f} ({sum(unobs):4d})"
              + f"  {sum(x['loop'] >= LOOP_MIN for x in rs):3d}/{len(rs)}")
    print('  (medians over runs; explored = SLAM free cells / reference, no alignment; final = '
          'coverage after rigid alignment to ground truth, raw = without; accuracy = share of '
          'SLAM free cells on true free space (0.1 m tol.) after alignment; ">=95%avail" and '
          '"loops" count runs; entered/avail sums rooms over runs, main included; failed = failed '
          'goals WITHOUT unobservable, which is shown separately)')


if __name__ == '__main__':
    if ndi is None:
        sys.exit('needs scipy')
    main()
