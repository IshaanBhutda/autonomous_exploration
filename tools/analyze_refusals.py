#!/usr/bin/env python3
"""
Why does Nav2's planner refuse goals FA thinks reachable? Reads the dumps FA writes at every
planner refusal (<run>/refusals/rNNN.npz: Nav2 global costmap, SLAM map, FA's view, robot,
goal) and, in every mode, at every failed frontier goal (fNNN.npz: robot = where the goal
started, plus robot_now and the classifier's cause) and, with the true door states from
dynamics_poses.csv, labels each dump:

  start_in_lethal    the robot's own cell is inscribed / lethal in Nav2's costmap (NavFn clears
                     only that one cell, so no plan leaves it); ':stale' if the SLAM-occupied
                     cells within 0.25 m of the robot are free in the true world (old marks of
                     a person or door the robot now stands on)
  start_enclosed     the robot's own cell region in Nav2's costmap is tiny (< 0.5 m^2)
  goal_lethal        no free costmap cell within the planner tolerance (0.5 m) of the goal
  door_closed_true   blocked by a doorway whose door really is closed (Nav2 is right)
  stale_door:<name>  blocked by a doorway whose door is really OPEN: clearing that doorway's
                     cells in Nav2's costmap makes the goal reachable
  other              unreachable in the costmap for some other reason (listed with cells)
  reachable          the costmap (as last published) has a path: timing / planner issue

    python3 analyze_refusals.py runs/doors_dynamic_x/FA_01 [...]

With a local costmap in the dump (since 30 Nov) each row also gets local=...: the controller's
view around the robot. robot_cost = local cost at the robot's cell (>= 99: the controller
thinks it is inside an obstacle); near = distance to the nearest lethal local cell; phantom =
share of lethal local cells within 0.6 m that have no lidar return within 0.1 m (marks the
scan does not support: stale obstacle-layer marks).

With plans in the dump (since 1 Dec): plan=... for the controller's plan
(received_global_plan, else the planner's last 'plan'): length, share of its points on TRUE
walls (door states at that time; > 0 = the plan goes where the robot cannot), share on cells
unknown in the SLAM map, and its age. motion=...: last 20 s of /cmd_vel and /odom: mean
|v| commanded, net displacement, path length, total turning.

With DWB evaluations in the dump (publish_evaluation, since 1 Dec) dwb=...: over the last
20 s, evaluations received (none while the rotation shim turns the robot on its own),
share where DWB's best was a turn on the spot (|v| < 0.05), share with at least one legal
forward trajectory, the critic that most separates the best forward trajectory from the
chosen one (weighted score difference), and forward trajectories rejected per critic.

Per doorway it also prints how its cells looked when the door was truly open: share of cells
lethal in Nav2's costmap, occupied in the SLAM map, occupied in FA's view.
"""
import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_failures as af      # noqa: E402

from scipy import ndimage as ndi   # noqa: E402

LETHAL = 99                        # OccupancyGrid value of inscribed (253) / lethal (254)
TOL = 0.5                          # NavFn tolerance in nav2_params.yaml


def door_cells(door, info, pad=0.15):
    """Costmap cells of a doorway (the door's closed position, widened by pad)."""
    ox, oy, res, w, h = info
    cx, cy, _ = door['closed']
    hx, hy = door['len'] / 2 + 0.0, door['th'] / 2 + pad
    xs = np.arange(cx - hx, cx + hx, res / 2)
    ys = np.arange(cy - hy, cy + hy, res / 2)
    cells = set()
    for x in xs:
        for y in ys:
            r, c = int((y - oy) // res), int((x - ox) // res)
            if 0 <= r < h and 0 <= c < w:
                cells.add((r, c))
    return tuple(np.array(sorted(cells)).T)


def cell(info, x, y):
    ox, oy, res, w, h = info
    return int((y - oy) // res), int((x - ox) // res)


def comp_reach(free, s, goal_rc, k):
    """Labelled free space; is any free cell within k cells of goal in s's component?"""
    lab, _ = ndi.label(free)
    if not (0 <= s[0] < free.shape[0] and 0 <= s[1] < free.shape[1]) or lab[s] == 0:
        return False, lab, 0
    gr, gc = goal_rc
    sub = lab[max(0, gr - k):gr + k + 1, max(0, gc - k):gc + k + 1]
    return bool((sub == lab[s]).any()), lab, int(lab[s])


def local_view(z, radius=0.6):
    """Controller-side summary of a dump (None without a local costmap)."""
    if 'local' not in z.files or z['local'].size == 0 or not np.isfinite(z['local_robot']).all():
        return None
    loc, (ox, oy, res, w, h) = z['local'], z['local_info']
    x, y, yaw = z['local_robot']
    r0, c0 = int((y - oy) // res), int((x - ox) // res)
    out = dict(robot_cost=int(loc[r0, c0]) if 0 <= r0 < h and 0 <= c0 < w else -1)
    rr, cc = np.nonzero(loc >= LETHAL)
    if len(rr) == 0:
        return dict(out, near=np.inf, phantom=0.0)
    px, py = ox + (cc + 0.5) * res, oy + (rr + 0.5) * res
    d = np.hypot(px - x, py - y)
    out['near'] = float(d.min())
    sel = d <= radius
    if 'scan_ranges' in z.files and sel.any():
        a0, da, rmin, rmax = z['scan_angles']
        sx, sy, syaw = z['scan_pose']
        rg = z['scan_ranges']
        ang = syaw + a0 + np.arange(len(rg)) * da
        ok = np.isfinite(rg) & (rg > rmin) & (rg < rmax)
        hx, hy = sx + rg[ok] * np.cos(ang[ok]), sy + rg[ok] * np.sin(ang[ok])
        lx, ly = px[sel], py[sel]
        if len(hx):
            dd = np.hypot(lx[:, None] - hx[None, :], ly[:, None] - hy[None, :]).min(axis=1)
            out['phantom'] = float((dd > 0.1 + res).mean())
        else:
            out['phantom'] = 1.0
    return out


def plan_view(z, wt, states):
    """Does the plan the controller follows cross true walls / unseen cells? None if absent."""
    for topic in ('received_global_plan', 'plan'):
        if f'{topic}_xy' in z.files and len(z[f'{topic}_xy']) \
                and str(z[f'{topic}_frame']) in ('map', ''):
            xy = z[f'{topic}_xy']
            break
    else:
        return None
    walls = cw_occ(wt, states)
    on_wall = []
    for x, y in xy:
        r, c = wt.grid.cell(float(x), float(y))
        on_wall.append(0 <= r < walls.shape[0] and 0 <= c < walls.shape[1] and walls[r, c])
    on_wall = np.array(on_wall, bool)
    unknown = 0.0
    slam, si = z['slam'], z['slam_info']
    if slam.size:
        cc = ((xy[:, 0] - si[0]) // si[2]).astype(int)
        rr = ((xy[:, 1] - si[1]) // si[2]).astype(int)
        ok = (rr >= 0) & (rr < slam.shape[0]) & (cc >= 0) & (cc < slam.shape[1])
        unknown = float((slam[rr[ok], cc[ok]] < 0).mean()) if ok.any() else 0.0
    first = xy[on_wall][0] if on_wall.any() else None
    return dict(topic=topic, length=float(np.hypot(*np.diff(xy, axis=0).T).sum()),
                wall=float(on_wall.mean()), unknown=unknown,
                first_wall=None if first is None else (float(first[0]), float(first[1])),
                age=float(z['t']) - float(z[f'{topic}_t']))


_WALLS = {}


def cw_occ(wt, states):
    """True walls (no robot-radius growth), cached per door-state combination."""
    # a door moving ('opening' / 'closing') blocks the doorway, as in analyze_failures
    key = tuple('open' if states.get(n, 'open') == 'open' else 'closed' for n in wt.doors)
    if key not in _WALLS:
        _WALLS[key] = af.cw.occupancy(wt.world, wt.grid, dict(zip(wt.doors, key)), 0.0)
    return _WALLS[key]


def motion_view(z, window=20.0):
    if 'odom_hist' not in z.files or len(z['odom_hist']) < 2:
        return None
    t = float(z['t'])
    od = z['odom_hist'][z['odom_hist'][:, 0] >= t - window]
    cmd = z['cmd_hist'][z['cmd_hist'][:, 0] >= t - window] if len(z['cmd_hist']) else z['cmd_hist']
    if len(od) < 2:
        return None
    return dict(cmd_v=float(np.abs(cmd[:, 1]).mean()) if len(cmd) else 0.0,
                cmd_w=float(np.abs(cmd[:, 2]).mean()) if len(cmd) else 0.0,
                net=float(np.hypot(od[-1, 1] - od[0, 1], od[-1, 2] - od[0, 2])),
                path=float(np.hypot(*np.diff(od[:, 1:3], axis=0).T).sum()),
                turn=float(np.abs(np.diff(np.unwrap(od[:, 3]))).sum()))


def eval_view(z):
    if 'eval_last' not in z.files:
        return None
    out = dict(last_age=float(z['t']) - float(z['eval_last']), n=0)
    if 'eval_t' not in z.files or len(z['eval_t']) == 0:
        return out
    t = float(z['t'])
    sel = z['eval_t'] >= t - 20.0
    if not sel.any():
        return out
    names = [str(n) for n in z['eval_names']]
    best, fwd = z['eval_best'][sel], z['eval_fwd'][sel]
    out.update(n=int(sel.sum()), spin=float((np.abs(best[:, 0]) < 0.05).mean()),
               fwd_ok=float((z['eval_fwd_legal'][sel] > 0).mean()))
    diff = z['eval_fwd_c'][sel] - z['eval_best_c'][sel]          # > 0: forward is worse
    both = ~np.isnan(diff)
    if both.any():
        mean = np.where(both, diff, 0).sum(axis=0) / np.maximum(both.sum(axis=0), 1)
        k = int(np.argmax(mean))
        out['why'] = (names[k], float(mean[k]))
        out['gap'] = float(np.nanmean(fwd[:, 2] - best[:, 2]))
    ill = z['eval_fwd_illegal'][sel].sum(axis=0)
    out['fwd_illegal'] = {names[i]: int(ill[i]) for i in np.nonzero(ill)[0]}
    return out


def count_stalls(run, min_move=0.3, fresh=5.0):
    """Failed goals from the f-dumps, split: (controller stalls, no-plan stalls, failed goals).
    stall = the robot's net motion over the last 20 s before the failure is < min_move (older
    dumps without odometry history: between sending the goal and its failure). It is a
    controller stall if the controller had a plan younger than `fresh` s (it had somewhere to
    go and did not), a no-plan stall if its plan was older (the planner kept failing: trapped,
    or the robot's own cell lethal). Older dumps without plans count as controller stalls.
    None if the run has no f-dumps."""
    fs = sorted((run / 'refusals').glob('f[0-9]*.npz'))
    if not fs:
        return None
    ctrl = noplan = 0
    for f in fs:
        z = np.load(f, allow_pickle=True)
        mv = motion_view(z)
        if mv is not None:                  # 1 Dec+: net motion in the last 20 s
            stalled = mv['net'] < min_move
        elif 'robot_now' in z.files and np.isfinite(z['robot_now']).all():
            stalled = math.hypot(*(np.asarray(z['robot_now']) - np.asarray(z['robot']))) \
                < min_move                  # older dumps: goal start -> failure
        else:
            stalled = False
        if not stalled:
            continue
        ages = [float(z['t']) - float(z[f'{tp}_t']) for tp in ('received_global_plan', 'plan')
                if f'{tp}_t' in z.files]
        if ages and min(ages) > fresh:
            noplan += 1
        else:
            ctrl += 1
    return ctrl, noplan, len(fs)


def analyse(run, wt, poses):
    out = []
    for f in sorted((run / 'refusals').glob('[rf][0-9]*.npz'), key=lambda p: p.name[1:]):
        z = np.load(f, allow_pickle=True)
        cost, info = z['cost'], z['cost_info']
        if cost.size == 0:
            out.append(dict(file=f.name, t=float(z['t']), label='no_costmap'))
            continue
        t = float(z['t'])
        robot, goal = tuple(z['robot']), tuple(z['goal'])
        states = {}
        for d in wt.world['doors']:
            ss = af.samples(poses.get(d['name'], []), t, t)
            states[d['name']] = ss[-1][3] if ss else 'open'
        free = (cost < LETHAL)                      # unknown (-1) counts as free: allow_unknown
        s = cell(info, *robot)
        # the planner clears the robot's own cell; use the nearest free cell within 0.2 m
        k0 = int(math.ceil(0.2 / info[2]))
        win = free[max(0, s[0] - k0):s[0] + k0 + 1, max(0, s[1] - k0):s[1] + k0 + 1]
        if win.any():
            rr, cc = np.nonzero(win)
            i = int(np.argmin((rr - k0) ** 2 + (cc - k0) ** 2))
            s = (max(0, s[0] - k0) + rr[i], max(0, s[1] - k0) + cc[i])
        g = cell(info, *goal)
        k = int(math.ceil(TOL / info[2]))
        ok, lab, sl = comp_reach(free, s, g, k)
        doors = {d['name']: door_cells(d, info) for d in wt.world['doors']}
        row = dict(file=f.name, t=t, robot=robot, goal=goal, states=states,
                   door_stats={})
        for d in wt.world['doors']:
            dc = doors[d['name']]
            if len(dc) == 0:
                continue
            st = dict(nav2_lethal=float((cost[dc] >= LETHAL).mean()))
            slam, si = z['slam'], z['slam_info']
            if slam.size and np.allclose(si, info):
                st['slam_occ'] = float((slam[dc] >= 65).mean())
            if 'fa_occ' in z.files and np.allclose(z['fa_info'], info):
                st['fa_occ'] = float(z['fa_occ'][dc].mean())
            row['door_stats'][d['name']] = (states[d['name']], st)
        r0 = cell(info, *robot)
        slam = z['slam']
        stale = False
        if slam.size and np.allclose(z['slam_info'], info):
            k1 = int(math.ceil(0.25 / info[2]))
            rr, cc = np.nonzero(slam[max(0, r0[0] - k1):r0[0] + k1 + 1,
                                     max(0, r0[1] - k1):r0[1] + k1 + 1] >= 65)
            pts = [(info[0] + (max(0, r0[1] - k1) + c + 0.5) * info[2],
                    info[1] + (max(0, r0[0] - k1) + r + 0.5) * info[2]) for r, c in zip(rr, cc)]
            true_occ = wt.occ({})[0]
            stale = bool(pts) and not any(true_occ[wt.grid.cell(x, y)] for x, y in pts)
        row['start_stale'] = stale
        gwin = free[max(0, g[0] - k):g[0] + k + 1, max(0, g[1] - k):g[1] + k + 1]
        if cost[r0] >= LETHAL:
            label = 'start_in_lethal' + (':stale' if stale else '')
        elif sl == 0 or (lab == sl).sum() * info[2] ** 2 < 0.5:
            label = 'start_enclosed'
        elif not gwin.any():
            label = 'goal_lethal'
        elif ok:
            label = 'reachable'
        else:
            label = 'other'
            for name, dc in doors.items():
                if len(dc) == 0:
                    continue
                f2 = free.copy()
                f2[dc] = True
                if comp_reach(f2, s, g, k)[0]:
                    label = ('stale_door:' + name if states[name] == 'open'
                             else 'door_closed_true')
                    break
        row['label'] = label
        row['local'] = local_view(z)
        row['plan'] = plan_view(z, wt, states)
        row['motion'] = motion_view(z)
        row['dwb'] = eval_view(z)
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    args = ap.parse_args()
    labels, door_open = Counter(), defaultdict(list)
    for r in map(Path, args.runs):
        world = r.resolve().parent.name.split('_')[0]
        wt = af.WorldTruth(world)
        rows = analyse(r, wt, af.load_poses(r))
        print(f'\n{r}: {len(rows)} dumps (r = planner refusal, f = failed goal)')
        stalls = count_stalls(r)
        if stalls is not None:
            print(f'  failed goals: {stalls[2]}; stalls (net motion < 0.3 m in 20 s): '
                  f'{stalls[0]} with a fresh plan (controller), {stalls[1]} without one '
                  '(planner failing)')
        for row in rows:
            labels[row['label']] += 1
            print(f"  {row['file'][0]} t={row['t']:7.1f} {row['label']:22}"
                  + (f" robot=({row['robot'][0]:.2f},{row['robot'][1]:.2f}) "
                     f"goal=({row['goal'][0]:.2f},{row['goal'][1]:.2f})" if 'robot' in row else '')
                  + (f"  local: robot_cost={row['local']['robot_cost']} "
                     f"near={row['local']['near']:.2f} "
                     f"phantom={row['local'].get('phantom', float('nan')):.2f}"
                     if row.get('local') else ''))
            pv, mv = row.get('plan'), row.get('motion')
            if pv:
                fw = pv['first_wall']
                print(f"      plan({pv['topic'][:8]}): {pv['length']:.1f} m, on true walls "
                      f"{pv['wall'] * 100:.0f} %"
                      + (f" first at ({fw[0]:.2f},{fw[1]:.2f})" if fw else '')
                      + f", unknown {pv['unknown'] * 100:.0f} %, age {pv['age']:.1f} s")
            if mv:
                print(f"      motion(20 s): cmd |v| {mv['cmd_v']:.2f} |w| {mv['cmd_w']:.2f}, "
                      f"net {mv['net']:.2f} m, path {mv['path']:.2f} m, "
                      f"turned {math.degrees(mv['turn']):.0f} deg")
            ev = row.get('dwb')
            if ev:
                txt = f"      dwb(20 s): {ev['n']} evals, last {ev['last_age']:.1f} s ago"
                if ev['n']:
                    txt += (f", best=spin {ev['spin'] * 100:.0f} %, legal forward "
                            f"{ev['fwd_ok'] * 100:.0f} %")
                    if 'why' in ev:
                        txt += (f", forward loses by {ev['gap']:.1f} mostly on {ev['why'][0]} "
                                f"(+{ev['why'][1]:.1f})")
                    if ev['fwd_illegal']:
                        txt += f", forward illegal: {ev['fwd_illegal']}"
                print(txt)
            for name, (state, st) in row.get('door_stats', {}).items():
                if state == 'open':
                    door_open[name].append(st)
    print('\nlabels:', dict(labels))
    print('\ndoorway cells while the door is truly OPEN (mean share; over all refusals):')
    for name, sts in sorted(door_open.items()):
        keys = sorted({k for s in sts for k in s})
        print(f'  {name:8} n={len(sts):3}  ' + '  '.join(
            f"{k} {np.mean([s[k] for s in sts if k in s]) * 100:5.1f} %" for k in keys))


if __name__ == '__main__':
    main()
