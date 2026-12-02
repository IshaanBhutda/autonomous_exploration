#!/usr/bin/env python3
"""
Check the generated worlds before spending hours of simulation on them.

    python3 check_worlds.py            # prints PASS/FAIL per check, writes previews/<world>.png

For every world it rasterises the walls at the SLAM map resolution (0.05 m) and checks:
  * every robot start pose has at least 0.36 m clearance (robot radius + inflation)
  * all starts and all 'reachable' probes are connected at 0.36 m clearance
  * 'unreachable' probes are NOT connected even at 0.18 m (the robot's own radius),
    i.e. the planner can never find a path there
  * every obstacle route segment is clear of walls by the obstacle's half-diagonal
  * obstacles start at least 2.5 m from every robot start
  * doors: with a door closed the space behind it is cut off (unless the scenario
    says there is a way round), with every door open everything is connected
"""
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from worlds_lib import corners, door_box, bounds, OVERHEAD  # noqa: E402
import generate_worlds as gen  # noqa: E402

RES = 0.05
R_OK = 0.36       # robot radius 0.18 + inflation 0.18: comfortable passage
R_MIN = 0.18      # robot radius: below this the planner has no path at all


class Grid:
    def __init__(self, world):
        x0, y0, x1, y1 = bounds(world)
        self.x0, self.y0 = x0 - 1.0, y0 - 1.0
        self.w = int((x1 - x0 + 2.0) / RES) + 1
        self.h = int((y1 - y0 + 2.0) / RES) + 1
        xs = self.x0 + (np.arange(self.w) + 0.5) * RES
        ys = self.y0 + (np.arange(self.h) + 0.5) * RES
        self.X, self.Y = np.meshgrid(xs, ys)

    def fill(self, occ, b, grow=0.0):
        c, s = math.cos(b['yaw']), math.sin(b['yaw'])
        dx, dy = self.X - b['x'], self.Y - b['y']
        a = c * dx + s * dy
        t = -s * dx + c * dy
        # distance from the box (0 inside), then threshold
        ex = np.maximum(np.abs(a) - b['len'] / 2, 0)
        ey = np.maximum(np.abs(t) - b['th'] / 2, 0)
        occ |= (np.hypot(ex, ey) <= grow)

    def cell(self, x, y):
        return int((y - self.y0) / RES), int((x - self.x0) / RES)


def occupancy(world, grid, door_state, grow):
    occ = np.zeros((grid.h, grid.w), bool)
    for b in world['boxes']:
        if b.get('collide', True) and b.get('z0', 0.0) < OVERHEAD:   # what the lidar can see
            grid.fill(occ, b, grow)
    for d in world['doors']:
        state = door_state if isinstance(door_state, str) else door_state.get(d['name'], 'open')
        if state == 'open' and d.get('lift'):
            continue                      # a roller door lifts out of the way
        grid.fill(occ, door_box(d, state), grow)
    return occ


def flood(occ, start):
    seen = np.zeros_like(occ)
    r, c = start
    if occ[r, c]:
        return seen
    q = deque([(r, c)])
    seen[r, c] = True
    H, W = occ.shape
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and not occ[nr, nc] and not seen[nr, nc]:
                seen[nr, nc] = True
                q.append((nr, nc))
    return seen


def check(world, report):
    name = world['name']
    g = Grid(world)
    ok_all = True

    def res(ok, msg):
        nonlocal ok_all
        ok_all &= ok
        report.append(f"  [{'PASS' if ok else 'FAIL'}] {msg}")

    occ_ok = occupancy(world, g, 'open', R_OK)
    occ_min = occupancy(world, g, 'open', R_MIN)
    s0 = world['starts'][0]
    reach_ok = flood(occ_ok, g.cell(s0[0], s0[1]))
    reach_min = flood(occ_min, g.cell(s0[0], s0[1]))

    for x, y, _ in world['starts']:
        r, c = g.cell(x, y)
        res(not occ_ok[r, c] and reach_ok[r, c], f'start ({x:.1f}, {y:.1f}) clear and connected')
    for x, y in world['probes'].get('reachable', []):
        r, c = g.cell(x, y)
        res(bool(reach_ok[r, c]), f'reachable probe ({x:.1f}, {y:.1f})')
    for x, y in world['probes'].get('unreachable', []):
        r, c = g.cell(x, y)
        res(not reach_min[r, c], f'unreachable probe ({x:.1f}, {y:.1f}) cut off even at {R_MIN} m')

    # obstacle routes
    for o in world['obstacles']:
        gr = world['graphs'][o['graph']]
        rad = math.hypot(o['len'], o['th']) / 2 + 0.05
        occ_o = occupancy(world, g, 'open', rad)
        bad = []
        for a, b in gr['edges']:
            (xa, ya), (xb, yb) = gr['nodes'][a], gr['nodes'][b]
            n = max(2, int(math.hypot(xb - xa, yb - ya) / 0.05))
            for k in range(n + 1):
                x, y = xa + (xb - xa) * k / n, ya + (yb - ya) * k / n
                r, c = g.cell(x, y)
                if occ_o[r, c]:
                    bad.append((a, b))
                    break
        res(not bad, f"{o['name']}: route clear of walls" + (f' - blocked edges {bad}' if bad else ''))
        sx, sy = gr['nodes'][o['start']]
        dmin = min(math.hypot(sx - x, sy - y) for x, y, _ in world['starts'])
        res(dmin >= 2.5, f"{o['name']}: starts {dmin:.1f} m from nearest robot start")
        # every graph node connected for the robot too (obstacles walk where the robot can go)
        unreachable_nodes = [k for k, (x, y) in gr['nodes'].items()
                             if not reach_ok[g.cell(x, y)]]
        res(not unreachable_nodes, f"{o['name']}: graph inside the robot's reachable space"
            + (f' - not: {unreachable_nodes}' if unreachable_nodes else ''))

    # doors
    if world['doors']:
        closed = occupancy(world, g, 'closed', R_MIN)
        reach_closed = flood(closed, g.cell(s0[0], s0[1]))
        for d in world['doors']:
            x, y, _ = d['closed']
            # probe point 1.5 m into the room, on the side the panel sits
            ys = 1.5 if y > world['starts'][0][1] else -1.5
            if world['name'] == 'warehouse':
                px, py = world['probes']['office'][0]
            else:
                px, py = x, y + ys
            r, c = g.cell(px, py)
            behind_cut = not reach_closed[r, c]
            if d['name'] == 'door_s0':
                res(not behind_cut, f"{d['name']}: room still reachable via the inner doorway when shut")
            else:
                res(behind_cut, f"{d['name']}: closing it cuts off ({px:.1f}, {py:.1f})")
            res(bool(reach_ok[r, c]), f"{d['name']}: ({px:.1f}, {py:.1f}) reachable when open")
    return ok_all, g, occ_ok, reach_ok


def preview(world, g, reach_ok, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    fig, ax = plt.subplots(figsize=(8, 6))
    ext = [g.x0, g.x0 + g.w * RES, g.y0, g.y0 + g.h * RES]
    ax.imshow(np.where(reach_ok, 1.0, np.nan), origin='lower', extent=ext, cmap='Greens',
              vmin=0, vmax=4, alpha=0.6)
    for b in world['boxes']:
        if b.get('collide', True) and b.get('z0', 0.0) < OVERHEAD:
            ax.add_patch(Polygon(corners(b), color='black'))
        elif b.get('collide', True):
            ax.add_patch(Polygon(corners(b), fill=False, ec='grey', lw=0.6))   # overhead (table tops)
    for d in world['doors']:
        ax.add_patch(Polygon(corners(door_box(d, 'closed')), color='red'))
        if not d.get('lift'):
            ax.add_patch(Polygon(corners(door_box(d, 'open')), fill=False, ec='red', ls='--'))
    colours = ['tab:blue', 'tab:orange', 'tab:purple']
    for i, o in enumerate(world['obstacles']):
        gr = world['graphs'][o['graph']]
        for a, b in gr['edges']:
            (xa, ya), (xb, yb) = gr['nodes'][a], gr['nodes'][b]
            ax.plot([xa, xb], [ya, yb], color=colours[i % 3], lw=1, alpha=0.6)
        sx, sy = gr['nodes'][o['start']]
        ax.plot(sx, sy, 's', color=colours[i % 3], ms=8)
    for k, (x, y, t) in enumerate(world['starts']):
        ax.annotate('', xy=(x + 0.5 * math.cos(t), y + 0.5 * math.sin(t)), xytext=(x, y),
                    arrowprops=dict(arrowstyle='->', color='green', lw=2))
        ax.text(x + 0.15, y + 0.2, f'S{k}', color='green', fontsize=9, weight='bold')
    for x, y in world['probes'].get('unreachable', []):
        ax.plot(x, y, 'rx', ms=10, mew=2)
    ax.set_aspect('equal')
    ax.set_xlim(ext[0] + 0.6, ext[1] - 0.6)
    ax.set_ylim(ext[2] + 0.6, ext[3] - 0.6)
    ax.set_title(f"{world['name']}: green = reachable (0.36 m clearance), squares = obstacle "
                 f"starts, red = doors", fontsize=9)
    fig.savefig(path, dpi=80, bbox_inches='tight')
    plt.close(fig)


def main():
    out = Path(__file__).resolve().parent / 'previews'
    out.mkdir(exist_ok=True)
    failed = []
    for make in gen.WORLDS:
        w = make()
        report = []
        ok, g, occ, reach = check(w, report)
        area = reach.sum() * RES * RES
        print(f"{w['name']}: {'PASS' if ok else 'FAIL'}  (reachable area {area:.0f} m^2 "
              f"at 0.36 m clearance)")
        print('\n'.join(report))
        preview(w, g, reach, out / f"{w['name']}.png")
        if not ok:
            failed.append(w['name'])
    print('\nAll worlds pass.' if not failed else f'\nFAILED: {failed}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
