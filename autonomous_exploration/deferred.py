"""
Deferred frontier exploration (explorer_mode: deferred; DEFERRED_EXPLORER_SPEC.md).

Pure numpy (+ scipy.sparse.csgraph if present), no ROS: explore_node.DeferredExplorer feeds it
the planning map (Nav2's global costmap), the SLAM map's frontier clusters, the robot pose, the
local-costmap obstacles and Nav2 goal results, and executes the actions it returns.

Design in one line: only send goals that are reachable now; defer the rest instead of
blacklisting them, re-admit them as soon as a path appears; before finishing, sweep past the
remaining blockages. No waiting in place, no door models, no tracking in decisions.

Region states (spec section 4)
  ACTIVE        has a reachable goal point (only ACTIVE regions are scored)
  DEFERRED      no path to a goal point now; ACTIVE again as soon as one exists
  BACKOFF       controller failure: out for base * 2^(k-1) s (cap), k = failures of the region
  UNOBSERVABLE  reached twice while >= 50 % of its cells were still frontier
  WALL          wall-hugging frontier cluster: never targeted

Score: S = w_s ln(n + 1) - w_d L(goal), L = 8-connected Dijkstra path length on the planning
map (cells with value 0..98 are traversable; unknown and >= 99 are not).

Actions returned by Deferred.cycle / goal_done (tuples, first item = kind):
  ('send', x, y, yaw, kind, region_id)  kind 'explore' or 'sweep'
  ('cancel', reason)                    cancel the active goal (its result is then ignored)
  ('recovery',)                         short reverse after a controller failure
  ('no_target',)                        nothing ACTIVE before the first goal (start-up spins)
  ('complete', counts)                  exploration finished
"""
import math
from collections import Counter

import numpy as np

try:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra as _sp_dijkstra
except ImportError:                       # pragma: no cover - fallback exercised by a test
    csr_matrix = _sp_dijkstra = None

INF = math.inf
SQRT2 = math.sqrt(2.0)

ACTIVE, DEFERRED, BACKOFF, UNOBSERVABLE, WALL = (
    'ACTIVE', 'DEFERRED', 'BACKOFF', 'UNOBSERVABLE', 'WALL')
STATES = (ACTIVE, DEFERRED, BACKOFF, UNOBSERVABLE, WALL)


# ------------------------------------------------------------------------------ grids
class Grid:
    """A 2D occupancy-style grid with its world placement (row = y, col = x)."""

    def __init__(self, data, ox, oy, res):
        self.data = np.asarray(data)
        self.ox, self.oy, self.res = float(ox), float(oy), float(res)
        self.h, self.w = self.data.shape

    def cell(self, x, y):
        return (int(math.floor((y - self.oy) / self.res)),
                int(math.floor((x - self.ox) / self.res)))

    def world(self, r, c):
        return (self.ox + (c + 0.5) * self.res, self.oy + (r + 0.5) * self.res)

    def inside(self, r, c):
        return 0 <= r < self.h and 0 <= c < self.w

    def value(self, x, y, default=-1):
        r, c = self.cell(x, y)
        return int(self.data[r, c]) if self.inside(r, c) else default


def traversable(plan):
    """Planning-map cells the robot can be on: costmap value 0..98 (unknown -1 and inscribed /
    lethal 99 / 100 are not)."""
    d = plan.data
    return (d >= 0) & (d <= 98)


def _edges(trav, res):
    h, w = trav.shape
    idx = np.arange(h * w).reshape(h, w)
    R, C, V = [], [], []
    for dr, dc, k in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, SQRT2), (1, -1, SQRT2)):
        r1 = h - dr
        c0, c1 = max(0, -dc), w - max(0, dc)
        a = idx[0:r1, c0:c1]
        b = idx[dr:r1 + dr, c0 + dc:c1 + dc]
        m = trav[0:r1, c0:c1] & trav[dr:r1 + dr, c0 + dc:c1 + dc]
        R.append(a[m])
        C.append(b[m])
        V.append(np.full(int(m.sum()), k * res))
    return np.concatenate(R), np.concatenate(C), np.concatenate(V)


def _dijkstra_heap(trav, start, res):
    import heapq
    h, w = trav.shape
    dist = np.full((h, w), INF)
    dist[start] = 0.0
    pq = [(0.0, start)]
    steps = [(dr, dc, (SQRT2 if dr and dc else 1.0) * res)
             for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        for dr, dc, k in steps:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and trav[nr, nc] and d + k < dist[nr, nc]:
                dist[nr, nc] = d + k
                heapq.heappush(pq, (d + k, (nr, nc)))
    return dist


def path_lengths(trav, start, res, use_scipy=True):
    """8-connected Dijkstra over traversable cells from start (row, col): straight 1, diagonal
    sqrt 2, times res. Returns an (h, w) array of path lengths in metres (inf = unreachable)."""
    h, w = trav.shape
    if start is None or not trav[start]:
        return np.full((h, w), INF)
    if use_scipy and _sp_dijkstra is not None:
        R, C, V = _edges(trav, res)
        n = h * w
        g = csr_matrix((np.concatenate([V, V]), (np.concatenate([R, C]),
                                                 np.concatenate([C, R]))), shape=(n, n))
        d = _sp_dijkstra(g, directed=True, indices=start[0] * w + start[1])
        return d.reshape(h, w)
    return _dijkstra_heap(trav, start, res)


def start_cell(plan, trav, robot, search=0.4):
    """The robot's cell if traversable, else the nearest traversable cell within search m."""
    r, c = plan.cell(*robot)
    if plan.inside(r, c) and trav[r, c]:
        return (r, c)
    k = int(math.ceil(search / plan.res))
    r0, r1 = max(0, r - k), min(plan.h, r + k + 1)
    c0, c1 = max(0, c - k), min(plan.w, c + k + 1)
    if r0 >= r1 or c0 >= c1:
        return None
    rr, cc = np.nonzero(trav[r0:r1, c0:c1])
    if not len(rr):
        return None
    rr, cc = rr + r0, cc + c0
    xs = plan.ox + (cc + 0.5) * plan.res
    ys = plan.oy + (rr + 0.5) * plan.res
    d2 = (xs - robot[0]) ** 2 + (ys - robot[1]) ** 2
    i = int(np.argmin(d2))
    if d2[i] > search * search + 1e-9:
        return None
    return (int(rr[i]), int(cc[i]))


def near_occupied(grid, occ_threshold=50):
    """Cells within 1 cell (8-neighbourhood) of an occupied SLAM cell."""
    occ = grid >= occ_threshold
    h, w = occ.shape
    p = np.pad(occ, 1)
    out = np.zeros((h, w), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out


def line_clear(plan, a, b):
    """No lethal (100) planning-map cell on the segment a -> b (unknown allowed)."""
    n = int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / (plan.res * 0.5))) + 1
    for i in range(n + 1):
        s = i / n
        v = plan.value(a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), default=-1)
        if v >= 100:
            return False
    return True


# ------------------------------------------------------------------------------ parameters
class DFParams:
    """Spec section 9 defaults, plus a few fixed implementation constants (marked impl)."""

    def __init__(self, **kw):
        self.size_weight = 1.0
        self.distance_weight = 2.0
        self.region_radius = 1.5
        self.goal_search = 0.6
        self.goal_max_cost = 50
        self.wall_fraction = 0.5
        self.backoff_base = 20.0
        self.backoff_cap = 160.0
        self.unobservable_reaches = 2
        self.defer_confirm = 3.0
        self.stall_window = 20.0
        self.stall_move = 0.3
        self.sweep = True
        self.sweep_checks = 2
        self.sweep_dwell = 5.0
        self.sweep_gap = 60.0
        self.gate = True
        # spec constants (sections 2, 3, 5)
        self.close_cycles = 3            # a region with no cluster for 3 cycles is closed
        self.start_search = 0.4          # robot cell not traversable: nearest within 0.4 m
        self.reach_radius = 0.5          # robot within 0.5 m of the goal point = reached
        self.unobs_fraction = 0.5        # >= 50 % of its cells still frontier
        self.obstacle_radius = 1.0       # local lethal cells within 1.0 m of the robot
        self.obstacle_window = 10.0      # ... and the robot moved < stall_move in 10 s
        self.obstacle_defer = 10.0       # DEFERRED for at least 10 s
        # df-v2: misregistration tolerance and repeat backstop for blocked_obstacle
        self.obstacle_wall_clearance = 0.3   # m: a local lethal cell with a planning-map cell
        #                                      >= 99 this close is a (shifted) wall, not an
        #                                      obstacle (<= 0: df-v1 behaviour)
        self.obstacle_repeat_window = 120.0  # s: 2nd blocked_obstacle cancel of a region within
        #                                      this = controller failure (<= 0: df-v1 behaviour)
        self.goal_timeout_base = 30.0
        self.goal_timeout_per_m = 6.0
        # impl: fixed choices the spec leaves open
        self.reach_settle = 2.0          # s after a reach before the frontier is re-checked
        self.plan_corridor = 0.35        # m: an obstacle is "on the plan" within this distance
        self.los_search = 3.0            # m: sweep check points with line of sight, this close
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)

    def backoff(self, k):
        return min(self.backoff_base * 2.0 ** (k - 1), self.backoff_cap)


class Region:
    def __init__(self, rid, anchor):
        self.id = rid
        self.anchor = anchor             # (x, y): representative cell of its latest cluster
        self.state = DEFERRED
        self.cluster = None              # latest cluster: dict(cells, rep, centroid, n, wall)
        self.miss = 0                    # consecutive cycles without a cluster
        self.goal = None                 # (x, y) goal point or None
        self.L = INF                     # path length to the goal point
        self.score = -INF
        self.failures = 0                # controller failures (k)
        self.backoff_until = -INF
        self.defer_until = -INF
        self.need_path = False           # DFNG: deferred after a failure, until a path exists
        self.reaches = 0
        self.pending_reach = None        # (t, cells) waiting for reach_settle
        self.checks = 0                  # sweep checks used
        self.last_check = -INF
        self.backoff_readmitted = False  # BACKOFF re-admitted once at a sweep check
        self.wall_logged = False
        self.last_blocked = -INF         # df-v2: time of the last blocked_obstacle cancel


# ------------------------------------------------------------------------------ explorer
class Deferred:
    def __init__(self, params=None, log=None, classify=None):
        self.p = params or DFParams()
        self._log = log or (lambda *a, **k: None)
        self.classify = classify or (lambda target: '')
        self.regions = {}                # id -> Region
        self.next_id = 1
        self.goal = None                 # active goal dict
        self.dwell = None                # (t0, region id) while dwelling at a check point
        self.in_sweep = False
        self.started = False             # first goal dispatched (or start-up spins done)
        self.done = False
        self.counts = Counter()          # events logged
        self.L = None                    # path lengths (planning map) of the last cycle
        self.plan = None
        self.slam_cells = None           # frontier mask of the last cycle (SLAM grid)
        self.slam = None
        self.t = 0.0
        self.robot = (0.0, 0.0)

    # --------------------------------------------------------------- logging
    def log(self, event, region=None, x=math.nan, y=math.nan, L=math.nan, score=math.nan,
            detail=''):
        rg = self.regions.get(region) if region is not None else None
        state = rg.state if rg is not None else ''
        self.counts[event] += 1
        self._log(event, '' if region is None else region, state, x, y, L, score, detail)

    def state_counts(self):
        return dict(Counter(r.state for r in self.regions.values()))

    # --------------------------------------------------------------- geometry helpers
    def L_at(self, x, y):
        if self.L is None:
            return INF
        r, c = self.plan.cell(x, y)
        return float(self.L[r, c]) if self.plan.inside(r, c) else INF

    def goal_point(self, rep):
        """Gated goal point: among cells with L < inf and cost <= goal_max_cost, the one nearest
        (Euclidean) to rep, within goal_search m. Returns ((x, y), L) or (None, inf)."""
        return self._near_cell(rep, self.p.goal_search, reachable=True)

    def _near_cell(self, pt, radius, reachable):
        plan = self.plan
        r, c = plan.cell(*pt)
        k = int(math.ceil(radius / plan.res)) + 1
        r0, r1 = max(0, r - k), min(plan.h, r + k + 1)
        c0, c1 = max(0, c - k), min(plan.w, c + k + 1)
        if r0 >= r1 or c0 >= c1:
            return None, INF
        v = plan.data[r0:r1, c0:c1]
        ok = (v >= 0) & (v <= self.p.goal_max_cost)
        if reachable:
            ok &= np.isfinite(self.L[r0:r1, c0:c1])
        rr, cc = np.nonzero(ok)
        if not len(rr):
            return None, INF
        xs = plan.ox + (cc + c0 + 0.5) * plan.res
        ys = plan.oy + (rr + r0 + 0.5) * plan.res
        d2 = (xs - pt[0]) ** 2 + (ys - pt[1]) ** 2
        i = int(np.argmin(d2))                       # first minimum: row-major, deterministic
        if d2[i] > radius * radius + 1e-9:
            return None, INF
        g = (float(xs[i]), float(ys[i]))
        return g, float(self.L[rr[i] + r0, cc[i] + c0])

    def ungated_goal(self, rep):
        """DFNG: the gated goal point if there is one, else the comfortable cell nearest rep
        within goal_search (reachable or not), else rep itself."""
        g, L = self.goal_point(rep)
        if g is not None:
            return g, L
        g, _ = self._near_cell(rep, self.p.goal_search, reachable=False)
        g = g or rep
        return g, self.L_at(*g)

    def check_point(self, target):
        """Sweep check point: the reachable comfortable cell nearest (Euclidean) target with a
        straight line over non-lethal cells to it when possible (within los_search m), else
        the nearest reachable comfortable cell. None if there is none."""
        plan = self.plan
        ok = (plan.data >= 0) & (plan.data <= self.p.goal_max_cost) & np.isfinite(self.L)
        rr, cc = np.nonzero(ok)
        if not len(rr):
            return None
        xs = plan.ox + (cc + 0.5) * plan.res
        ys = plan.oy + (rr + 0.5) * plan.res
        d2 = (xs - target[0]) ** 2 + (ys - target[1]) ** 2
        order = np.argsort(d2, kind='stable')
        lim = self.p.los_search ** 2
        for i in order[:2000]:
            if d2[i] > lim:
                break
            if line_clear(plan, (xs[i], ys[i]), target):
                return (float(xs[i]), float(ys[i]))
        i = int(order[0])
        return (float(xs[i]), float(ys[i]))

    # --------------------------------------------------------------- per-cycle update
    def _clusters(self, clusters, slam):
        """Cluster dicts: cells (n, 2) rows/cols, rep (x, y) = frontier cell nearest the
        centroid, centroid (x, y), n, wall flag."""
        near = near_occupied(slam.data) if clusters else None
        out = []
        for arr in clusters:
            arr = np.asarray(arr).reshape(-1, 2)
            cy, cx = arr[:, 0].mean(), arr[:, 1].mean()
            k = int(np.argmin((arr[:, 0] - cy) ** 2 + (arr[:, 1] - cx) ** 2))
            rep = slam.world(arr[k, 0], arr[k, 1])
            cen = (slam.ox + (cx + 0.5) * slam.res, slam.oy + (cy + 0.5) * slam.res)
            wall = float(near[arr[:, 0], arr[:, 1]].mean()) > self.p.wall_fraction
            out.append(dict(cells=arr, rep=rep, centroid=cen, n=len(arr), wall=wall))
        return out

    def _match(self, cl):
        """Greedy one-to-one matching of clusters to regions by anchor distance (< radius),
        deterministic (distance, region id, cluster index); the rest start new regions."""
        pairs = []
        for j, c in enumerate(cl):
            for rid, rg in self.regions.items():
                d = math.hypot(c['rep'][0] - rg.anchor[0], c['rep'][1] - rg.anchor[1])
                if d < self.p.region_radius:
                    pairs.append((d, rid, j))
        pairs.sort()
        used_r, used_c, match = set(), set(), {}
        for d, rid, j in pairs:
            if rid in used_r or j in used_c:
                continue
            used_r.add(rid)
            used_c.add(j)
            match[rid] = j
        for j, c in enumerate(cl):
            if j not in used_c:
                rg = Region(self.next_id, c['rep'])
                self.next_id += 1
                self.regions[rg.id] = rg
                match[rg.id] = j
                rg.state = None                      # set below; 'new' this cycle
        return match

    def _update_regions(self, t, cl, frontier):
        match = self._match(cl)
        closed = []
        for rid in sorted(self.regions):
            rg = self.regions[rid]
            if rid in match:
                c = cl[match[rid]]
                rg.cluster, rg.anchor, rg.miss = c, c['rep'], 0
            else:
                rg.miss += 1
                if rg.miss >= self.p.close_cycles:
                    closed.append(rid)
                    continue
            if rg.pending_reach is not None and t - rg.pending_reach[0] >= self.p.reach_settle:
                self._judge_reach(rg, frontier)
        for rid in closed:
            del self.regions[rid]
        target = (self.goal['rid'] if self.goal is not None and self.goal['kind'] == 'explore'
                  else None)
        for rid in sorted(self.regions):
            rg = self.regions[rid]
            if rg.miss or rid == target:
                continue        # keeps its last state until closed / while it is the target
            self._update_state(t, rg)
        return closed

    def _judge_reach(self, rg, frontier):
        _, cells = rg.pending_reach
        rg.pending_reach = None
        still = float(frontier[cells[:, 0], cells[:, 1]].mean()) if len(cells) else 0.0
        if still < self.p.unobs_fraction:
            return
        rg.reaches += 1
        if rg.reaches >= self.p.unobservable_reaches and rg.state not in (WALL, UNOBSERVABLE):
            rg.state = UNOBSERVABLE
            self.log('unobservable', rg.id, *rg.anchor,
                     detail=f'reaches={rg.reaches};still_frontier={still:.2f}')

    def _update_state(self, t, rg, readmit_reason=None):
        c = rg.cluster
        old = rg.state
        if old in (WALL, UNOBSERVABLE):
            return
        if c['wall']:
            rg.state = WALL
            if not rg.wall_logged:
                rg.wall_logged = True
                self.log('wall_frontier', rg.id, *c['rep'], detail=f"n={c['n']}")
            return
        if self.p.gate:
            g, L = self.goal_point(c['rep'])
        else:
            g, L = self.ungated_goal(c['rep'])
            if rg.need_path and not math.isfinite(L):
                g = None                            # DFNG: deferred after a failure
            elif rg.need_path:
                rg.need_path = False
        rg.goal, rg.L = g, L
        if t < rg.backoff_until:
            new = BACKOFF
        elif t < rg.defer_until or g is None:
            new = DEFERRED
        else:
            new = ACTIVE
        if new == ACTIVE:
            d = L if math.isfinite(L) else math.hypot(g[0] - self.robot[0], g[1] - self.robot[1])
            rg.score = (self.p.size_weight * math.log(c['n'] + 1)
                        - self.p.distance_weight * d)
        else:
            rg.score = -INF
        rg.state = new
        if old is None:
            self.log('new_region', rg.id, *c['rep'], L=rg.L, detail=f"n={c['n']}")
            if new == DEFERRED:
                self.log('defer', rg.id, *c['rep'], detail='reason=no_path')
        elif old != new:
            if new == ACTIVE:
                reason = {DEFERRED: 'path_appeared', BACKOFF: 'backoff_expired'}[old]
                if old == DEFERRED and rg.defer_until > -INF:
                    reason = 'defer_expired'        # blocked_obstacle's minimum deferral
                rg.defer_until = -INF
                reason = readmit_reason or reason
                self.log('readmit', rg.id, *g, L=L, detail=f'reason={reason}')
            elif new == DEFERRED and old == ACTIVE:
                self.log('defer', rg.id, *c['rep'], detail='reason=no_path')
            elif new == DEFERRED and old == BACKOFF:
                self.log('defer', rg.id, *c['rep'], detail='reason=backoff_expired_no_path')

    # --------------------------------------------------------------- main cycle
    def cycle(self, t, robot, slam, clusters, plan, obstacles=None, path=None):
        """One 1 Hz cycle. slam: Grid of the SLAM map; clusters: list of (n, 2) row/col arrays
        of frontier clusters in slam; plan: Grid of the planning map (costmap values);
        obstacles: (N, 2) map-frame points of lethal local-costmap cells near the robot;
        path: (M, 2) the current global plan (or None). Returns a list of actions."""
        self.t, self.robot, self.slam, self.plan = t, robot, slam, plan
        if self.done:
            return []
        trav = traversable(plan)
        s = start_cell(plan, trav, robot, self.p.start_search)
        self.L = path_lengths(trav, s, plan.res)
        frontier = np.zeros(slam.data.shape, bool)
        for arr in clusters:
            a = np.asarray(arr).reshape(-1, 2)
            frontier[a[:, 0], a[:, 1]] = True
        cl = self._clusters(clusters, slam)
        closed = self._update_regions(t, cl, frontier)
        actions = []
        if self.goal is not None:
            actions += self._monitor(t, robot, closed, obstacles, path)
            if self.goal is not None or ('recovery',) in actions:
                return actions          # still driving / reverse first, select next cycle
        if self.dwell is not None:
            t0, rid = self.dwell
            if t - t0 < self.p.sweep_dwell:
                return actions
            self.dwell = None
            self._finish_check(t, rid, 'observed')
            if self._active():
                self.in_sweep = False
        actions += self._select(t, robot)
        return actions

    def _active(self):
        return [r for r in sorted(self.regions) if self.regions[r].state == ACTIVE]

    def _select(self, t, robot):
        act = self._active()
        settling = [r for r in act if self.regions[r].pending_reach is not None]
        act = [r for r in act if r not in settling]
        if settling and not act:
            return []      # dev-check fix: wait reach_settle for the reach to be judged
        if act:
            self.in_sweep = False
            best = max(act, key=lambda rid: (self.regions[rid].score, -rid))
            return self._dispatch(t, robot, self.regions[best])
        if not self.started:
            return [('no_target',)]
        if not self.p.sweep:
            return self._complete(t)
        elig = [rg for rid, rg in sorted(self.regions.items()) if self._checks_left(rg)]
        if not elig:
            return self._complete(t)
        ready = [rg for rg in elig if t - rg.last_check >= self.p.sweep_gap]
        if not ready:
            return []                                 # wait for the 60 s gap
        if not self.in_sweep:
            self.in_sweep = True
            self.log('sweep_start', detail=';'.join(f'{k}={v}' for k, v in
                                                    sorted(self.state_counts().items())))
        cands = []
        for rg in ready:
            tgt = rg.goal or rg.anchor
            cp = self.check_point(tgt)
            if cp is None:
                self._finish_check(t, rg.id, 'no_check_point')
                continue
            cands.append((self.L_at(*cp), rg.id, cp))
        if not cands:
            return []
        L, rid, cp = min(cands)
        rg = self.regions[rid]
        return self._send(t, robot, rg, cp, L, -INF, 'sweep')

    def _checks_left(self, rg):
        if rg.state == WALL or rg.miss:
            return False
        if rg.state == UNOBSERVABLE:
            return rg.checks < 1
        if rg.state in (DEFERRED, BACKOFF):
            return rg.checks < self.p.sweep_checks
        return False

    def _complete(self, t):
        self.done = True
        counts = self.state_counts()
        self.log('complete', detail=';'.join(f'{k}={counts.get(k, 0)}' for k in STATES))
        return [('complete', counts)]

    def _dispatch(self, t, robot, rg):
        self.started = True
        return self._send(t, robot, rg, rg.goal, rg.L, rg.score, 'explore')

    def _send(self, t, robot, rg, g, L, score, kind):
        c = rg.cluster
        cen = c['centroid'] if c else rg.anchor
        yaw = math.atan2(cen[1] - g[1], cen[0] - g[0])
        L0 = L if math.isfinite(L) else math.hypot(g[0] - robot[0], g[1] - robot[1])
        self.goal = dict(kind=kind, rid=rg.id, x=g[0], y=g[1], yaw=yaw, L0=L0, t0=t,
                         deadline=t + self.p.goal_timeout_base + self.p.goal_timeout_per_m * L0,
                         track=[(t, robot[0], robot[1])], inf_since=None, reached=False,
                         cells=c['cells'].copy() if c else np.zeros((0, 2), int))
        ev = 'dispatch' if kind == 'explore' else 'sweep_check'
        self.log(ev, rg.id, g[0], g[1], L=L, score=score,
                 detail=f"n={c['n'] if c else 0}" + ('' if kind == 'explore' else
                                                     ';outcome=sent'))
        return [('send', g[0], g[1], yaw, kind, rg.id)]

    # --------------------------------------------------------------- monitoring (1 Hz)
    def _monitor(self, t, robot, closed, obstacles, path):
        g = self.goal
        p = self.p
        g['track'] = [e for e in g['track'] if t - e[0] <= p.stall_window + 1e-9] + \
            [(t, robot[0], robot[1])]
        rg = self.regions.get(g['rid'])
        if rg is None or g['rid'] in closed:
            self.goal = None
            self.log('target_explored', g['rid'], g['x'], g['y'],
                     detail=f"kind={g['kind']}")
            return [('cancel', 'target_explored')]
        if g['kind'] == 'explore' and rg.state in (UNOBSERVABLE, WALL):
            self.goal = None                    # judged unobservable while driving there again
            return [('cancel', rg.state.lower())]
        if not g['reached'] and math.hypot(robot[0] - g['x'], robot[1] - g['y']) <= p.reach_radius:
            self._reach(t, rg, g)
        Lg = self.L_at(g['x'], g['y'])
        if p.gate and not math.isfinite(Lg):
            if g['inf_since'] is None:
                g['inf_since'] = t
            if t - g['inf_since'] >= p.defer_confirm - 1e-9:
                self.goal = None
                if g['kind'] == 'sweep':
                    self._finish_check(t, rg.id, 'unreachable')
                    return [('cancel', 'deferred_en_route')]
                self._defer(rg, t, -INF)
                self.log('deferred_en_route', rg.id, g['x'], g['y'],
                         detail=f"inf_for={t - g['inf_since']:.1f}")
                return [('cancel', 'deferred_en_route')]
        else:
            g['inf_since'] = None
        if self._moved_less(g, t, p.obstacle_window) and \
                self._obstacle_ahead(robot, g, obstacles, path):
            if p.obstacle_repeat_window > 0 and \
                    t - rg.last_blocked <= p.obstacle_repeat_window + 1e-9:
                # df-v2 backstop: blocked again soon after = controller failure (BACKOFF,
                # failed goal); the pair is used up
                rg.last_blocked = -INF
                return self._controller_failure(t, rg, 'blocked_repeat', cancel=True)
            rg.last_blocked = t
            self.goal = None
            if g['kind'] == 'sweep':
                self._finish_check(t, rg.id, 'blocked_obstacle')
                return [('cancel', 'blocked_obstacle')]
            self._defer(rg, t, t + p.obstacle_defer)
            self.log('blocked_obstacle', rg.id, g['x'], g['y'])
            return [('cancel', 'blocked_obstacle')]
        if self._moved_less(g, t, p.stall_window):
            return self._controller_failure(t, rg, 'stall', cancel=True)
        if t > g['deadline']:
            return self._controller_failure(t, rg, 'goal_timeout', cancel=True)
        return []

    def _moved_less(self, g, t, window):
        """The robot stayed within stall_move of where it was `window` s ago, and the goal has
        been running for at least that long."""
        if t - g['t0'] < window - 1e-9:
            return False
        pts = [(x, y) for tt, x, y in g['track'] if t - tt <= window + 1e-9]
        if not pts:
            return False
        x0, y0 = pts[0]
        return max(math.hypot(x - x0, y - y0) for x, y in pts) < self.p.stall_move

    def _obstacle_ahead(self, robot, g, obstacles, path):
        """Lethal local-costmap cells within obstacle_radius of the robot, near the plan ahead
        (within plan_corridor of it), that are free (0..98) in the planning map and (df-v2) have
        no planning-map cell >= 99 within obstacle_wall_clearance (a wall seen through a
        misregistered local costmap is not an obstacle)."""
        if obstacles is None or len(obstacles) == 0:
            return False
        ob = np.asarray(obstacles, float).reshape(-1, 2)
        d = np.hypot(ob[:, 0] - robot[0], ob[:, 1] - robot[1])
        ob = ob[d <= self.p.obstacle_radius]
        if not len(ob):
            return False
        if path is not None and len(path) >= 2:
            P = np.asarray(path, float).reshape(-1, 2)
            k = int(np.argmin(np.hypot(P[:, 0] - robot[0], P[:, 1] - robot[1])))
            P = P[k:]
            ahead = P[np.hypot(P[:, 0] - robot[0], P[:, 1] - robot[1])
                      <= self.p.obstacle_radius + self.p.plan_corridor]
            if len(ahead) < 2:
                ahead = np.array([robot, P[min(1, len(P) - 1)]])
        else:
            ahead = np.array([robot, (g['x'], g['y'])], float)
        # densify the plan ahead (points every res / 2)
        pts = [ahead[0]]
        for a, b in zip(ahead[:-1], ahead[1:]):
            n = max(1, int(math.ceil(np.hypot(*(b - a)) / (self.plan.res * 0.5))))
            pts += [a + (b - a) * (i / n) for i in range(1, n + 1)]
        pts = np.array(pts)
        for x, y in ob:
            if np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y)) > self.p.plan_corridor:
                continue
            v = self.plan.value(x, y)
            if 0 <= v <= 98 and not self._wall_near(x, y):
                return True
        return False

    def _wall_near(self, x, y):
        """A planning-map cell >= 99 (lethal / inscribed) within obstacle_wall_clearance."""
        rad = self.p.obstacle_wall_clearance
        if rad <= 0:
            return False
        pl = self.plan
        r, c = pl.cell(x, y)
        k = int(math.ceil(rad / pl.res))
        r0, r1, c0, c1 = max(r - k, 0), min(r + k + 1, pl.h), max(c - k, 0), min(c + k + 1, pl.w)
        if r0 >= r1 or c0 >= c1:
            return False
        rr, cc = np.mgrid[r0:r1, c0:c1]
        cx, cy = pl.ox + (cc + 0.5) * pl.res, pl.oy + (rr + 0.5) * pl.res
        near = np.hypot(cx - x, cy - y) <= rad + 1e-9
        return bool(np.any(pl.data[r0:r1, c0:c1][near] >= 99))

    def _defer(self, rg, t, until):
        rg.defer_until = max(rg.defer_until, until)
        rg.state = DEFERRED
        rg.score = -INF

    def _reach(self, t, rg, g):
        g['reached'] = True
        if g['kind'] == 'explore' and rg.pending_reach is None:
            rg.pending_reach = (t, g['cells'])   # a later reach never restarts the settle time

    def _controller_failure(self, t, rg, why, cancel):
        g = self.goal
        self.goal = None
        cause = self.classify((g['x'], g['y']))
        acts = [('cancel', why)] if cancel else []
        if g['kind'] == 'sweep':
            self.log('failure', rg.id, g['x'], g['y'],
                     detail=f'cause={cause};why={why};goal=sweep')
            self._finish_check(t, rg.id, f'nav_failed:{why}')
            return acts + [('recovery',)]
        rg.failures += 1
        dur = self.p.backoff(rg.failures)
        rg.backoff_until = t + dur
        if rg.state not in (UNOBSERVABLE, WALL):
            rg.state = BACKOFF
        rg.score = -INF
        self.log('failure', rg.id, g['x'], g['y'], detail=f'cause={cause};why={why}')
        self.log('backoff', rg.id, g['x'], g['y'], detail=f'duration={dur:.0f};k={rg.failures}')
        return acts + [('recovery',)]

    def _finish_check(self, t, rid, outcome):
        rg = self.regions.get(rid)
        if rg is None:
            self.log('sweep_check', rid, detail=f'outcome={outcome};closed')
            return
        rg.checks += 1
        rg.last_check = t
        if rg.state == BACKOFF and not rg.backoff_readmitted:
            rg.backoff_readmitted = True        # re-admitted once, at its sweep check
            rg.backoff_until = -INF
            if rg.cluster is not None and not rg.miss:
                self._update_state(t, rg, readmit_reason='sweep')
        elif rg.state == DEFERRED and rg.cluster is not None and not rg.miss:
            self._update_state(t, rg)
        self.log('sweep_check', rid, *rg.anchor, L=rg.L,
                 detail=f'outcome={outcome};checks={rg.checks}')

    # --------------------------------------------------------------- Nav2 results
    def goal_done(self, t, outcome, robot):
        """Result of the active goal: 'succeeded', 'aborted' (Nav2 abort) or 'rejected' (not
        accepted). Results of goals cancelled by cycle() must not be passed here."""
        g = self.goal
        if g is None:
            return []
        rg = self.regions.get(g['rid'])
        if rg is None:                                # region closed meanwhile
            self.goal = None
            return []
        if outcome == 'succeeded':
            self.goal = None
            if not g['reached']:
                self._reach(t, rg, g)
            if g['kind'] == 'sweep':
                self.dwell = (t, rg.id)
                self.log('reached', rg.id, g['x'], g['y'], detail='goal=sweep')
            else:
                self.log('reached', rg.id, g['x'], g['y'])
            return []
        L = self.L_at(g['x'], g['y']) if self.L is not None else INF
        if outcome == 'aborted' and not math.isfinite(L):
            # no path now: deferred, not a controller failure (still a failed Nav2 goal)
            self.goal = None
            cause = self.classify((g['x'], g['y']))
            self.log('failure', rg.id, g['x'], g['y'],
                     detail=f'cause={cause};why=nav2_abort;handling=deferred'
                     + (';goal=sweep' if g['kind'] == 'sweep' else ''))
            if g['kind'] == 'sweep':
                self._finish_check(t, rg.id, 'unreachable')
                return []
            self._defer(rg, t, -INF)
            if not self.p.gate:
                rg.need_path = True
            self.log('defer', rg.id, g['x'], g['y'], detail='reason=nav2_abort_no_path')
            return []
        return self._controller_failure(t, rg, 'nav2_' + outcome, cancel=False)
