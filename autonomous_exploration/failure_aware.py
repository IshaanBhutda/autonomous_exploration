"""
Failure-aware target assessment for frontier exploration (no ROS in here; tested alone).

The idea in one paragraph
-------------------------
When the navigation stack fails to reach a frontier, the reason matters. A target behind a
gap narrower than the robot will never be reachable; one behind a closed door or a person in a
corridor will be reachable later; one where the controller simply got stuck may work on the
next try. This module keeps two views of the SLAM occupancy grid:

  current     cells as SLAM reports them now (occupied = blocked)
  optimistic  every cell that has EVER been observed free counts as free

Cells that are occupied now but were free before are "changeable": doors, parked obstacles,
people that SLAM has drawn into the map. Comparing reachability in the two views, plus a third
view with the obstacles the lidar sees right now, separates the failure causes:

  geometric         unreachable even in the optimistic view (no free path ever existed)
  dynamic_passage   reachable optimistically, not now: a changeable region blocks the way
  dynamic_obstacle  reachable now in the map, but not once live lidar obstacles are added
  controller        reachable in every view: the controller / local planner failed

Changeable regions are grouped into "passages". Each passage is modelled as a two-state
continuous-time Markov chain (open <-> blocked) whose rates are learned online, only from what
the robot itself observes, with weak Gamma priors. Moving obstacles are tracked with a
constant-velocity Kalman filter. Both give an expected waiting time W for a blocked target,
which enters the score as extra distance:

    S_i = w_s * ln(n_i + 1) - w_d * (d_i + v_bar * W_i)

so a blocked target i is still preferred to an open one j exactly when
    w_s * ln((n_i + 1) / (n_j + 1)) > w_d * (d_i - d_j + v_bar * W_i),
the original break-even rule with the expected wait added to the travel distance.
"""
import math
from collections import deque

import numpy as np

try:                                   # scipy is much faster; fall back to pure numpy/BFS
    from scipy import ndimage as _ndi
except ImportError:                    # pragma: no cover
    _ndi = None

FREE = 0
UNKNOWN = -1
OCC_THRESHOLD = 50


# ------------------------------------------------------------------ grid helpers
def disk_offsets(radius_cells):
    r = int(math.ceil(radius_cells))
    return [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
            if dy * dy + dx * dx <= radius_cells * radius_cells]


def dilate(mask, radius_cells):
    """Binary dilation with a disk."""
    if radius_cells <= 0:
        return mask.copy()
    if _ndi is not None:
        offs = disk_offsets(radius_cells)
        r = int(math.ceil(radius_cells))
        k = np.zeros((2 * r + 1, 2 * r + 1), bool)
        for dy, dx in offs:
            k[dy + r, dx + r] = True
        return _ndi.binary_dilation(mask, structure=k)
    h, w = mask.shape
    out = np.zeros_like(mask)
    for dy, dx in disk_offsets(radius_cells):
        ys = slice(max(0, dy), h + min(0, dy))
        yd = slice(max(0, -dy), h + min(0, -dy))
        xs = slice(max(0, dx), w + min(0, dx))
        xd = slice(max(0, -dx), w + min(0, -dx))
        out[ys, xs] |= mask[yd, xd]
    return out


def label(mask):
    """8-connected component labels (0 = background)."""
    if _ndi is not None:
        lab, n = _ndi.label(mask, structure=np.ones((3, 3), bool))
        return lab
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    k = 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0, x0]:
            continue
        k += 1
        lab[y0, x0] = k
        q = deque([(y0, x0)])
        while q:
            y, x = q.popleft()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = k
                        q.append((ny, nx))
    return lab


def fill_speckles(grid, min_free=4, passes=3):
    """Unknown cells with >= min_free free cells among their 8 neighbours become free (the same
    rule the frontier finder uses). SLAM leaves such holes between laser rays; without this
    they cut open floor into islands and reachable targets look unreachable."""
    free = grid == FREE
    unknown = grid == UNKNOWN
    h, w = grid.shape
    for _ in range(passes):
        p = np.pad(free, 1).astype(np.uint8)
        n = np.zeros((h, w), np.uint8)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    n += p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        fill = unknown & (n >= min_free)
        if not fill.any():
            break
        free |= fill
        unknown &= ~fill
    out = grid.copy()
    out[free & (grid == UNKNOWN)] = FREE
    return out


class GridFrame:
    """Geometry of one OccupancyGrid: origin, resolution, size."""
    def __init__(self, ox, oy, res, w, h):
        self.ox, self.oy, self.res, self.w, self.h = ox, oy, res, w, h

    def cell(self, x, y):
        return int(math.floor((y - self.oy) / self.res)), int(math.floor((x - self.ox) / self.res))

    def inside(self, r, c):
        return 0 <= r < self.h and 0 <= c < self.w

    def world(self, r, c):
        return self.ox + (c + 0.5) * self.res, self.oy + (r + 0.5) * self.res

    def same(self, o):
        return (o is not None and self.w == o.w and self.h == o.h and abs(self.ox - o.ox) < 1e-6
                and abs(self.oy - o.oy) < 1e-6 and abs(self.res - o.res) < 1e-9)


def realign(arr, old, new, fill=False):
    """Copy a per-cell array from an old grid frame into a new one (SLAM maps grow)."""
    out = np.full((new.h, new.w), fill, dtype=arr.dtype)
    dc = int(round((old.ox - new.ox) / new.res))
    dr = int(round((old.oy - new.oy) / new.res))
    r0, c0 = max(0, dr), max(0, dc)
    r1, c1 = min(new.h, dr + old.h), min(new.w, dc + old.w)
    if r1 > r0 and c1 > c0:
        out[r0:r1, c0:c1] = arr[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
    return out


# ------------------------------------------------------------------ passages (two-state CTMC)
class Passage:
    """A region of changeable cells, modelled as open <-> blocked with exponential holding
    times. Rates are estimated from observed time in each state and observed switches,
    with a Gamma prior worth `prior_n` pseudo-observations of the prior mean durations."""

    def __init__(self, pid, cells, t, blocked, prior_blocked=30.0, prior_open=60.0, prior_n=1.0):
        self.id = pid
        self.cells = cells                    # set of (r, c) in the current frame
        self.blocked = blocked
        self.t_state = t                      # when the current state began (as observed)
        self.t_last = t
        self.time_in = {True: 0.0, False: 0.0}
        self.switches = {True: 0, False: 0}   # number of exits FROM blocked / open
        self.prior = {True: prior_blocked, False: prior_open}
        self.prior_n = prior_n
        self.t_seen = t
        self.wait_spent = 0.0                 # time the explorer has spent waiting for it
        # v4 phantom filter: lidar endpoints seen on the passage (t, n) and when that last added
        # up to a confirmation; status = confirmed / unconfirmed / expired while blocked, None open
        self.hits = deque()
        self.t_confirmed = None
        self.status = None
        self.final_done = False               # its one final wait (stopping rule) is used up
        self.live_blocked = blocked           # v5: a live lidar hit on it in the last live_block_s
        self._arr = None                      # v5: (rows, cols) arrays of cells, cached

    def arr(self):
        if self._arr is None:
            rc = np.array(sorted(self.cells), dtype=int).reshape(-1, 2)
            self._arr = (rc[:, 0], rc[:, 1])
        return self._arr

    def set_cells(self, cells):
        self.cells = cells
        self._arr = None

    def rate_leave(self, blocked):
        """Posterior mean rate of leaving the state (1 / mean holding time)."""
        n = self.switches[blocked] + self.prior_n
        T = self.time_in[blocked] + self.prior_n * self.prior[blocked]
        return n / T

    def update(self, t, blocked, observed=True):
        dt = max(0.0, t - self.t_last)
        if observed:
            self.time_in[self.blocked] += dt
            self.t_seen = t
            if blocked != self.blocked:
                self.switches[self.blocked] += 1
                self.blocked = blocked
                self.t_state = t
        self.t_last = t

    def mean_blocked(self):
        """Learned mean blocked time (posterior mean holding time in 'blocked')."""
        return 1.0 / self.rate_leave(True)

    def mean_wait(self):
        """Expected remaining blocked time (memoryless): 1 / rate(blocked -> open)."""
        return 1.0 / self.rate_leave(True) if self.blocked else 0.0

    def p_open_after(self, delta):
        """Probability the passage is open delta seconds from now."""
        a = self.rate_leave(True)       # blocked -> open
        b = self.rate_leave(False)      # open -> blocked
        pi_open = a / (a + b)
        decay = math.exp(-(a + b) * max(0.0, delta))
        return pi_open * (1 - decay) if self.blocked else pi_open + (1 - pi_open) * decay

    def centroid(self, frame):
        rs = [r for r, _ in self.cells]
        cs = [c for _, c in self.cells]
        return frame.world(sum(rs) / len(rs), sum(cs) / len(cs))


# ------------------------------------------------------------------ moving obstacle tracker
class Track:
    def __init__(self, tid, x, y, t):
        self.id = tid
        self.x = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([0.05, 0.05, 1.0, 1.0])
        self.t = t
        self.hits = 1
        self.misses = 0

    def predict(self, t, q=0.5):
        dt = max(0.0, t - self.t)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * q
        self.t = t

    def correct(self, z, r=0.02):
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0.0]])
        S = H @ self.P @ H.T + np.eye(2) * r
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.hits += 1
        self.misses = 0

    @property
    def speed(self):
        return float(math.hypot(self.x[2], self.x[3]))


class Tracker:
    """Clusters lidar points that are not explained by the map and tracks them (CV Kalman)."""

    def __init__(self, cluster_dist=0.35, gate=0.8, max_misses=5, min_hits=3):
        self.tracks = []
        self.next_id = 1
        self.cluster_dist = cluster_dist
        self.gate = gate
        self.max_misses = max_misses
        self.min_hits = min_hits

    def cluster(self, pts):
        if len(pts) == 0:
            return []
        pts = np.asarray(pts)
        n = len(pts)
        seen = np.zeros(n, bool)
        out = []
        for i in range(n):
            if seen[i]:
                continue
            seen[i] = True
            q, members = [i], [i]
            while q:
                j = q.pop()
                d = np.hypot(pts[:, 0] - pts[j, 0], pts[:, 1] - pts[j, 1])
                nb = np.nonzero((d < self.cluster_dist) & ~seen)[0]
                seen[nb] = True
                q.extend(nb.tolist())
                members.extend(nb.tolist())
            if len(members) >= 2:
                out.append(pts[members].mean(axis=0))
        return out

    def update(self, pts, t):
        centres = self.cluster(pts)
        for tr in self.tracks:
            tr.predict(t)
        used = set()
        for tr in sorted(self.tracks, key=lambda k: -k.hits):
            best, bd = None, self.gate
            for k, c in enumerate(centres):
                if k in used:
                    continue
                d = math.hypot(c[0] - tr.x[0], c[1] - tr.x[1])
                if d < bd:
                    best, bd = k, d
            if best is None:
                tr.misses += 1
            else:
                used.add(best)
                tr.correct(centres[best])
        self.tracks = [tr for tr in self.tracks if tr.misses <= self.max_misses]
        for k, c in enumerate(centres):
            if k not in used:
                self.tracks.append(Track(self.next_id, c[0], c[1], t))
                self.next_id += 1

    def confirmed(self):
        return [tr for tr in self.tracks if tr.hits >= self.min_hits and tr.misses == 0]


# ------------------------------------------------------------------ the assessor
class FailureAware:
    def __init__(self, robot_radius=0.17, v_bar=0.3, prior_blocked=30.0, prior_open=60.0,
                 prior_n=1.0, sensor_range=7.0, max_wait=180.0, max_total_wait=300.0,
                 obstacle_clear_dist=0.9, stationary_wait=10.0, passage_merge=0.4,
                 min_free_obs=3, min_passage_cells=4, recent_s=2.0, trail_wait=3.0,
                 obstacle_max_wait=None, confirm_passages=False, confirm_hits=3,
                 confirm_window=2.0, confirm_valid=60.0, live_passages=False,
                 static_ratio=0.8, static_span=30.0, static_buffer=0.15, live_block_s=2.0,
                 passage_period=1.0):
        self.robot_radius = robot_radius
        self.v_bar = v_bar
        self.prior = (prior_blocked, prior_open, prior_n)
        self.sensor_range = sensor_range
        self.max_wait = max_wait
        self.max_total_wait = max_total_wait
        self.obstacle_clear_dist = obstacle_clear_dist
        self.stationary_wait = stationary_wait
        self.passage_merge = passage_merge
        self.min_free_obs = min_free_obs          # map updates a cell must be seen free
        self.min_passage_cells = min_passage_cells
        self.recent_s = recent_s          # a cell a laser beam crossed this recently is free now
        self.trail_wait = trail_wait      # prior blocked time for marks left by a moving obstacle
        # cap on a moving / standing obstacle's expected wait (None: same as max_wait, as before v4)
        self.obstacle_max_wait = max_wait if obstacle_max_wait is None else obstacle_max_wait
        # v4 phantom filter (FA only): a blocked passage counts as blocked only while confirmed:
        # >= confirm_hits lidar endpoints inside its cells (dilated 1 cell) within confirm_window
        # s, at most confirm_valid s ago. Unconfirmed / expired passages are removed from the
        # occupancy FA navigates on (occ_nav); the passage bookkeeping keeps the raw map (occ).
        self.confirm_passages = confirm_passages
        self.confirm_hits = confirm_hits
        self.confirm_window = confirm_window
        self.confirm_valid = confirm_valid
        self.phantom = None               # bool grid: cells of unconfirmed / expired passages
        self.occ_nav = None
        self.events = []                  # (t, status, passage): status changes, for the log
        self._pidx = None                 # (r, c) -> passages (cells dilated 1), for endpoints
        self.t_now = 0.0
        # v5 passages from live evidence (FA only; replaces SLAM 'changed' cells + confirmation):
        # per cell the last time a beam passed through it (seen_t) and ended in it (hit_t), how
        # many scans covered it (n_cover) and hit it (n_hit), first / last time covered.
        # changeable = seen free AND hit, and no STATIC cell within static_buffer m; static = hit
        # in >= static_ratio of the scans that covered it, covered over >= static_span s.
        # A passage is blocked only with a hit in the last live_block_s s; its cells then count
        # as occupied, an open passage's as free; any other SLAM mark is judged on the map alone.
        self.live_passages = live_passages
        self.static_ratio = static_ratio
        self.static_span = static_span
        self.static_buffer = static_buffer
        self.live_block_s = live_block_s
        self.passage_period = passage_period
        self.passage_ext = 0.1            # m, see _update_passages_live
        self.hit_t = self.n_cover = self.n_hit = self.t_cov_first = self.t_cov_last = None
        self.changeable = None
        self.open_mask = self.blocked_mask = None
        self.t_pass = -1e9
        self.seen_t = None
        self.t_scan = -1e9
        self.recent_obs = []              # (t, x, y) of tracked obstacles, last 10 s
        self.recent = None
        self.frame = None
        self.free_count = None
        self.ever_free = None
        self.grid = None
        self.passages = []
        self.next_pid = 1
        self.tracker = Tracker()
        self.live_pts = np.zeros((0, 2))
        self._cache = {}

    # -------------------------------------------------------------- inputs
    def update_map(self, grid, frame, t, robot_xy=None):
        """grid: int array (h, w) with -1 unknown, 0..100 occupancy."""
        if self.frame is not None and not frame.same(self.frame):
            self.free_count = realign(self.free_count, self.frame, frame, 0)
            self.seen_t = realign(self.seen_t, self.frame, frame, -1e9)
            if self.hit_t is not None:
                self.hit_t = realign(self.hit_t, self.frame, frame, -1e9)
                self.n_cover = realign(self.n_cover, self.frame, frame, 0)
                self.n_hit = realign(self.n_hit, self.frame, frame, 0)
                self.t_cov_first = realign(self.t_cov_first, self.frame, frame, -1e9)
                self.t_cov_last = realign(self.t_cov_last, self.frame, frame, -1e9)
            for p in self.passages:
                dr = int(round((self.frame.oy - frame.oy) / frame.res))
                dc = int(round((self.frame.ox - frame.ox) / frame.res))
                p.set_cells({(r + dr, c + dc) for r, c in p.cells})
        if self.free_count is None:
            self.free_count = np.zeros(grid.shape, np.uint16)
            self.seen_t = np.full(grid.shape, -1e9, np.float64)
        if self.live_passages and self.hit_t is None:
            self.hit_t = np.full(grid.shape, -1e9, np.float64)
            self.n_cover = np.zeros(grid.shape, np.int32)
            self.n_hit = np.zeros(grid.shape, np.int32)
            self.t_cov_first = np.full(grid.shape, -1e9, np.float64)
            self.t_cov_last = np.full(grid.shape, -1e9, np.float64)
        self.frame = frame
        self.t_now = max(self.t_now, t)
        grid = fill_speckles(grid)
        self.grid = grid
        free = grid == FREE
        # SLAM wall edges flicker between free and occupied; only cells seen free on several
        # map updates count as 'ever free', so walls are not mistaken for doors
        self.free_count = np.minimum(self.free_count + free, 60000).astype(np.uint16)
        self.ever_free = self.free_count >= self.min_free_obs
        self.occ_map = grid >= OCC_THRESHOLD
        self._apply_recent()
        if self.live_passages:
            self._update_passages_live(t)
        else:
            self._update_passages(t, robot_xy)
        self._pidx = None
        self._update_phantom(t)
        self._cache = {}

    def _apply_recent(self):
        """Occupancy as the robot sees it right now: SLAM's occupied cells, minus any cell a
        laser beam passed through in the last recent_s seconds. SLAM is slow to erase a person
        who walked past or a door that opened; the live beams are not."""
        self.recent = (self.seen_t > -1e8) & ((self.t_scan - self.seen_t) <= self.recent_s)
        self.occ = self.occ_map & ~self.recent
        self.changed = self.occ & self.ever_free     # blocked now, free before
        self._nav_occ()

    def _nav_occ(self):
        if self.live_passages:
            occ = self.occ
            if self.open_mask is not None and self.open_mask.shape == occ.shape:
                occ = (occ & ~self.open_mask) | self.blocked_mask
            self.occ_nav = occ
        elif self.phantom is not None and self.phantom.shape == self.occ.shape:
            self.occ_nav = self.occ & ~self.phantom
        else:
            self.occ_nav = self.occ

    # -------------------------------------------------------------- v5 live-evidence passages
    def _static(self):
        cov = self.n_cover
        return (cov > 0) & (self.n_hit >= self.static_ratio * cov) & \
            (self.t_cov_last - self.t_cov_first >= self.static_span)

    def _update_passages_live(self, t):
        """Recompute the changeable cells and the passages from them (map updates and at most
        every passage_period s from scans), then their blocked state."""
        if self.hit_t is None or self.frame is None:
            return
        self.t_pass = t
        self._cache.pop('optimistic', None)
        f = self.frame
        seen = (self.seen_t > -1e8) & ~dilate(self._static(), self.static_buffer / f.res + 1e-6)
        core = seen & (self.hit_t > -1e8)
        # the lidar hits only the near face of a door / box; the rest of SLAM's mark of the same
        # object (within passage_ext m of a hit cell) is part of the passage if the lidar has seen
        # it free (else a cleared passage would keep a 1-cell wall behind it)
        ch = core | (dilate(core, self.passage_ext / f.res) & seen)
        self.changeable = ch
        merge = max(1, int(round(self.passage_merge / f.res)))
        comps = {}
        if ch.any():
            lab = label(dilate(ch, merge))
            rr, cc = np.nonzero(ch)
            for r, c, k in zip(rr.tolist(), cc.tolist(), lab[rr, cc].tolist()):
                comps.setdefault(k, set()).add((r, c))
            comps = {k: v for k, v in comps.items() if len(v) >= self.min_passage_cells}
        matched = set()
        keep = []
        for p in self.passages:
            cells = {rc for rc in p.cells if f.inside(*rc) and ch[rc]}
            for k, cs in comps.items():
                if k not in matched and cs & (cells or p.cells):
                    matched.add(k)
                    cells |= cs
            if len(cells) >= self.min_passage_cells:
                if cells != p.cells:
                    p.set_cells(cells)
                keep.append(p)
        self.passages = keep
        movers = [tr for tr in self.tracker.confirmed() if tr.speed > 0.1]
        for k, cs in comps.items():
            if k in matched:
                continue
            rows = np.array([r for r, _ in cs])
            cols = np.array([c for _, c in cs])
            hit = bool((self.hit_t[rows, cols] >= t - self.live_block_s).any())
            p = Passage(self.next_pid, cs, t, hit, *self.prior)
            p.live_blocked = hit
            cx, cy = p.centroid(f)
            if any(math.hypot(tr.x[0] - cx, tr.x[1] - cy) < 1.0 for tr in movers):
                p.prior[True] = self.trail_wait
                p.trail = True
            self.passages.append(p)
            self.events.append((t, 'new', p))
            self.next_pid += 1
        self._pidx = None
        self._update_live_blocked(t)

    def _update_live_blocked(self, t):
        """Blocked = a live hit in the last live_block_s s. The open / blocked model learns only
        while the lidar covers the passage (a cell covered in the last live_block_s s)."""
        f = self.frame
        om = np.zeros((f.h, f.w), bool)
        bm = np.zeros((f.h, f.w), bool)
        for p in self.passages:
            r, c = p.arr()
            ok = (r >= 0) & (r < f.h) & (c >= 0) & (c < f.w)
            r, c = r[ok], c[ok]
            hit = bool(len(r)) and bool((self.hit_t[r, c] >= t - self.live_block_s).any())
            seen = bool(len(r)) and bool((self.t_cov_last[r, c] >= t - self.live_block_s).any())
            p.update(t, hit, observed=seen)
            if hit != p.live_blocked or p.status is None:
                p.live_blocked = hit
                st = 'blocked' if hit else 'open'
                if p.status is not None or hit:
                    self.events.append((t, st, p))
                p.status = st
            (bm if hit else om)[r, c] = True
        self.open_mask, self.blocked_mask = om, bm
        if self.occ is not None and self.occ.shape == om.shape:
            self._nav_occ()

    def is_blocked(self, p):
        """Does passage p block targets now? v5: live hit in the last live_block_s s; v4: blocked
        and confirmed; v3: blocked."""
        if self.live_passages:
            return p.live_blocked
        return p.blocked and not self.is_phantom(p)

    def final_wait_ok(self, p):
        """May passage p get a final wait (stopping rule)? v4: only if confirmed."""
        return p.status == 'confirmed' if self.confirm_passages else True

    # -------------------------------------------------------------- v4 passage confirmation
    def _passage_index(self):
        if self._pidx is None:
            f = self.frame
            idx = {}
            for p in self.passages:
                for r, c in p.cells:
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            rc = (r + dr, c + dc)
                            if f.inside(*rc):
                                lst = idx.setdefault(rc, [])
                                if not lst or lst[-1] is not p:
                                    lst.append(p)
            self._pidx = idx
        return self._pidx

    def _confirm(self, rr, cc, t):
        """Count lidar endpoints (cells rr, cc) on each passage; confirm passages with enough
        endpoints in the last confirm_window seconds."""
        if not self.confirm_passages or not self.passages:
            return
        idx = self._passage_index()
        counts = {}
        for rc in zip(rr.tolist(), cc.tolist()):
            for p in idx.get(rc, ()):
                counts[p.id] = counts.get(p.id, 0) + 1
        for p in self.passages:
            n = counts.get(p.id, 0)
            if n:
                p.hits.append((t, n))
            while p.hits and t - p.hits[0][0] > self.confirm_window:
                p.hits.popleft()
            if sum(k for _, k in p.hits) >= self.confirm_hits:
                p.t_confirmed = t
        self._update_phantom(t)

    def is_phantom(self, p):
        return self.confirm_passages and p.blocked and p.status in ('unconfirmed', 'expired')

    def _update_phantom(self, t):
        """Status of every passage (confirmed / unconfirmed / expired while blocked, None while
        open); status changes go to self.events; phantom = cells of the unconfirmed / expired."""
        if not self.confirm_passages or self.frame is None:
            return
        f = self.frame
        mask = np.zeros((f.h, f.w), bool)
        for p in self.passages:
            if not p.blocked:
                st = None
            elif p.t_confirmed is not None and t - p.t_confirmed <= self.confirm_valid:
                st = 'confirmed'
            else:
                st = 'expired' if p.t_confirmed is not None else 'unconfirmed'
            if st != p.status:
                p.status = st
                if st is not None:
                    self.events.append((t, st, p))
            if st in ('unconfirmed', 'expired'):
                for rc in p.cells:
                    if f.inside(*rc):
                        mask[rc] = True
        self.phantom = mask
        if self.occ is not None and self.occ.shape == mask.shape:
            self._nav_occ()

    def _free_now(self):
        """Free as the robot sees it now: SLAM free, cells the lidar just saw through, and the
        cells of unconfirmed / expired passages (v4) or of open passages (v5)."""
        free = (self.grid == FREE) | self.recent
        if self.live_passages:
            if self.open_mask is not None and self.open_mask.shape == free.shape:
                free = free | self.open_mask
        elif self.phantom is not None and self.phantom.shape == free.shape:
            free = free | self.phantom
        return free

    def drain_events(self):
        ev, self.events = self.events, []
        return ev

    def _raycast(self, origin, pts, t, margin=0.1):
        """Mark every cell inside the area the scan has just seen as free at time t.

        A cell counts as seen free if it is nearer than the returns of the beams on both sides
        of its bearing (minus a margin). Filling the whole fan, not just the cells under each
        beam, matters: 1 degree apart, beams leave unswept strips 7 cm wide at 4 m, enough
        for a stale mark to keep blocking a corridor. Gaps with no return (beyond range) are
        not cleared."""
        f = self.frame
        ox, oy = origin
        d = np.hypot(pts[:, 0] - ox, pts[:, 1] - oy)
        ang = np.arctan2(pts[:, 1] - oy, pts[:, 0] - ox)
        order = np.argsort(ang)
        ang, d = ang[order], d[order]
        n = len(ang)
        if n < 3:
            return
        step = float(np.median(np.diff(ang)))
        R = float(d.max())
        r0, c0 = f.cell(ox - R, oy - R)
        r1, c1 = f.cell(ox + R, oy + R)
        r0, c0 = max(0, r0), max(0, c0)
        r1, c1 = min(f.h - 1, r1), min(f.w - 1, c1)
        if r1 <= r0 or c1 <= c0:
            return
        ys = f.oy + (np.arange(r0, r1 + 1) + 0.5) * f.res
        xs = f.ox + (np.arange(c0, c1 + 1) + 0.5) * f.res
        X, Y = np.meshgrid(xs, ys)
        rho = np.hypot(X - ox, Y - oy)
        th = np.arctan2(Y - oy, X - ox)
        hi = np.searchsorted(ang, th) % n
        lo = (hi - 1) % n
        gap_lo = np.mod(th - ang[lo], 2 * np.pi)
        gap_hi = np.mod(ang[hi] - th, 2 * np.pi)
        between = (gap_lo <= 1.6 * step) & (gap_hi <= 1.6 * step)
        seen = between & (rho < np.minimum(d[lo], d[hi]) - margin)
        sub = self.seen_t[r0:r1 + 1, c0:c1 + 1]
        sub[seen] = t
        if self.live_passages and self.hit_t is not None:
            hr = np.floor((pts[:, 1] - f.oy) / f.res).astype(int) - r0
            hc = np.floor((pts[:, 0] - f.ox) / f.res).astype(int) - c0
            ok = (hr >= 0) & (hr < seen.shape[0]) & (hc >= 0) & (hc < seen.shape[1])
            hit = np.zeros_like(seen)
            hit[hr[ok], hc[ok]] = True
            cov = seen | hit
            win = (slice(r0, r1 + 1), slice(c0, c1 + 1))
            self.n_cover[win] += cov
            self.n_hit[win] += hit
            tf = self.t_cov_first[win]
            tf[cov & (tf < -1e8)] = t
            self.t_cov_last[win][cov] = t
            self.hit_t[win][hit] = t

    def update_scan(self, pts_world, t, origin=None):
        """Lidar points in the map frame (origin = sensor position). Beams clear the cells they
        cross; points on cells the map calls free are 'unexplained' (moving or new obstacles)
        and feed the tracker and the live reachability view."""
        keep = ('near_occ', 'optimistic')
        if self.frame is None or len(pts_world) == 0:
            self.live_pts = np.zeros((0, 2))
            self.tracker.update([], t)
            self._cache = {k: v for k, v in self._cache.items() if k in keep}
            return
        pts = np.asarray(pts_world)
        if origin is not None:
            self._raycast(origin, pts, t)
            self.t_scan = t
            if self.live_passages:
                if t - self.t_pass >= self.passage_period:
                    self._update_passages_live(t)
                elif self.passages:
                    self._update_live_blocked(t)
            self._apply_recent()
        f = self.frame
        self.t_now = max(self.t_now, t)
        rr = np.floor((pts[:, 1] - f.oy) / f.res).astype(int)
        cc = np.floor((pts[:, 0] - f.ox) / f.res).astype(int)
        ok = (rr >= 0) & (rr < f.h) & (cc >= 0) & (cc < f.w)
        pts, rr, cc = pts[ok], rr[ok], cc[ok]
        self._confirm(rr, cc, t)
        near_occ = self._near_occupied()
        unexplained = ~near_occ[rr, cc] & (self.grid[rr, cc] == FREE)
        self.live_pts = pts[unexplained]
        self.tracker.update(self.live_pts, t)
        self.recent_obs = [o for o in self.recent_obs if t - o[0] <= 10.0] + \
            [(t, tr.x[0], tr.x[1]) for tr in self.tracker.confirmed()]
        # only the optimistic view ignores the live scan
        self._cache = {k: v for k, v in self._cache.items() if k in keep}

    def _near_occupied(self):
        if 'near_occ' not in self._cache:
            self._cache['near_occ'] = dilate(self.occ_map, 2)   # within 0.1 m of the map's walls
        return self._cache['near_occ']

    # -------------------------------------------------------------- passages
    def _update_passages(self, t, robot_xy):
        f = self.frame
        merge = max(1, int(round(self.passage_merge / f.res)))
        lab = label(dilate(self.changed, merge)) if self.changed.any() else np.zeros(self.changed.shape, int)
        comps = {}
        if self.changed.any():
            for r, c in zip(*np.nonzero(self.changed)):
                comps.setdefault(int(lab[r, c]), set()).add((int(r), int(c)))
            comps = {k: v for k, v in comps.items() if len(v) >= self.min_passage_cells}
        matched = set()
        for p in self.passages:
            # a passage is blocked now if any of its cells are occupied now
            blocked_cells = {rc for rc in p.cells if f.inside(*rc) and self.occ[rc]}
            observed = True
            if robot_xy is not None:
                cx, cy = p.centroid(f)
                observed = math.hypot(cx - robot_xy[0], cy - robot_xy[1]) <= self.sensor_range
            for k, cells in comps.items():
                if k not in matched and cells & p.cells:
                    matched.add(k)
                    p.set_cells(p.cells | cells)
            p.update(t, bool(blocked_cells), observed)
        movers = [tr for tr in self.tracker.confirmed() if tr.speed > 0.1]
        for k, cells in comps.items():
            if k not in matched:
                p = Passage(self.next_pid, cells, t, True, *self.prior)
                cx, cy = p.centroid(f)
                if any(math.hypot(tr.x[0] - cx, tr.x[1] - cy) < 1.0 for tr in movers):
                    p.prior[True] = self.trail_wait     # a moving obstacle's trail: clears fast
                    p.trail = True
                self.passages.append(p)
                self.next_pid += 1
        # forget passages that have stayed open for a long time (a person who walked past)
        self.passages = [p for p in self.passages if p.blocked or t - p.t_state < 300.0]

    # -------------------------------------------------------------- reachability
    def _traversable(self, kind):
        """kind: current | optimistic | live."""
        if kind in self._cache:
            return self._cache[kind]
        rad = self.robot_radius / self.frame.res
        if kind == 'optimistic':
            blocked = self.occ & ~self.ever_free
            free = (self.grid == FREE) | self.ever_free
            if self.live_passages and self.changeable is not None \
                    and self.changeable.shape == free.shape:
                blocked = blocked & ~self.changeable     # passages: seen free by the lidar
                free = free | self.changeable
        else:
            blocked = self.occ_nav.copy()
            free = self._free_now()
            if kind == 'live' and len(self.live_pts):
                f = self.frame
                rr = np.floor((self.live_pts[:, 1] - f.oy) / f.res).astype(int)
                cc = np.floor((self.live_pts[:, 0] - f.ox) / f.res).astype(int)
                # live_pts were cut to the map frame of their scan; the map (frame) may have
                # changed since (dev4 doors FA_03, 30 Nov: IndexError killed the explorer)
                ok = (rr >= 0) & (rr < f.h) & (cc >= 0) & (cc < f.w)
                blocked[rr[ok], cc[ok]] = True
        trav = free & ~dilate(blocked, rad)
        self._cache[kind] = (trav, label(trav))
        return self._cache[kind]

    def _start_label(self, lab, trav, robot_xy, search=0.4):
        r0, c0 = self.frame.cell(*robot_xy)
        k = int(math.ceil(search / self.frame.res))
        best, bd = 0, None
        for dr in range(-k, k + 1):
            for dc in range(-k, k + 1):
                r, c = r0 + dr, c0 + dc
                if self.frame.inside(r, c) and trav[r, c]:
                    d = dr * dr + dc * dc
                    if bd is None or d < bd:
                        best, bd = int(lab[r, c]), d
        return best

    def _goal_labels(self, lab, trav, goal_xy, search=0.35):
        """Labels of traversable cells near the goal (the goal cell itself may be inflated)."""
        r0, c0 = self.frame.cell(*goal_xy)
        k = int(math.ceil(search / self.frame.res))
        out = set()
        for dr in range(-k, k + 1):
            for dc in range(-k, k + 1):
                r, c = r0 + dr, c0 + dc
                if self.frame.inside(r, c) and trav[r, c] and dr * dr + dc * dc <= k * k:
                    out.add(int(lab[r, c]))
        return out

    def reachable(self, kind, robot_xy, goal_xy):
        trav, lab = self._traversable(kind)
        s = self._start_label(lab, trav, robot_xy)
        return s != 0 and s in self._goal_labels(lab, trav, goal_xy)

    # -------------------------------------------------------------- assessment
    def blocking_passages(self, robot_xy, goal_xy):
        """Blocked passages whose opening alone would make the goal reachable."""
        trav, lab = self._traversable('current')
        s = self._start_label(lab, trav, robot_xy)
        out = []
        rad = self.robot_radius / self.frame.res
        for p in self.passages:
            if not self.is_blocked(p):
                continue
            occ = self.occ_nav.copy()
            for rc in p.cells:
                if self.frame.inside(*rc):
                    occ[rc] = False
            free = self._free_now()
            for rc in p.cells:
                if self.frame.inside(*rc):
                    free[rc] = True
            t2 = free & ~dilate(occ, rad)
            l2 = label(t2)
            s2 = self._start_label(l2, t2, robot_xy)
            if s2 and s2 in self._goal_labels(l2, t2, goal_xy):
                out.append(p)
        return out

    def obstacle_wait(self, robot_xy, goal_xy, band=1.0, horizon=60.0, step=0.5):
        """Expected time until tracked obstacles near the robot-goal segment are out of the way.

        Each confirmed track is projected forward with its estimated velocity; it is out of the
        way once it is more than `band` metres from the segment or past either end. A person
        crossing the path clears in a few seconds; one walking along it, towards the goal,
        can take much longer, which a fixed 'clear distance / speed' rule would miss."""
        (x0, y0), (x1, y1) = robot_xy, goal_xy
        L2 = (x1 - x0) ** 2 + (y1 - y0) ** 2 or 1e-6

        def in_way(px, py):
            u = ((px - x0) * (x1 - x0) + (py - y0) * (y1 - y0)) / L2
            if u < 0.0 or u > 1.0:
                return False
            return math.hypot(px - (x0 + u * (x1 - x0)), py - (y0 + u * (y1 - y0))) <= band

        waits = []
        for tr in self.tracker.confirmed():
            px, py, vx, vy = tr.x
            if not in_way(px, py):
                continue
            if tr.speed < 0.05:
                waits.append(self.stationary_wait)
                continue
            t = step
            while t <= horizon and in_way(px + vx * t, py + vy * t):
                t += step
            waits.append(t)
        return min(max(waits), self.obstacle_max_wait) if waits else self.stationary_wait

    def assess(self, robot_xy, goal_xy):
        """How the explorer should treat a candidate before dispatching it.

        Returns dict(kind, wait, p_open, passages):
          kind  'open'             reachable now: dispatch normally
                'blocked_passage'  behind a changeable region that is blocked now
                'blocked_obstacle' blocked by obstacles the lidar sees right now
                'geometric'        never reachable on what has been observed: skip
                'given_up'         blocked for longer than the waiting budget allows: skip
          wait  expected waiting time (s) before the target can be reached
        """
        key = ('assess', round(goal_xy[0], 2), round(goal_xy[1], 2))
        if key in self._cache:
            return self._cache[key]
        if not self.reachable('optimistic', robot_xy, goal_xy):
            res = dict(kind='geometric', wait=math.inf, p_open=0.0, passages=[])
        elif self.reachable('current', robot_xy, goal_xy):
            if self.reachable('live', robot_xy, goal_xy):
                res = dict(kind='open', wait=0.0, p_open=1.0, passages=[])
            else:
                w = self.obstacle_wait(robot_xy, goal_xy)
                res = dict(kind='blocked_obstacle', wait=w, p_open=0.0, passages=[])
        else:
            ps = self.blocking_passages(robot_xy, goal_xy)
            if not ps:
                # several passages together block it, or the map is mid-update: use the
                # most optimistic of the blocked passages nearby
                ps = [p for p in self.passages if self.is_blocked(p)] or []
            if not ps and (self.confirm_passages or self.live_passages):
                # v4: no confirmed passage in the way: judged on the map alone (phantom
                # passages are already left out of the current view), so never waited for
                res = dict(kind='geometric', wait=math.inf, p_open=0.0, passages=[])
            elif ps and all(p.wait_spent < self.max_total_wait for p in ps):
                raw = min(p.mean_wait() for p in ps)
                w = min(raw, self.max_wait)
                d = math.hypot(goal_xy[0] - robot_xy[0], goal_xy[1] - robot_xy[1])
                res = dict(kind='blocked_passage', wait=w, wait_raw=raw,
                           p_open=max(p.p_open_after(d / self.v_bar) for p in ps), passages=ps)
            else:
                res = dict(kind='given_up', wait=math.inf, p_open=0.0, passages=ps)
        self._cache[key] = res
        return res

    def classify_failure(self, robot_xy, goal_xy):
        """Cause of a navigation failure, judged on the map and scan at the moment it happened."""
        if not self.reachable('optimistic', robot_xy, goal_xy):
            return 'geometric'
        if not self.reachable('current', robot_xy, goal_xy):
            return 'dynamic_passage'
        if not self.reachable('live', robot_xy, goal_xy):
            return 'dynamic_obstacle'
        # a person who stood in the way a few seconds ago, and has since moved, still caused it
        (x0, y0), (x1, y1) = robot_xy, goal_xy
        L2 = (x1 - x0) ** 2 + (y1 - y0) ** 2 or 1e-6
        for _, px, py in self.recent_obs:
            u = max(0.0, min(1.0, ((px - x0) * (x1 - x0) + (py - y0) * (y1 - y0)) / L2))
            if math.hypot(px - (x0 + u * (x1 - x0)), py - (y0 + u * (y1 - y0))) < 0.8:
                return 'dynamic_obstacle'
        return 'controller'

    def line_of_sight(self, a_xy, b_xy, ignore=None):
        """True if no occupied cell (map walls, minus what the live scan has just seen through)
        lies on the straight segment a-b. Unknown cells do not block: what matters is that a
        robot standing at a could see b, not that the space between is mapped. ignore: bool grid
        of cells that do not block (the passage itself, when looking at a closed door)."""
        f = self.frame
        d = math.hypot(b_xy[0] - a_xy[0], b_xy[1] - a_xy[1])
        n = max(2, int(math.ceil(d / (f.res * 0.5))) + 1)
        xs = np.linspace(a_xy[0], b_xy[0], n)
        ys = np.linspace(a_xy[1], b_xy[1], n)
        rr = np.floor((ys - f.oy) / f.res).astype(int)
        cc = np.floor((xs - f.ox) / f.res).astype(int)
        ok = (rr >= 0) & (rr < f.h) & (cc >= 0) & (cc < f.w)
        hit = self.occ_nav[rr[ok], cc[ok]]
        if ignore is not None:
            hit = hit & ~ignore[rr[ok], cc[ok]]
        return not hit.any()

    def _parking(self, robot_xy, goal_xy, clearance, search, min_dist=0.0, max_checks=400):
        """Cells with `clearance` to every obstacle that the robot can reach now (current view,
        robot radius), within `search` m of goal_xy (at least min_dist away), nearest first,
        that can SEE goal_xy (line of sight). Nearest such point, or None.
        Reachability is judged with the robot's radius, the clearance only at the parking cell:
        judging both with the clearance (as before 30 Nov) cut the robot off at every doorway
        narrower than ~0.8 m on SLAM's map, so from inside a room every frontier outside it was
        'no_safe_goal' (final evaluation, doors FA_04: 16 such rejections)."""
        key = ('safe', clearance)
        if key not in self._cache:
            free = self._free_now()
            self._cache[key] = free & ~dilate(self.occ_nav, clearance / self.frame.res)
        roomy = self._cache[key]
        trav, lab = self._traversable('current')
        s = self._start_label(lab, trav, robot_xy)
        if s == 0:
            return None
        gr, gc = self.frame.cell(*goal_xy)
        k = int(math.ceil(search / self.frame.res))
        r0, r1 = max(0, gr - k), min(self.frame.h, gr + k + 1)
        c0, c1 = max(0, gc - k), min(self.frame.w, gc + k + 1)
        rows, cols = np.nonzero((lab[r0:r1, c0:c1] == s) & roomy[r0:r1, c0:c1])
        if len(rows) == 0:
            return None
        rows, cols = rows + r0, cols + c0
        d2 = (rows - gr) ** 2 + (cols - gc) ** 2
        kmin = min_dist / self.frame.res
        keep = (d2 <= k * k) & (d2 >= kmin * kmin)
        rows, cols, d2 = rows[keep], cols[keep], d2[keep]
        for i in np.argsort(d2, kind='stable')[:max_checks]:
            p = self.frame.world(rows[i], cols[i])
            if self.line_of_sight(p, goal_xy):
                return p
        return None

    def safe_goal(self, robot_xy, goal_xy, clearance=0.35, search=0.8):
        """The point nearest to goal_xy that the robot can reach now with at least `clearance`
        to every obstacle, within `search` metres, and from which goal_xy can be seen; None if
        there is none. Frontier cells often sit right on a wall or doorway line, where the robot
        can never park its body. Without the line-of-sight test the nearest such point can lie
        on the far side of a thin wall (final evaluation, doors FA_03: frontier in the corridor,
        parking spot in the room below; reached twice, never saw it, region excluded)."""
        return self._parking(robot_xy, goal_xy, clearance, search)

    def wait_spot(self, robot_xy, passage, max_dist=2.0, min_dist=0.6,
                  clearances=(0.35, 0.25)):
        """v4: where to wait for a blocked passage: a cell the robot can reach now (live view)
        with clearance to obstacles, within max_dist m of the passage centroid (at least
        min_dist, so the robot does not stand in the doorway), that can SEE the passage (line of
        sight to its centroid, the passage's own cells not blocking). Nearest to the passage
        first; a smaller clearance is tried if none has the first. None if there is no such cell.
        (The old staging point, the reachable cell nearest the FRONTIER, can be far from the
        passage or behind a wall from it, so the robot could not see the door open.)"""
        f = self.frame
        cx, cy = passage.centroid(f)
        ign = np.zeros((f.h, f.w), bool)
        for r, c in passage.cells:
            if f.inside(r, c):
                ign[r, c] = True
        ign = dilate(ign, 1)
        trav, lab = self._traversable('live')
        s = self._start_label(lab, trav, robot_xy)
        if s == 0:
            return None
        gr, gc = f.cell(cx, cy)
        k = int(math.ceil(max_dist / f.res))
        r0, r1 = max(0, gr - k), min(f.h, gr + k + 1)
        c0, c1 = max(0, gc - k), min(f.w, gc + k + 1)
        for clearance in clearances:
            key = ('safe', clearance)
            if key not in self._cache:
                free = self._free_now()
                self._cache[key] = free & ~dilate(self.occ_nav, clearance / f.res)
            roomy = self._cache[key]
            rows, cols = np.nonzero((lab[r0:r1, c0:c1] == s) & roomy[r0:r1, c0:c1])
            if len(rows) == 0:
                continue
            rows, cols = rows + r0, cols + c0
            xs = f.ox + (cols + 0.5) * f.res
            ys = f.oy + (rows + 0.5) * f.res
            d = np.hypot(xs - cx, ys - cy)
            keep = (d <= max_dist) & (d >= min_dist)
            for i in np.nonzero(keep)[0][np.argsort(d[keep], kind='stable')][:400]:
                p = (float(xs[i]), float(ys[i]))
                if self.line_of_sight(p, (cx, cy), ignore=ign):
                    return p
        return None

    def approach_goal(self, robot_xy, goal_xy, clearance=0.35, max_dist=3.0, min_gain=0.5):
        """For a frontier rejected on the current map (geometric / no safe parking spot) that the
        robot has only seen from afar: the reachable point nearest to it, within max_dist, that
        can see it, if that point is at least min_gain m nearer to it than the robot is now.
        Far away the lidar leaves thin rays with unknown cells between them, so the frontier
        looks cut off or too tight although driving closer would map it (final evaluation, doors
        FA_04: every frontier at the corridor end rejected, never approached). None if there is
        no such point (e.g. the frontier lies beyond a wall)."""
        p = self._parking(robot_xy, goal_xy, clearance, max_dist)
        if p is None:
            return None
        d_now = math.hypot(goal_xy[0] - robot_xy[0], goal_xy[1] - robot_xy[1])
        if math.hypot(goal_xy[0] - p[0], goal_xy[1] - p[1]) > d_now - min_gain:
            return None
        return p

    def escape_point(self, robot_xy, max_dist=1.0, step=0.05, max_clear=0.6):
        """Where to drive straight to when Nav2 refuses every goal from robot_xy (it thinks the
        robot is boxed in: usually the robot is pressed against a wall, a door or a person, and
        its own costmap holds stale marks around it). Returns the point within max_dist with the
        most clearance (map walls + live scan obstacles) that the robot can reach on a straight
        line keeping robot_radius clearance, or None if nothing is clearly better than here."""
        f = self.frame
        blocked = self.occ.copy()
        if len(self.live_pts):
            rr = np.floor((self.live_pts[:, 1] - f.oy) / f.res).astype(int)
            cc = np.floor((self.live_pts[:, 0] - f.ox) / f.res).astype(int)
            ok = (rr >= 0) & (rr < f.h) & (cc >= 0) & (cc < f.w)
            blocked[rr[ok], cc[ok]] = True
        free = (self.grid == FREE) | self.recent
        k = int(math.ceil(max_dist / f.res))
        r0, c0 = f.cell(*robot_xy)
        ra, rb = max(0, r0 - k - 1), min(f.h, r0 + k + 2)
        ca, cb = max(0, c0 - k - 1), min(f.w, c0 + k + 2)
        pad = int(math.ceil(max_clear / f.res)) + 1
        pa, pb = max(0, ra - pad), min(f.h, rb + pad)
        qa, qb = max(0, ca - pad), min(f.w, cb + pad)
        sub = blocked[pa:pb, qa:qb]
        clear = np.zeros(sub.shape)                      # clearance, in steps of `step`
        radii = np.arange(step, max_clear + 1e-9, step)
        for rad in radii:
            clear[~dilate(sub, rad / f.res)] = rad
        clear = clear[ra - pa:rb - pa, ca - qa:cb - qa]
        fr = free[ra:rb, ca:cb]

        def c_at(x, y):
            r, c = f.cell(x, y)
            r, c = r - ra, c - ca
            if 0 <= r < clear.shape[0] and 0 <= c < clear.shape[1]:
                return clear[r, c]
            return 0.0

        here = c_at(*robot_xy)
        need = self.robot_radius - 1e-9
        best, bc, bd = None, here + 2 * step - 1e-9, None
        rows, cols = np.nonzero(fr & (clear >= max(need, bc)))
        for r, c in zip(rows, cols):
            x, y = f.world(r + ra, c + ca)
            d = math.hypot(x - robot_xy[0], y - robot_xy[1])
            if d > max_dist or d < 0.15:
                continue
            cv = clear[r, c]
            if best is not None and (cv < bc or (cv == bc and d >= bd)):
                continue
            # the straight line must keep the robot's radius clear, except right next to the
            # start, where the robot already is
            n = int(math.ceil(d / (f.res / 2)))
            ok = all(c_at(robot_xy[0] + (x - robot_xy[0]) * i / n,
                          robot_xy[1] + (y - robot_xy[1]) * i / n) >= need
                     for i in range(1, n + 1) if d * i / n > 0.15)
            if ok:
                best, bc, bd = (x, y), cv, d
        return best

    # rank of an assessment when choosing a frontier's goal point (lower is better)
    _RANK = {'open': 0, 'blocked_obstacle': 1, 'blocked_passage': 1, 'no_safe_goal': 2,
             'given_up': 3, 'geometric': 4}

    def frontier_goal(self, robot_xy, pts, spacing=0.3, max_n=10, skip=None):
        """Goal point for a frontier cluster: pts = its cells (world x, y), ordered by distance
        to the cluster centroid (first = the usual point). Testing only the first point rejects
        a whole frontier when that point sits on a door jamb or a wall line (no traversable cell
        within the goal search radius), although the doorway next to it is open. Up to max_n
        cells, at least `spacing` apart, are assessed; the best kind wins (open with a safe
        parking spot > blocked (lower wait first) > open without one > given_up > geometric),
        ties going to the cell nearest the centroid. skip(x, y) -> True drops a point (excluded
        regions). Returns (x, y, info) with info as assess() plus 'goal' for an open point, or
        kind 'no_safe_goal'; None if every point was skipped."""
        best, chosen = None, []
        for x, y in pts:
            if len(chosen) >= max_n:
                break
            if any((x - a) ** 2 + (y - b) ** 2 < spacing ** 2 for a, b in chosen):
                continue
            chosen.append((x, y))
            if skip is not None and skip(x, y):
                continue
            info = self.assess(robot_xy, (x, y))
            if info['kind'] == 'open':
                g = self.safe_goal(robot_xy, (x, y))
                info = dict(info, goal=g) if g is not None else dict(info, kind='no_safe_goal')
            key = (self._RANK[info['kind']], info['wait'] if math.isfinite(info['wait']) else 0)
            if best is None or key < best[0]:
                best = (key, x, y, info)
                if key[0] == 0:
                    break
        return None if best is None else best[1:]

    def effective_distance(self, d, wait):
        return d + self.v_bar * wait
