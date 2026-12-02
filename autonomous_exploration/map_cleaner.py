"""
Stale-mark cleaning for Nav2's global costmap (pure numpy, no ROS; used by map_cleaner_node).

SLAM Toolbox keeps occupied marks of things that have moved: the outline of a person who stood
somewhere, a door panel after the door opened. Nav2's global costmap is the SLAM map plus
inflation, so such a mark stays a wall for the planner (doorways "closed" that are open, the
robot's own cell inside a person's old outline -> every plan fails). Confirmed on 29 Nov from
costmap dumps (tools/analyze_refusals.py).

MapCleaner republishes the SLAM map with one change: an occupied cell is set free if the lidar
has seen through it (or the robot has stood on it) more recently than any beam has ended in it.
Nothing is ever added, unknown cells stay unknown, and a cell is re-marked as soon as a beam
ends on it again (a door that closes again, a person who comes back). Used for every method,
so the baselines and FA plan on the same map.
"""
import math

import numpy as np

OCC = 65                     # SLAM cells >= this are occupied (nav2 occupied_thresh 0.65)


class Frame:
    def __init__(self, ox, oy, res, w, h):
        self.ox, self.oy, self.res, self.w, self.h = ox, oy, res, w, h

    def cell(self, x, y):
        return int(math.floor((y - self.oy) / self.res)), int(math.floor((x - self.ox) / self.res))

    def same(self, o):
        return o is not None and (self.ox, self.oy, self.res, self.w, self.h) == \
            (o.ox, o.oy, o.res, o.w, o.h)


def realign(arr, old, new, fill):
    out = np.full((new.h, new.w), fill, dtype=arr.dtype)
    dc = int(round((old.ox - new.ox) / new.res))
    dr = int(round((old.oy - new.oy) / new.res))
    r0, c0 = max(0, dr), max(0, dc)
    r1, c1 = min(new.h, dr + old.h), min(new.w, dc + old.w)
    if r1 > r0 and c1 > c0:
        out[r0:r1, c0:c1] = arr[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
    return out


class MapCleaner:
    def __init__(self, robot_radius=0.2, margin=0.1, hit_pad=1):
        self.robot_radius = robot_radius   # cells under the robot are free (it stands there)
        self.margin = margin               # do not clear this close to a beam's end
        self.hit_pad = hit_pad             # cells around a beam end that count as hit
        self.frame = None
        self.grid = None
        self.free_t = None                 # last time the cell was seen free / stood on
        self.hit_t = None                  # last time a beam ended in (or next to) the cell

    def update_map(self, grid, frame):
        grid = np.asarray(grid, dtype=np.int16)
        if self.frame is None:
            self.free_t = np.full(grid.shape, -np.inf)
            self.hit_t = np.full(grid.shape, -np.inf)
        elif not frame.same(self.frame):
            self.free_t = realign(self.free_t, self.frame, frame, -np.inf)
            self.hit_t = realign(self.hit_t, self.frame, frame, -np.inf)
        self.frame, self.grid = frame, grid

    def update_scan(self, origin, pts, t):
        """origin: sensor (x, y) in the map frame; pts: (N, 2) beam end points (finite returns)."""
        if self.frame is None:
            return
        f = self.frame
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        ox, oy = origin
        if len(pts) >= 3:
            self._fan(ox, oy, pts, t)
            rr = np.floor((pts[:, 1] - f.oy) / f.res).astype(int)
            cc = np.floor((pts[:, 0] - f.ox) / f.res).astype(int)
            p = self.hit_pad
            for dr in range(-p, p + 1):
                for dc in range(-p, p + 1):
                    r, c = rr + dr, cc + dc
                    ok = (r >= 0) & (r < f.h) & (c >= 0) & (c < f.w)
                    self.hit_t[r[ok], c[ok]] = t
        # the robot's own footprint: physically free, whatever SLAM drew there
        k = int(math.ceil(self.robot_radius / f.res))
        r0, c0 = f.cell(ox, oy)
        for dr in range(-k, k + 1):
            for dc in range(-k, k + 1):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < f.h and 0 <= c < f.w and (dr * dr + dc * dc) * f.res ** 2 \
                        <= self.robot_radius ** 2:
                    self.free_t[r, c] = t
                    self.hit_t[r, c] = min(self.hit_t[r, c], t - 1e-6)

    def _fan(self, ox, oy, pts, t):
        """Cells nearer than the returns of the beams on both sides of their bearing (minus
        margin) are seen free; gaps with no return are not cleared (as failure_aware)."""
        f = self.frame
        d = np.hypot(pts[:, 0] - ox, pts[:, 1] - oy)
        ang = np.arctan2(pts[:, 1] - oy, pts[:, 0] - ox)
        order = np.argsort(ang)
        ang, d = ang[order], d[order]
        n = len(ang)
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
        seen = between & (rho < np.minimum(d[lo], d[hi]) - self.margin)
        sub = self.free_t[r0:r1 + 1, c0:c1 + 1]
        sub[seen] = t

    def stale(self):
        """Occupied SLAM cells the lidar has since seen through (bool mask)."""
        if self.grid is None:
            return None
        return (self.grid >= OCC) & (self.free_t > self.hit_t)

    def cleaned(self):
        """The SLAM grid with stale occupied cells set free (int8, OccupancyGrid values)."""
        if self.grid is None:
            return None
        out = self.grid.copy()
        out[self.stale()] = 0
        return out.astype(np.int8)
