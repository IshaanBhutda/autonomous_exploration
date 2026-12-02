"""
Motion models for the moving obstacles and doors (no ROS in here, so it can be tested alone).

Mover  - an obstacle (person, forklift) doing a random walk on a waypoint graph.
         Each leg has its own speed drawn from N(speed, speed_sd); at each waypoint it
         pauses for an exponentially distributed time (mean dwell_mean); it does not turn
         straight back unless the waypoint is a dead end. It waits while the robot is
         within stop_radius of where it is heading, like a person letting the robot pass.

Door   - a sliding or roller door switching between closed and open. Holding times are
         exponential (mean_closed, mean_open), so the door is a two-state Markov process
         in continuous time. Opening and closing take transition_s seconds. A door will
         not start closing while the robot is within stop_radius of it.

All randomness comes from a random.Random seeded per entity, so the same seed gives the
same sequence of choices in every run, whichever exploration method is being tested.
"""
import math
import random


def _seeded(seed, name):
    return random.Random(f'{seed}:{name}')


class Mover:
    def __init__(self, cfg, graph, seed, stop_radius=0.8, hard_radius=None):
        self.name = cfg['name']
        self.nodes = {k: tuple(v) for k, v in graph['nodes'].items()}
        self.adj = {k: [] for k in self.nodes}
        for a, b in graph['edges']:
            self.adj[a].append(b)
            self.adj[b].append(a)
        for k in self.adj:
            self.adj[k].sort()                 # deterministic order before random choice
        self.speed = float(cfg.get('speed', 0.4))
        self.speed_sd = float(cfg.get('speed_sd', 0.1))
        self.dwell_mean = float(cfg.get('dwell_mean', 3.0))
        self.size = (float(cfg.get('len', 0.45)), float(cfg.get('th', 0.45)), float(cfg.get('h', 1.6)))
        self.stop_radius = stop_radius
        # never step closer than this to the robot, whichever way either is moving:
        # half the obstacle's diagonal + the robot's radius + 0.15 m margin
        self.hard_radius = hard_radius if hard_radius is not None else \
            math.hypot(self.size[0], self.size[1]) / 2 + 0.18 + 0.15
        self.rng = _seeded(seed, self.name)
        self.prev = None
        self.node = cfg['start']
        self.x, self.y = self.nodes[self.node]
        self.yaw = 0.0
        self.target = None
        self.leg_speed = self.speed
        self.dwell_left = self.rng.expovariate(1.0 / self.dwell_mean) if self.dwell_mean > 0 else 0.0
        self.waiting = False
        self.waited = 0.0
        self.patience = self._draw_patience()

    def _draw_patience(self):
        # how long a person stands and waits for the robot before turning back (2-6 s)
        return 2.0 + self.rng.random() * 4.0

    def _pick_next(self):
        options = [n for n in self.adj[self.node] if n != self.prev] or self.adj[self.node]
        self.target = self.rng.choice(options)
        self.leg_speed = max(0.1, self.rng.gauss(self.speed, self.speed_sd))
        tx, ty = self.nodes[self.target]
        self.yaw = math.atan2(ty - self.y, tx - self.x)

    def step(self, dt, robot_xy=None):
        """Advance by dt seconds. Returns a list of event strings."""
        events = []
        if self.target is None:
            self.dwell_left -= dt
            if self.dwell_left > 0:
                return events
            self._pick_next()
            events.append(f'leave {self.node} -> {self.target}')
        tx, ty = self.nodes[self.target]
        dist = math.hypot(tx - self.x, ty - self.y)
        move = min(dist, self.leg_speed * dt)
        nx = self.x + (tx - self.x) / dist * move if dist > 1e-9 else tx
        ny = self.y + (ty - self.y) / dist * move if dist > 1e-9 else ty
        if robot_xy is not None:
            # wait if the next position would bring the obstacle within stop_radius of the robot
            # and it is not already moving away
            d_next = math.hypot(nx - robot_xy[0], ny - robot_xy[1])
            d_now = math.hypot(self.x - robot_xy[0], self.y - robot_xy[1])
            # stop if the next step would bring it closer to the robot while inside stop_radius
            # (letting the robot pass); moving away is always allowed
            blocked = d_next < self.stop_radius and d_next <= d_now
            if blocked and not self.waiting:
                events.append('wait for robot')
            elif not blocked and self.waiting:
                events.append('resume')
            self.waiting = blocked
            if blocked:
                self.waited += dt
                if self.waited >= self.patience and self.target is not None:
                    # give way: turn round and head back to the waypoint it came from
                    self.target, self.node = self.node, self.target
                    tx, ty = self.nodes[self.target]
                    self.yaw = math.atan2(ty - self.y, tx - self.x)
                    self.waited, self.patience = 0.0, self._draw_patience()
                    self.waiting = False
                    events.append(f'turn back -> {self.target}')
                return events
            self.waited = 0.0
        self.x, self.y = nx, ny
        if move >= dist - 1e-9:
            self.prev, self.node, self.target = self.node, self.target, None
            self.dwell_left = self.rng.expovariate(1.0 / self.dwell_mean) if self.dwell_mean > 0 else 0.0
            events.append(f'arrive {self.node}')
        return events

    def pose(self):
        return self.x, self.y, 0.0, self.yaw


class Door:
    def __init__(self, cfg, seed, stop_radius=0.8):
        self.name = cfg['name']
        self.closed = tuple(float(v) for v in cfg['closed'])
        self.open = tuple(float(v) for v in cfg['open'])
        self.size = (float(cfg.get('len', 1.0)), float(cfg.get('th', 0.08)), float(cfg.get('h', 1.2)))
        self.lift = bool(cfg.get('lift', False))
        self.lift_height = float(cfg.get('lift_height', 1.3))   # bottom edge when raised
        self.mean = {'closed': float(cfg.get('mean_closed', 60.0)),
                     'open': float(cfg.get('mean_open', 90.0))}
        self.transition_s = float(cfg.get('transition_s', 1.5))
        self.stop_radius = stop_radius
        self.rng = _seeded(seed, self.name)
        init = cfg.get('initial', 'random')
        if init == 'random':
            init = 'closed' if self.rng.random() < 0.5 else 'open'
        self.state = init                  # closed | open | opening | closing
        self.frac = 0.0 if init == 'closed' else 1.0   # 0 = fully closed, 1 = fully open
        self.hold_left = self._draw(init)

    def _draw(self, state):
        m = self.mean[state]
        return self.rng.expovariate(1.0 / m) if m > 0 else float('inf')

    def step(self, dt, robot_xy=None):
        events = []
        if self.state in ('closed', 'open'):
            self.hold_left -= dt
            if self.hold_left <= 0:
                if self.state == 'open' and robot_xy is not None and \
                        math.hypot(robot_xy[0] - self.closed[0], robot_xy[1] - self.closed[1]) < self.stop_radius:
                    return events          # someone in the doorway: try again next tick
                self.state = 'closing' if self.state == 'open' else 'opening'
                events.append(f'start {self.state}')
        if self.state in ('opening', 'closing') and robot_xy is not None and self._near(robot_xy):
            return events                  # the panel would hit the robot: hold still
        if self.state == 'opening':
            self.frac = min(1.0, self.frac + dt / self.transition_s)
            if self.frac >= 1.0:
                self.state, self.hold_left = 'open', self._draw('open')
                events.append('open')
        elif self.state == 'closing':
            self.frac = max(0.0, self.frac - dt / self.transition_s)
            if self.frac <= 0.0:
                self.state, self.hold_left = 'closed', self._draw('closed')
                events.append('closed')
        return events

    def _near(self, robot_xy, clearance=0.35):
        """Robot within `clearance` of the panel now or of where it is moving to."""
        if self.lift:
            x, y, _ = self.closed            # a roller door only matters at the doorway
            return math.hypot(robot_xy[0] - x, robot_xy[1] - y) < self.size[0] / 2 + clearance
        for frac in (self.frac, 1.0 if self.state == 'opening' else 0.0):
            cx, cy, cyaw = self.closed
            ox, oy, _ = self.open
            px, py = cx + (ox - cx) * frac, cy + (oy - cy) * frac
            c, s = math.cos(cyaw), math.sin(cyaw)
            a = c * (robot_xy[0] - px) + s * (robot_xy[1] - py)
            b = -s * (robot_xy[0] - px) + c * (robot_xy[1] - py)
            ex = max(abs(a) - self.size[0] / 2, 0.0)
            ey = max(abs(b) - self.size[1] / 2, 0.0)
            if math.hypot(ex, ey) < clearance:
                return True
        return False

    def pose(self):
        cx, cy, cyaw = self.closed
        ox, oy, oyaw = self.open
        f = self.frac
        z = self.lift_height * f if self.lift else 0.0
        return cx + (ox - cx) * f, cy + (oy - cy) * f, z, cyaw + (oyaw - cyaw) * f

    def blocking(self):
        """True while the doorway is not passable (anything but fully open)."""
        return self.state != 'open'
