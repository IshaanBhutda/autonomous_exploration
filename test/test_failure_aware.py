"""
Deterministic scenario tests for failure_aware.py (and the FA bookkeeping in explore_node.py).

    cd ~/rover_ws/src/autonomous_exploration
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest test -q -p no:cacheprovider

(the env var skips a user-installed anyio pytest plugin that breaks pytest 6.2 here)

Gazebo runs on the same seed diverge within seconds (SLAM / ROS timing), so they cannot show
whether one mechanism works. These tests can: each builds a small synthetic occupancy grid,
feeds it to FailureAware exactly as the explorer does (update_map / update_scan), and checks
the verdict. Every FA change must keep them passing.

World used by most tests (0.05 m cells, 10 m x 6 m):

    +-------------------+-------------------+
    |                   |                   |
    |   R (2, 3)       door        G (8, 3) |      wall at x = 5 m, door y in [2.5, 3.5]
    |                   |                   |
    +-------------------+-------------------+
"""
import ast
import math
import types
from pathlib import Path

import numpy as np
import pytest

from autonomous_exploration.failure_aware import (FREE, FailureAware, GridFrame, Passage,
                                                   Tracker)

RES = 0.05
W, H = 200, 120                       # 10 m x 6 m
FRAME = GridFrame(0.0, 0.0, RES, W, H)
ROBOT, GOAL = (2.0, 3.0), (8.0, 3.0)
DOOR = (2.5, 3.5)                     # door gap, y range at x = 5 m


def cell(x, y):
    return FRAME.cell(x, y)


def room(door='open', gap=DOOR):
    """Occupancy grid: free inside, 100 on the outer walls and on the wall at x = 5 m.
    door: 'open' (gap free), 'closed' (gap occupied) or 'none' (no gap)."""
    g = np.zeros((H, W), np.int16)
    g[:2, :] = g[-2:, :] = 100
    g[:, :2] = g[:, -2:] = 100
    c0, _ = cell(0, 0)
    _, cw = cell(5.0, 0)
    g[:, cw - 1:cw + 1] = 100
    if door != 'none':
        r0, _ = cell(0, gap[0])
        r1, _ = cell(0, gap[1])
        g[r0:r1, cw - 1:cw + 1] = FREE if door == 'open' else 100
    return g


def feed(fa, grids, t0=0.0, dt=1.0):
    t = t0
    for g in grids:
        fa.update_map(g, FRAME, t, ROBOT)
        t += dt
    return t


def blob(x, y, r=0.18, n=24):
    """Lidar returns on a person-sized circle."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.c_[x + r * np.cos(a), y + r * np.sin(a)]


# ------------------------------------------------------------------ reachability / assess
def test_open_door_is_open_and_failure_is_controller():
    fa = FailureAware()
    feed(fa, [room('open')] * 4)
    assert fa.assess(ROBOT, GOAL)['kind'] == 'open'
    assert fa.classify_failure(ROBOT, GOAL) == 'controller'


def test_door_seen_open_then_closed_is_a_passage():
    fa = FailureAware()
    t = feed(fa, [room('open')] * 5)                 # seen free on >= min_free_obs updates
    feed(fa, [room('closed')] * 2, t0=t)
    a = fa.assess(ROBOT, GOAL)
    assert a['kind'] == 'blocked_passage'
    assert 0 < a['wait'] <= fa.max_wait
    assert 0.0 < a['p_open'] < 1.0
    assert fa.classify_failure(ROBOT, GOAL) == 'dynamic_passage'


def test_door_closed_since_start_looks_geometric_KNOWN_LIMITATION():
    """A door never seen open is indistinguishable from wall in the map, so FA calls the room
    behind it geometric. This is why the explorer needs a final check (seeds 1004/1005/1007).
    If a later version detects such doors, change this test to expect 'blocked_passage'."""
    fa = FailureAware()
    feed(fa, [room('closed')] * 5)
    assert fa.assess(ROBOT, GOAL)['kind'] == 'geometric'
    assert fa.classify_failure(ROBOT, GOAL) == 'geometric'


def test_gap_narrower_than_robot_is_geometric():
    fa = FailureAware()
    feed(fa, [room('open', gap=(2.9, 3.15))] * 5)    # 0.25 m < 2 x 0.17 m robot radius
    assert fa.assess(ROBOT, GOAL)['kind'] == 'geometric'
    assert fa.classify_failure(ROBOT, GOAL) == 'geometric'


def test_gap_just_wide_enough_is_open():
    fa = FailureAware()
    feed(fa, [room('open', gap=(2.6, 3.4))] * 5)     # 0.8 m: footprint + clearance
    assert fa.assess(ROBOT, GOAL)['kind'] == 'open'


def test_wall_with_no_door_is_geometric():
    fa = FailureAware()
    feed(fa, [room('none')] * 5)
    assert fa.assess(ROBOT, GOAL)['kind'] == 'geometric'


def test_goal_in_same_room_is_open():
    fa = FailureAware()
    feed(fa, [room('closed')] * 5)
    assert fa.assess(ROBOT, (3.5, 1.0))['kind'] == 'open'



# ------------------------------------------------------------------ frontier goal point (A)
def doorway_frontier_world():
    """Robot room left of x = 5 m with an open door (y 2.5-3.5) in a 0.2 m thick wall (SLAM
    walls are 3-4 cells); the room beyond is unknown except a strip seen through the door, and
    SLAM has a 1-cell free sliver along the far face of the wall (y 0.5-2.5), as at the
    doors-world jambs."""
    g = room('open')
    _, cw = cell(5.0, 0)
    r0, _ = cell(0, 2.5)
    r1, _ = cell(0, 3.5)
    g[2:-2, cw - 1:cw + 3] = 100                     # x 4.95-5.15
    g[r0:r1, cw - 1:cw + 3] = FREE                   # the open doorway
    g[2:-2, cw + 3:-2] = -1
    _, c1 = cell(5.6, 0)
    g[r0:r1, cw + 3:c1] = FREE                       # seen through the open door
    rs, _ = cell(0, 0.5)
    g[rs:r0, cw + 3] = FREE                          # sliver behind the wall
    return g


def frontier_pts():
    """Frontier cells at x = 5.17 m, y 0.5-3.45, ordered by distance to their centroid."""
    pts = [(5.17, y) for y in np.arange(0.5, 3.46, 0.05)]
    cy = np.mean([p[1] for p in pts])
    return sorted(pts, key=lambda p: abs(p[1] - cy))


def test_frontier_point_on_jamb_alone_is_geometric():
    """The bug (cleancheck run, NW room): the centroid point sits behind the jamb."""
    fa = FailureAware()
    feed(fa, [doorway_frontier_world()] * 5)
    p = frontier_pts()[0]
    assert p[1] < 2.5
    assert fa.assess(ROBOT, p)['kind'] == 'geometric'


def test_frontier_goal_finds_the_open_doorway():
    fa = FailureAware()
    feed(fa, [doorway_frontier_world()] * 5)
    x, y, info = fa.frontier_goal(ROBOT, frontier_pts())
    assert info['kind'] == 'open' and 'goal' in info
    assert 2.15 <= y <= 3.5                          # at or within goal search of the doorway
    gx, gy = info['goal']
    assert 2.5 < gy < 3.5                            # parks in the doorway, not on the jamb


def test_frontier_goal_keeps_centroid_point_when_it_is_fine():
    fa = FailureAware()
    feed(fa, [room('open')] * 4)
    pts = [(8.0, 3.0), (8.0, 3.3), (8.0, 2.7)]
    x, y, info = fa.frontier_goal(ROBOT, pts)
    assert (x, y) == (8.0, 3.0) and info['kind'] == 'open'


def test_frontier_goal_prefers_a_point_with_a_parking_spot():
    fa = FailureAware()
    feed(fa, [room('open')] * 4)
    real = fa.safe_goal
    fa.safe_goal = lambda r, g: None if g == (8.0, 3.0) else real(r, g)
    x, y, info = fa.frontier_goal(ROBOT, [(8.0, 3.0), (8.0, 3.5)])
    assert (x, y) == (8.0, 3.5) and info['kind'] == 'open'
    fa.safe_goal = lambda r, g: None
    x, y, info = fa.frontier_goal(ROBOT, [(8.0, 3.0), (8.0, 3.5)])
    assert (x, y) == (8.0, 3.0) and info['kind'] == 'no_safe_goal'


def test_frontier_goal_all_behind_wall_is_geometric():
    fa = FailureAware()
    feed(fa, [room('none')] * 5)
    pts = [(5.3, y) for y in np.arange(1.0, 5.0, 0.1)]
    x, y, info = fa.frontier_goal(ROBOT, pts)
    assert info['kind'] == 'geometric'


def test_frontier_goal_skip_and_spacing():
    fa = FailureAware()
    feed(fa, [doorway_frontier_world()] * 5)
    seen = []

    def skip(x, y):
        seen.append((x, y))
        return y > 2.1                               # the doorway part is excluded
    x, y, info = fa.frontier_goal(ROBOT, frontier_pts(), skip=skip)
    assert y <= 2.1 and info['kind'] == 'geometric'
    assert len(seen) <= 10
    assert all(math.hypot(a[0] - b[0], a[1] - b[1]) >= 0.3 - 1e-9
               for i, a in enumerate(seen) for b in seen[:i])
    assert fa.frontier_goal(ROBOT, frontier_pts(), skip=lambda x, y: True) is None


# ------------------------------------------------------------------ people (live scan)
def scan_person(fa, x, y, t0, n=4, dt=0.2, vx=0.0):
    t = t0
    for k in range(n):
        fa.update_scan(blob(x + vx * k * dt, y), t)
        t += dt
    return t


def test_person_in_doorway_blocks_and_failure_is_dynamic_obstacle():
    fa = FailureAware()
    t = feed(fa, [room('open')] * 4)
    scan_person(fa, 5.0, 3.0, t)
    assert fa.tracker.confirmed(), 'person should be a confirmed track after 4 scans'
    a = fa.assess(ROBOT, GOAL)
    assert a['kind'] == 'blocked_obstacle'
    assert a['wait'] > 0
    assert fa.classify_failure(ROBOT, GOAL) == 'dynamic_obstacle'


def test_person_off_the_path_does_not_block():
    fa = FailureAware()
    t = feed(fa, [room('open')] * 4)
    scan_person(fa, 3.0, 1.0, t)                     # same room, far from the door
    assert fa.assess(ROBOT, GOAL)['kind'] == 'open'


def test_person_who_just_left_is_still_blamed_then_forgotten():
    """recent-obstacle memory: a person on the robot-goal line within the last 10 s is
    blamed for a failure even after stepping away; after 10 s the failure is 'controller'."""
    fa = FailureAware()
    t = feed(fa, [room('open')] * 4)
    t = scan_person(fa, 3.5, 3.0, t)                 # on the line R-G, in the robot's room
    for k in range(8):                               # person gone: empty scans
        fa.update_scan(np.zeros((0, 2)), t)
        t += 0.2
    fa.update_scan(blob(9.5, 5.5), t)                # keep the scan path alive, far away
    assert fa.classify_failure(ROBOT, GOAL) == 'dynamic_obstacle'
    fa.update_scan(blob(9.5, 5.5), t + 11.0)
    assert fa.classify_failure(ROBOT, GOAL) == 'controller'


def test_obstacle_wait_longer_for_person_walking_along_path_than_across():
    fa = FailureAware()
    t = feed(fa, [room('open')] * 4)
    for k in range(6):                               # walking along the R-G line, 0.5 m/s
        fa.update_scan(blob(3.0 + 0.1 * k, 3.0), t + 0.2 * k)
    w_along = fa.obstacle_wait(ROBOT, (4.5, 3.0))
    fa2 = FailureAware()
    t = feed(fa2, [room('open')] * 4)
    for k in range(6):                               # crossing the line, 0.5 m/s
        fa2.update_scan(blob(3.0, 2.6 + 0.1 * k), t + 0.2 * k)
    w_across = fa2.obstacle_wait(ROBOT, (4.5, 3.0))
    assert w_along > w_across


# ------------------------------------------------------------------ passage model (CTMC)
def test_passage_prior_mean_wait():
    p = Passage(1, {(0, 0)}, 0.0, True, prior_blocked=30.0, prior_open=60.0)
    assert p.mean_wait() == pytest.approx(30.0)


def test_passage_learns_short_blockages():
    p = Passage(1, {(0, 0)}, 0.0, True, prior_blocked=30.0, prior_open=60.0)
    t = 0.0
    for _ in range(5):                               # blocked 5 s, open 60 s, five times
        p.update(t + 5.0, False)
        p.update(t + 65.0, True)
        t += 65.0
    assert p.mean_wait() < 15.0


def test_passage_learns_long_blockages():
    p = Passage(1, {(0, 0)}, 0.0, True, prior_blocked=30.0, prior_open=60.0)
    t = 0.0
    for _ in range(5):
        p.update(t + 120.0, False)
        p.update(t + 130.0, True)
        t += 130.0
    assert p.mean_wait() > 60.0


def test_p_open_after_is_monotone_and_bounded():
    p = Passage(1, {(0, 0)}, 0.0, True)
    vals = [p.p_open_after(d) for d in (0, 5, 20, 60, 300, 3000)]
    assert vals[0] == pytest.approx(0.0)
    assert all(a <= b + 1e-12 for a, b in zip(vals, vals[1:]))
    pi_open = p.rate_leave(True) / (p.rate_leave(True) + p.rate_leave(False))
    assert vals[-1] == pytest.approx(pi_open, rel=1e-3)


def test_unobserved_time_is_not_learned():
    p = Passage(1, {(0, 0)}, 0.0, True)
    p.update(500.0, True, observed=False)            # robot elsewhere for 500 s
    assert p.time_in[True] == 0.0
    assert p.mean_wait() == pytest.approx(30.0)


# ------------------------------------------------------------------ tracker
def test_tracker_estimates_velocity():
    tr = Tracker()
    for k in range(10):
        tr.update(blob(1.0 + 0.05 * k, 2.0), 0.1 * k)    # 0.5 m/s along x
    (track,) = tr.confirmed()
    assert track.x[2] == pytest.approx(0.5, abs=0.1)
    assert abs(track.x[3]) < 0.1


def test_tracker_drops_lost_tracks():
    tr = Tracker()
    for k in range(4):
        tr.update(blob(1.0, 2.0), 0.1 * k)
    for k in range(4, 12):
        tr.update([], 0.1 * k)
    assert tr.confirmed() == []


# ------------------------------------------------------------------ safe goal
def test_safe_goal_moves_wall_goal_to_clearance():
    fa = FailureAware()
    feed(fa, [room('open')] * 4)
    goal = (3.0, 0.15)                               # right next to the bottom wall
    p = fa.safe_goal(ROBOT, goal)
    assert p is not None
    wall_y = 2 * RES                                 # wall occupies rows 0-1
    assert p[1] - wall_y >= 0.35 - RES               # >= clearance, within one cell
    assert math.hypot(p[0] - goal[0], p[1] - goal[1]) <= 0.8


def test_safe_goal_keeps_open_space_goal():
    fa = FailureAware()
    feed(fa, [room('open')] * 4)
    p = fa.safe_goal(ROBOT, (3.0, 3.0))
    assert math.hypot(p[0] - 3.0, p[1] - 3.0) < RES


def test_safe_goal_none_when_no_room_to_park():
    fa = FailureAware()
    g = room('open')
    r0, c0 = cell(6.0, 0.0)
    g[:, c0:] = 100                                  # beyond x = 6 m is solid
    r, c = cell(6.0, 3.0)
    g[r - 3:r + 3, c:c + 40] = FREE                  # a 0.3 m wide slot, too narrow to park in
    feed(fa, [g] * 4)
    assert fa.safe_goal(ROBOT, (7.5, 3.0)) is None


# ------------------------------------------------------------------ explore_node bookkeeping
SRC = Path(__file__).resolve().parents[1] / 'autonomous_exploration' / 'explore_node.py'


def node_methods(*names):
    """Pull pure-python methods out of RoverExplorer without importing rclpy."""
    tree = ast.parse(SRC.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    ns = {'math': math, 'np': np}
    for f in cls.body:
        if isinstance(f, ast.FunctionDef) and f.name in names:
            exec(compile(ast.Module([f], []), str(SRC), 'exec'), ns)
    missing = set(names) - set(ns)
    assert not missing, f'methods not found in explore_node.py: {missing}'
    return {n: ns[n] for n in names}


class Stub:
    def __init__(self):
        self.t = 0.0
        self.log = []
        self.fail_counts, self.reach_counts, self.checked = [], [], []
        self.check_target, self.check_t0, self.check_tries = None, None, 0
        self.check_spent, self.check_last, self.check_share_end = 0.0, None, 0.0
        self.stage_distance, self.final_check_wait = 1.0, 60.0
        self.final_check_budget, self.final_check_min_len = 120.0, 0.7
        self.map_msg = types.SimpleNamespace(info=types.SimpleNamespace(resolution=RES))
        self.robot = (0.0, 0.0)
        for name, fn in node_methods('reach_count', 'tried', 'final_check').items():
            setattr(self, name, types.MethodType(fn, self))

    def now_sec(self):
        return self.t

    def staging_point(self, robot_xy, goal_xy):
        return goal_xy[0] - 0.5, goal_xy[1]

    def get_logger(self):
        return types.SimpleNamespace(info=lambda *a, **k: None, warn=lambda *a, **k: None)

    def log_decision(self, event, kind='', *a, **k):
        self.log.append((self.t, event, kind))

    def send_goal(self, x, y, rx, ry):
        self.robot = (x, y)
        self.log.append((self.t, 'send', (x, y)))


def test_reach_count_groups_within_1_5_m():
    n = Stub()
    n.reach_count(5.0, 5.0, add=True)
    n.reach_count(5.8, 5.4, add=True)                # 0.9 m away: same region
    assert n.reach_count(5.3, 5.1) == 2
    assert n.reach_count(8.0, 5.0) == 0


def run_final_check(n, cands, steps=400):
    for step in range(steps):
        n.t = float(step)
        if not n.final_check(cands, *n.robot):
            return n.t
    return None


def test_final_check_waits_then_moves_on():
    n = Stub()
    n.final_check_budget = 1e9
    end = run_final_check(n, [(5.0, 2.0, 20, 'geometric')])
    events = [e for _, e, k in n.log if e == 'final_check']
    assert ('final_check', 'done') in [(e, k) for _, e, k in n.log]
    assert end is not None and end >= n.final_check_wait
    assert len(n.checked) == 1


def test_final_check_holds_target_despite_frontier_jitter():
    n = Stub()
    n.final_check_budget = 1e9
    for step in range(100):
        n.t = float(step)
        j = 0.05 * (step % 3)
        n.final_check([(5.0 + j, 2.0, 20, 'geometric')], *n.robot)
    waits = [x for x in n.log if x[1] == 'final_check' and x[2] == 'wait']
    assert len(waits) == 1                           # one wait, not restarted every cycle


def test_final_check_skips_small_and_tried_frontiers():
    n = Stub()
    n.reach_counts = [[5.0, 2.0, 1]]                 # already reached near (5, 2)
    end = run_final_check(n, [(5.2, 2.1, 30, 'geometric'),     # tried
                              (9.0, 9.0, 5, 'geometric'),      # 0.25 m: too small
                              (7.0, 7.0, 30, 'open')])         # not rejected
    assert end == 0.0 and n.log == []


def test_final_check_respects_budget():
    n = Stub()
    cands = [(5, 2, 20, 'geometric'), (9, 9, 20, 'no_safe_goal'), (13, 2, 30, 'geometric')]
    end = run_final_check(n, cands)
    assert end is not None and end <= n.final_check_budget + 1
    assert ('final_check', 'budget') in [(e, k) for _, e, k in n.log]



def test_final_check_splits_budget_between_targets():
    """One far / bogus target must not use the whole budget (cleancheck: 120 s on a frontier
    outside the building, the NW and SE rooms never looked at)."""
    n = Stub()
    cands = [(5, 2, 20, 'geometric'), (13, 2, 30, 'geometric')]
    run_final_check(n, cands)
    targets = [t for t, e, k in n.log if e == 'final_check' and k == 'target']
    assert len(targets) == 2
    assert targets[1] - targets[0] <= n.final_check_budget / 2 + 1
    waits = [k for _, e, k in n.log if e == 'final_check' and k == 'wait']
    assert len(waits) == 2                           # both targets were actually looked at


def test_final_check_skips_given_up_v4():
    """v4: a given_up target had its final wait (stopping rule, final_wait_step); the final
    check no longer gives it another look (v3 did, even if tried)."""
    n = Stub()
    n.final_check_budget = 1e9
    n.fail_counts = [[5.0, 2.0, 1]]                  # a goal failed there before
    assert run_final_check(n, [(5.1, 2.0, 30, 'given_up')]) == 0.0
    assert n.log == []
    n2 = Stub()
    n2.final_check_budget = 1e9
    run_final_check(n2, [(5.1, 2.0, 30, 'geometric')])            # untried geometric: still checked
    assert ('final_check', 'wait') in [(e, k) for _, e, k in n2.log]


# ------------------------------------------------------------------ escape point (B1b)
def test_escape_point_moves_away_from_wall():
    fa = FailureAware()
    feed(fa, [room('open')] * 4)
    robot = (3.0, 0.32)                              # 0.22 m from the bottom wall (y = 0.1)
    p = fa.escape_point(robot)
    assert p is not None
    assert p[1] - 0.1 >= 0.5                         # clearly more room than before
    assert math.hypot(p[0] - robot[0], p[1] - robot[1]) <= 1.0 + RES


def test_escape_point_none_in_open_space():
    fa = FailureAware()
    feed(fa, [room('open')] * 4)
    assert fa.escape_point((2.5, 3.0)) is None       # already 0.6 m+ from everything


def test_escape_point_avoids_live_obstacle_and_walls():
    fa = FailureAware()
    feed(fa, [room('open')] * 4)
    robot = (3.0, 0.32)
    fa.update_scan(blob(3.0, 0.9), 10.0, origin=robot)   # person right in front (north)
    p = fa.escape_point(robot)
    assert p is not None
    assert math.hypot(p[0] - 3.0, p[1] - 0.9) >= 0.17 + 0.18   # does not drive into the person
    # every point on the way keeps the robot radius clear of the wall
    for i in range(1, 11):
        y = robot[1] + (p[1] - robot[1]) * i / 10
        assert y - 0.1 >= 0.17 - RES or math.hypot(p[0] - robot[0], p[1] - robot[1]) * i / 10 <= 0.15


def test_escape_point_never_crosses_a_wall():
    fa = FailureAware()
    feed(fa, [room('open')] * 4)
    robot = (4.75, 1.0)                              # beside the x = 5 m wall, below the door
    p = fa.escape_point(robot)
    assert p is not None and p[0] < 5.0


def test_escape_point_does_not_jump_a_thin_wall():
    fa = FailureAware()
    g = room('open')
    r, _ = cell(0, 0.6)
    _, ca = cell(1.5, 0)
    _, cb = cell(4.5, 0)
    g[r, ca:cb] = 100                                # thin wall at y = 0.6 m: robot in a slot
    feed(fa, [g] * 4)
    p = fa.escape_point((3.0, 0.32))
    assert p is None or p[1] < 0.6                   # more room above, but not in a straight line


# ------------------------------------------------------------------ stuck detection (B1b)
class StuckStub(Stub):
    def __init__(self, escape=(1.0, 0.5)):
        super().__init__()
        self.start_refusals, self.motion_queue, self.clear_clients = [], [], []
        self.stuck_refusals, self.recovery_speed, self.recovery_duration = 3, -0.15, 1.5
        self.motions = []
        self.fa = types.SimpleNamespace(frame=object(), escape_point=lambda xy: escape)
        fn = node_methods('note_refusal')['note_refusal']
        self.note_refusal = types.MethodType(fn, self)

    def get_robot_yaw(self):
        return 0.0

    def start_motion(self, name, linear, angular, duration):
        self.motions.append(name)


def test_stuck_needs_different_goals_from_one_spot():
    n = StuckStub()
    for k in range(5):                               # same goal over and over: goal-side
        n.t = float(k)
        assert not n.note_refusal(1.0, 0.0, 5.0, 5.0)
    assert not n.note_refusal(1.0, 0.0, 8.0, 5.0)    # 2 distinct goals
    n.t = 10.0
    assert n.note_refusal(1.1, 0.0, 5.0, 9.0)        # 3rd distinct goal, same spot: stuck
    assert n.motions == ['escape_turn'] and n.motion_queue[0][0] == 'escape_drive'
    assert ('stuck' in [e for _, e, _ in n.log]) and n.start_refusals == []


def test_stuck_not_triggered_when_robot_moves_or_time_passes():
    n = StuckStub()
    n.note_refusal(1.0, 0.0, 5.0, 5.0)
    n.note_refusal(3.0, 0.0, 8.0, 5.0)               # robot moved 2 m
    assert not n.note_refusal(5.0, 0.0, 5.0, 9.0)
    n = StuckStub()
    n.note_refusal(1.0, 0.0, 5.0, 5.0)
    n.note_refusal(1.0, 0.0, 8.0, 5.0)
    n.t = 200.0                                      # old refusals forgotten
    assert not n.note_refusal(1.0, 0.0, 5.0, 9.0)


def test_stuck_backs_up_when_no_escape_point():
    n = StuckStub(escape=None)
    for k, g in enumerate([(5, 5), (8, 5), (5, 9)]):
        n.t = float(k)
        r = n.note_refusal(1.0, 0.0, *g)
    assert r and n.motions == ['recovery']


def test_stuck_off_when_limit_is_zero():
    n = StuckStub()
    n.stuck_refusals = 0
    for k, g in enumerate([(5, 5), (8, 5), (5, 9), (1, 9)]):
        n.t = float(k)
        assert not n.note_refusal(1.0, 0.0, *g)
    assert n.motions == []


# ------------------------------------------------------------------ FA v3 stall rule
class PreemptStub:
    """check_preempt() with a scripted robot path and person tracks."""
    def __init__(self, tracks=()):
        self.t = 0.0
        self.pos = (2.0, 3.0)
        self.target_frontier = (8.0, 3.0)
        self.goal_kind = 'frontier'
        self.track, self.blocked_since, self.preempted, self.cancel_sent = [], None, None, False
        self.log = []
        conf = [types.SimpleNamespace(x=(x, y, 0.0, 0.0)) for x, y in tracks]
        self.fa = types.SimpleNamespace(
            frame=FRAME, assess=lambda r, g: {'kind': 'open'},
            tracker=types.SimpleNamespace(confirmed=lambda: conf))
        self.goal_handle = types.SimpleNamespace(cancel_goal_async=lambda: None)
        for name, fn in node_methods('check_preempt').items():
            setattr(self, name, types.MethodType(fn, self))

    def now_sec(self):
        return self.t

    def get_robot_xy(self, quiet=False):
        return self.pos

    def pose_detail(self, robot):
        return ''

    def get_logger(self):
        return types.SimpleNamespace(info=lambda *a, **k: None)

    def log_decision(self, event, kind='', *a, **k):
        self.log.append((self.t, event, kind))


def drive(n, speed, until=30.0, dt=0.5):
    """Move along x at `speed` m/s; return the first pre-empt reason and its time."""
    x0 = n.pos[0]
    t = 0.0
    while t <= until:
        n.t = t
        n.pos = (x0 + speed * t, 3.0)
        if n.check_preempt():
            return n.preempted, t
        t += dt
    return None, None


def test_stall_after_20_s_under_0_3_m_is_a_failure():
    reason, t = drive(PreemptStub(), speed=0.01)           # 0.2 m in 20 s
    assert reason == 'stalled' and 18.0 <= t <= 20.5


def test_slow_but_moving_is_not_a_stall():
    assert drive(PreemptStub(), speed=0.02)[0] is None      # 0.4 m in 20 s


def test_stall_next_to_tracked_person_is_blocked_obstacle_not_failure():
    reason, _ = drive(PreemptStub(tracks=[(2.8, 3.4)]), speed=0.01)
    assert reason == 'blocked_obstacle'


def test_person_beyond_1_5_m_does_not_excuse_a_stall():
    reason, _ = drive(PreemptStub(tracks=[(4.0, 3.0)]), speed=0.01)
    assert reason == 'stalled'


# ------------------------------------------------------------------ plan-check override
class OverrideStub(Stub):
    def __init__(self, limit=2):
        super().__init__()
        self.start_refusals, self.plan_override = [], limit
        fn = node_methods('override_refusal')['override_refusal']
        self.override_refusal = types.MethodType(fn, self)

    def refuse(self, rx, ry, gx=5.0, gy=5.0):
        self.start_refusals.append((self.t, rx, ry, gx, gy))


def req(rx=1.0, ry=0.0):
    return dict(fx=5.0, fy=5.0, gx=5.0, gy=5.0, rx=rx, ry=ry, dist=4.0)


def test_override_after_two_refusals_from_one_spot():
    n = OverrideStub()
    assert not n.override_refusal(req())
    n.refuse(1.0, 0.0)
    assert not n.override_refusal(req())
    n.refuse(1.1, 0.0)
    assert n.override_refusal(req())
    assert ('plan_check' in [e[1] for e in n.log]) and n.start_refusals == []
    assert not n.override_refusal(req())             # counter reset: next refusal is honoured


def test_no_override_when_robot_moved_or_refusals_old():
    n = OverrideStub()
    n.refuse(1.0, 0.0)
    n.refuse(3.0, 0.0)                               # elsewhere
    assert not n.override_refusal(req(1.0, 0.0))
    n = OverrideStub()
    n.refuse(1.0, 0.0)
    n.refuse(1.0, 0.0)
    n.t = 121.0
    assert not n.override_refusal(req())


def test_override_off_when_limit_is_zero():
    n = OverrideStub(limit=0)
    for _ in range(5):
        n.refuse(1.0, 0.0)
    assert not n.override_refusal(req())


# ------------------------------------------------------------------ line of sight / approach
# (final evaluation 30 Nov, doors world: FA lost the corridor end in 4/9 runs. FA_03: the
#  parking spot for a corridor frontier lay in the room below, across a 0.125 m wall; FA_04:
#  the corridor end was seen only as thin lidar rays, every frontier there 'no_safe_goal'.)
def thin_wall_world():
    """Right half reachable through the door. A 0.1 m wall at y = 4.0 (x 5.2-9.8) with only a
    0.3 m strip of free floor above it (too narrow to park), solid beyond."""
    g = room('open')
    r_w, c_a = cell(5.2, 4.0)
    _, c_b = cell(9.8, 4.0)
    g[r_w:r_w + 2, c_a:c_b] = 100
    r_top, _ = cell(0, 4.4)
    g[r_top:, cell(5.05, 0)[1]:] = 100
    return g


def test_safe_goal_never_parks_across_a_thin_wall():
    fa = FailureAware()
    feed(fa, [thin_wall_world()] * 4)
    frontier = (7.5, 4.25)                           # in the strip above the wall
    assert fa.safe_goal(ROBOT, frontier) is None
    # the mechanism: without the line-of-sight test the nearest parking cell is below the wall
    fa2 = FailureAware()
    feed(fa2, [thin_wall_world()] * 4)
    fa2.line_of_sight = lambda a, b: True
    p = fa2.safe_goal(ROBOT, frontier)
    assert p is not None and p[1] < 4.0


def test_line_of_sight():
    fa = FailureAware()
    feed(fa, [room('none')] * 4)
    assert fa.line_of_sight((2.0, 3.0), (4.0, 1.0))
    assert not fa.line_of_sight((2.0, 3.0), (8.0, 3.0))           # wall at x = 5


def ray_world():
    """Door open; beyond it a fully mapped 1.5 m strip (x 5-6.5), then only 1-cell-wide free
    rays to x = 9 with unknown between them, as the lidar leaves far away, and stray hits
    (a person walking there) between the rays from x = 7 on, as in doors FA_04."""
    g = room('open')
    c5 = cell(5.05, 0)[1]
    g[2:-2, c5:-2] = -1
    r_a, _ = cell(0, 1.5)
    r_b, _ = cell(0, 4.5)
    c65 = cell(6.5, 0)[1]
    g[r_a:r_b, c5:c65] = FREE
    c9 = cell(9.0, 0)[1]
    for y in np.arange(1.6, 4.5, 0.3):
        r, _ = cell(0, y)
        g[r, c65:c9] = FREE
        g[r, c9] = 100                               # the return that ended the ray
        for x in np.arange(7.0, 9.0, 0.5):
            rh, ch = cell(x, y + 0.15)
            g[rh, ch] = 100                          # stray hit between two rays
    return g


def test_far_ray_frontier_has_no_safe_goal_but_an_approach_point():
    fa = FailureAware()
    feed(fa, [ray_world()] * 4)
    frontier = (8.5, cell(0, 3.1)[0] * RES + RES / 2)          # on a ray
    assert fa.safe_goal(ROBOT, frontier) is None
    p = fa.approach_goal(ROBOT, frontier)
    assert p is not None
    assert 5.5 < p[0] <= 7.0 - 0.3                   # short of the stray hits, nearest the rays
    assert math.hypot(frontier[0] - p[0], frontier[1] - p[1]) <= 3.0
    assert fa.line_of_sight(p, frontier)


def test_approach_point_none_behind_a_wall_or_without_gain():
    fa = FailureAware()
    feed(fa, [room('none')] * 4)
    assert fa.approach_goal(ROBOT, (6.0, 3.0)) is None         # behind the wall at x = 5
    fa = FailureAware()
    feed(fa, [ray_world()] * 4)
    robot = (6.4, 3.1)                               # already at the end of the mapped strip
    assert fa.approach_goal(robot, (8.5, 3.0)) is None
    assert fa.approach_goal(robot, (8.5, 3.0), min_gain=0.0) is not None


class ApproachStub:
    def __init__(self, dist=3.0, point=(6.0, 3.0)):
        self.approach_dist, self.approached = dist, []
        self.fa = types.SimpleNamespace(approach_goal=lambda r, g, max_dist: point)
        fn = node_methods('approach_point')['approach_point']
        self.approach_point = types.MethodType(fn, self)


def test_approach_point_once_per_region_and_off_switch():
    n = ApproachStub()
    assert n.approach_point((2.0, 3.0), 8.5, 3.0) == (6.0, 3.0)
    n.approached.append((8.5, 3.0))                  # dispatch() records it
    assert n.approach_point((2.0, 3.0), 8.0, 3.5) is None      # same region (1.5 m)
    assert n.approach_point((2.0, 3.0), 8.5, 0.5) == (6.0, 3.0)
    assert ApproachStub(dist=0.0).approach_point((2.0, 3.0), 8.5, 3.0) is None


def test_safe_goal_through_a_doorway_narrower_than_twice_the_clearance():
    """Robot in the left room, 0.6 m doorway (the robot fits, a 0.35 m clearance disc does not):
    a parking spot in the open right room must still be found (doors FA_04: from inside a room
    every frontier outside it was 'no_safe_goal')."""
    fa = FailureAware()
    feed(fa, [room('open', gap=(2.7, 3.3))] * 4)
    assert fa.reachable('current', ROBOT, GOAL)
    p = fa.safe_goal(ROBOT, GOAL)
    assert p is not None and math.hypot(p[0] - GOAL[0], p[1] - GOAL[1]) < RES


def test_live_view_survives_a_map_frame_change():
    """Live points kept from a scan on the old map frame may lie outside the new one (dev4 doors
    FA_03: IndexError killed the explorer at 209 s)."""
    fa = FailureAware()
    feed(fa, [room('open')] * 4)
    fa.update_scan(blob(9.0, 5.7, r=0.1), 10.0, origin=(8.0, 3.0))
    assert len(fa.live_pts)
    small = GridFrame(0.0, 0.0, RES, W, H - 10)          # map now ends at y = 5.5
    fa.update_map(room('open')[:H - 10], small, 11.0, ROBOT)
    fa.reachable('live', ROBOT, (3.0, 3.0))               # must not raise
