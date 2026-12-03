"""
Deferred explorer (autonomous_exploration/deferred.py): offline tests of DEFERRED_EXPLORER_SPEC.md
section 10 (numbers below = the spec's test numbers).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest test -q -p no:cacheprovider

Synthetic world (0.05 m cells, origin 0): a 6 m x 3 m room split by a wall at x = 3.0 m with a
door (y 1.25-1.75 m). The planning map is the costmap (0 free, 100 lethal, -1 unknown); the SLAM
map is only used for the wall-frontier filter, frontier clusters are given as cell lists.
"""
import math
import time
from pathlib import Path

import numpy as np
import pytest

from autonomous_exploration.deferred import (
    ACTIVE, BACKOFF, DEFERRED, UNOBSERVABLE, WALL, DFParams, Deferred, Grid, path_lengths,
    traversable)

RES = 0.05
H, W = 60, 120                  # 3 m x 6 m
WALL_C = 60                     # x = 3.0 m
DOOR = slice(25, 35)            # y 1.25-1.75 m
ROBOT = (1.0, 1.5)


def plan_map(door_open=False, beyond_known=True):
    d = np.zeros((H, W), np.int16)
    d[:, WALL_C] = 100
    if door_open:
        d[DOOR, WALL_C] = 0
    if not beyond_known:
        d[:, WALL_C + 1:] = -1
    return Grid(d, 0.0, 0.0, RES)


def slam_map():
    d = np.zeros((H, W), np.int16)
    d[:, WALL_C] = 100
    return Grid(d, 0.0, 0.0, RES)


def column(c, r0=20, r1=40):
    """A vertical frontier cluster in column c, rows r0..r1-1."""
    return np.array([(r, c) for r in range(r0, r1)])


FAR = column(100)               # x = 5.0 m, behind the wall
NEAR = column(30)               # x = 1.5 m, robot side


class Rec:
    def __init__(self):
        self.rows = []

    def __call__(self, event, region, state, x, y, L, score, detail):
        self.rows.append((event, region, state, detail))

    def events(self, name):
        return [r for r in self.rows if r[0] == name]


def make(**kw):
    rec = Rec()
    df = Deferred(DFParams(**kw), log=rec, classify=lambda target: 'controller')
    return df, rec


def region_of(df, x, y=None):
    return next(r for r in df.regions.values() if abs(r.anchor[0] - x) < 0.3
                and (y is None or abs(r.anchor[1] - y) < 0.3))


# ------------------------------------------------------------------ 1. Dijkstra
@pytest.mark.parametrize('use_scipy', [True, False])
def test_1_dijkstra_exact(use_scipy):
    trav = np.ones((20, 20), bool)
    L = path_lengths(trav, (0, 0), RES, use_scipy=use_scipy)
    assert L[0, 10] == pytest.approx(10 * RES)
    assert L[10, 10] == pytest.approx(10 * math.sqrt(2) * RES)
    assert L[3, 7] == pytest.approx((3 * math.sqrt(2) + 4) * RES)
    # a wall with a gap at the bottom row: the path goes around
    trav[0:19, 5] = False
    L = path_lengths(trav, (0, 0), RES, use_scipy=use_scipy)
    # (0,0) -> (18,4) diag 4 + straight 14, -> (19,5) diag, -> (18,6) diag, -> (0,6) straight 18
    assert L[0, 6] == pytest.approx((4 * math.sqrt(2) + 14 + 2 * math.sqrt(2) + 18) * RES)
    trav[19, 5] = False
    assert math.isinf(path_lengths(trav, (0, 0), RES, use_scipy=use_scipy)[0, 6])


def test_1_traversable_values():
    g = Grid(np.array([[0, 50, 98, 99, 100, -1]]), 0, 0, RES)
    assert traversable(g).tolist() == [[True, True, True, False, False, False]]


def test_1_scipy_matches_heap():
    rng = np.random.default_rng(3)
    trav = rng.random((40, 50)) > 0.3
    trav[0, 0] = True
    a = path_lengths(trav, (0, 0), RES, use_scipy=True)
    b = path_lengths(trav, (0, 0), RES, use_scipy=False)
    assert np.array_equal(np.isinf(a), np.isinf(b))
    assert np.allclose(a[np.isfinite(a)], b[np.isfinite(b)])


# ------------------------------------------------------------------ 2. gating
def test_2_door_closed_deferred_then_active_same_cycle():
    df, rec = make()
    df.started = True
    acts = df.cycle(0.0, ROBOT, slam_map(), [FAR], plan_map(door_open=False))
    rg = region_of(df, 5.0)
    assert rg.state == DEFERRED
    assert not any(a[0] == 'send' and a[4] == 'explore' for a in acts)
    df.goal = None                                  # (drop the sweep check it started)
    acts = df.cycle(1.0, ROBOT, slam_map(), [FAR], plan_map(door_open=True))
    assert rg.state == ACTIVE                       # the same cycle the cells became free
    assert ('readmit', rg.id, ACTIVE, 'reason=path_appeared') in rec.rows
    assert acts[0][0] == 'send' and acts[0][5] == rg.id


# ------------------------------------------------------------------ 3. region identity
def test_3_region_identity():
    df, _ = make()
    df.cycle(0.0, ROBOT, slam_map(), [NEAR], plan_map())
    rid = region_of(df, 1.5).id
    df.cycle(1.0, ROBOT, slam_map(), [column(30 + 20)], plan_map())     # 1.0 m shift
    assert list(df.regions) == [rid]
    df.cycle(2.0, ROBOT, slam_map(), [column(50 + 30)], plan_map(door_open=True))   # 1.5 m on
    assert len(df.regions) == 2 and max(df.regions) != rid
    # the old region has no cluster: closed after 3 cycles
    df.cycle(3.0, ROBOT, slam_map(), [column(80)], plan_map(door_open=True))
    assert rid in df.regions
    df.cycle(4.0, ROBOT, slam_map(), [column(80)], plan_map(door_open=True))
    assert rid not in df.regions


# ------------------------------------------------------------------ 4. backoff
def test_4_backoff_durations():
    p = DFParams()
    assert [p.backoff(k) for k in range(1, 6)] == [20, 40, 80, 160, 160]


def test_4_backoff_sequence_from_failures():
    df, rec = make()
    t, durs = 0.0, []
    for _ in range(5):
        acts = df.cycle(t, ROBOT, slam_map(), [NEAR], plan_map())
        assert acts and acts[0][0] == 'send'
        rg = region_of(df, 1.5)
        acts = df.goal_done(t + 1, 'aborted', ROBOT)        # path exists: controller failure
        assert ('recovery',) in acts and rg.state == BACKOFF
        durs.append(rg.backoff_until - (t + 1))
        t = rg.backoff_until
    assert durs == [20, 40, 80, 160, 160]
    assert len(rec.events('failure')) == 5


# ------------------------------------------------------------------ 5. unobservable
def _reach_once(df, t, cluster, after=None):
    """The goal to `cluster` succeeds at t + 1; the frontier is then `after` (default: the
    same cluster), judged once reach_settle (2 s) has passed."""
    if df.goal is None:
        acts = df.cycle(t, ROBOT, slam_map(), [cluster], plan_map())
        assert acts[0][0] == 'send'
    df.goal_done(t + 1, 'succeeded', ROBOT)
    after = cluster if after is None else after
    df.cycle(t + 1, ROBOT, slam_map(), [after], plan_map())
    return df.cycle(t + 3, ROBOT, slam_map(), [after], plan_map())


def test_5_unobservable_after_two_reaches():
    df, rec = make()
    _reach_once(df, 0.0, NEAR)
    rg = region_of(df, 1.5)
    assert rg.reaches == 1 and rg.state != UNOBSERVABLE
    _reach_once(df, 10.0, NEAR)
    assert rg.state == UNOBSERVABLE and len(rec.events('unobservable')) == 1


def test_5_not_unobservable_when_shrunk():
    """Each visit leaves < 50 % of the cells the region had when the goal was sent."""
    df, _ = make()
    sizes = [20, 9, 4, 1]
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        _reach_once(df, 10.0 * i, NEAR[:a], after=NEAR[:b])
    rg = next(iter(df.regions.values()))
    assert rg.reaches == 0 and rg.state != UNOBSERVABLE


def test_5_moved_frontier_not_unobservable():
    df, _ = make()
    for i in range(4):
        _reach_once(df, 10.0 * i, column(30 + i), after=column(31 + i))
    rg = next(iter(df.regions.values()))
    assert rg.reaches == 0 and rg.state != UNOBSERVABLE


def test_5_reach_by_proximity():
    df, _ = make()
    acts = df.cycle(0.0, ROBOT, slam_map(), [NEAR], plan_map())
    gx, gy = acts[0][1], acts[0][2]
    df.cycle(1.0, (gx + 0.4, gy), slam_map(), [NEAR], plan_map())   # within 0.5 m
    assert df.goal['reached']


# ------------------------------------------------------------------ 6. wall frontiers
def test_6_wall_frontier_filter():
    s = slam_map()
    s.data[10, 20:50] = 100                           # a wall strip
    strip = np.array([(11, c) for c in range(20, 50)])
    df, rec = make()
    df.cycle(0.0, ROBOT, s, [strip, NEAR], plan_map())
    wall = next(r for r in df.regions.values() if abs(r.anchor[1] - 0.575) < 0.1)
    assert wall.state == WALL
    assert region_of(df, 1.5, 1.5).state == ACTIVE
    for t in (1.0, 2.0):
        df.cycle(t, ROBOT, s, [strip, NEAR], plan_map())
    assert len(rec.events('wall_frontier')) == 1      # once per region
    assert df.goal is None or df.goal['rid'] != wall.id


# ------------------------------------------------------------------ 7. goal point cost
def test_7_goal_point_cost_and_none():
    pm = plan_map()
    yy, xx = np.mgrid[0:H, 0:W]
    pm.data[:] = np.clip(np.abs(xx - 30) * 4, 0, 98)  # cost rises away from column 30
    pm.data[:, WALL_C] = 100
    df, _ = make()
    df.cycle(0.0, ROBOT, slam_map(), [column(42)], pm)  # rep x = 2.125 m, cost 48 there
    rg = region_of(df, 2.1)
    assert rg.state == ACTIVE
    assert pm.value(*rg.goal) <= 50
    pm2 = plan_map()
    pm2.data[:, 0:WALL_C] = 70                        # nothing <= 50 anywhere near
    pm2.data[:, WALL_C] = 100
    df2, _ = make()
    df2.cycle(0.0, ROBOT, slam_map(), [NEAR], pm2)
    assert region_of(df2, 1.5).state == DEFERRED


# ------------------------------------------------------------------ 8. en route
def test_8_deferred_en_route_no_failure():
    df, rec = make()
    acts = df.cycle(0.0, ROBOT, slam_map(), [FAR], plan_map(door_open=True))
    assert acts[0][0] == 'send'
    rg = region_of(df, 5.0)
    for t in (1.0, 2.0, 3.0):
        acts = df.cycle(t, ROBOT, slam_map(), [FAR], plan_map(door_open=False))
        assert acts == []                             # < 3 s unreachable: keep going
    acts = df.cycle(4.0, ROBOT, slam_map(), [FAR], plan_map(door_open=False))
    assert acts[0] == ('cancel', 'deferred_en_route')
    assert rg.state == DEFERRED
    assert df.goal is None or df.goal['kind'] == 'sweep'   # nothing ACTIVE: sweep at once
    assert rec.events('deferred_en_route') and not rec.events('failure')
    assert ('recovery',) not in acts


def test_8_en_route_resets_when_path_returns():
    df, _ = make()
    df.cycle(0.0, ROBOT, slam_map(), [FAR], plan_map(door_open=True))
    df.cycle(1.0, (1.1, 1.5), slam_map(), [FAR], plan_map(door_open=False))
    df.cycle(2.0, (1.2, 1.5), slam_map(), [FAR], plan_map(door_open=True))
    assert df.cycle(4.0, (1.3, 1.5), slam_map(), [FAR], plan_map(door_open=False)) == []
    assert df.goal is not None


def test_8_stall_is_failure():
    df, rec = make()
    df.cycle(0.0, ROBOT, slam_map(), [NEAR], plan_map())
    rg = region_of(df, 1.5)
    for t in range(1, 20):
        assert df.cycle(float(t), ROBOT, slam_map(), [NEAR], plan_map()) == []
    acts = df.cycle(20.0, ROBOT, slam_map(), [NEAR], plan_map())
    assert acts[0] == ('cancel', 'stall') and ('recovery',) in acts
    assert rg.state == BACKOFF and len(rec.events('failure')) == 1


def test_8_moving_robot_no_stall():
    df, _ = make()
    df.cycle(0.0, ROBOT, slam_map(), [column(110)], plan_map(door_open=True))
    for t in range(1, 25):
        assert df.cycle(float(t), (1.0 + 0.04 * t, 1.5), slam_map(), [column(110)],
                        plan_map(door_open=True)) == []


def test_8_goal_timeout_is_failure():
    df, rec = make()
    acts = df.cycle(0.0, ROBOT, slam_map(), [NEAR], plan_map())
    deadline = df.goal['deadline']
    assert deadline == pytest.approx(30 + 6 * region_of(df, 1.5).L)
    t, x = 1.0, 1.0
    while t <= deadline:
        x = 1.0 + 0.4 * math.sin(t / 3)             # keeps moving, never arrives
        assert df.cycle(t, (x, 1.0), slam_map(), [NEAR], plan_map()) == []
        t += 1.0
    acts = df.cycle(t, (x, 1.0), slam_map(), [NEAR], plan_map())
    assert acts[0] == ('cancel', 'goal_timeout') and rec.events('failure')


def test_8_blocked_obstacle_deferred_not_failure():
    df, rec = make()
    far = column(110)
    other = column(5, 0, 14)                          # a second region, far worse score
    df.cycle(0.0, ROBOT, slam_map(), [far], plan_map(door_open=True))
    rg = region_of(df, 5.5)
    person = np.array([[1.6, 1.5], [1.6, 1.55]])     # 0.6 m ahead, free on the planning map
    for t in range(1, 10):
        assert df.cycle(float(t), ROBOT, slam_map(), [far, other], plan_map(door_open=True),
                        obstacles=person) == []
    acts = df.cycle(10.0, ROBOT, slam_map(), [far, other], plan_map(door_open=True),
                    obstacles=person)
    assert acts[0] == ('cancel', 'blocked_obstacle')
    assert acts[1][0] == 'send' and acts[1][5] != rg.id      # goes elsewhere
    assert rg.state == DEFERRED and not rec.events('failure')
    # deferred for at least 10 s although a path exists
    for t in (11.0, 15.0, 19.0):
        df.cycle(t, (0.6, 0.5), slam_map(), [far, other], plan_map(door_open=True))
        assert rg.state == DEFERRED
    df.cycle(20.0, (0.6, 0.6), slam_map(), [far, other], plan_map(door_open=True))
    assert rg.state == ACTIVE
    assert ('readmit', rg.id, ACTIVE, 'reason=defer_expired') in rec.rows


def test_8_obstacle_on_static_wall_is_stall():
    """Lethal local cells that are lethal in the planning map too (a wall) are not a blocking
    obstacle: the stall rule applies."""
    df, rec = make()
    df.cycle(0.0, (2.5, 1.5), slam_map(), [column(110)], plan_map(door_open=True))
    wall = np.array([[3.0, 1.0], [3.0, 2.0]])
    for t in range(1, 20):
        df.cycle(float(t), (2.5, 1.5), slam_map(), [column(110)], plan_map(door_open=True),
                 obstacles=wall, path=np.array([[2.5, 1.5], [3.0, 1.0], [5.5, 1.5]]))
    acts = df.cycle(20.0, (2.5, 1.5), slam_map(), [column(110)], plan_map(door_open=True),
                    obstacles=wall, path=np.array([[2.5, 1.5], [3.0, 1.0], [5.5, 1.5]]))
    assert acts[0] == ('cancel', 'stall') and not rec.events('blocked_obstacle')


def test_8_nav2_abort_without_path_defers():
    df, rec = make()
    df.cycle(0.0, ROBOT, slam_map(), [FAR], plan_map(door_open=True))
    df.cycle(1.0, ROBOT, slam_map(), [FAR], plan_map(door_open=False))
    acts = df.goal_done(1.5, 'aborted', ROBOT)
    rg = region_of(df, 5.0)
    assert rg.state == DEFERRED and ('recovery',) not in acts and rg.failures == 0
    assert 'handling=deferred' in rec.events('failure')[0][3]


# ------------------------------------------------------------------ 9. sweep
def sweep_world():
    """Robot at x = 1; two regions behind the closed wall: B nearer (x 3.5), A farther (x 5.5)."""
    return [column(75, 22, 42), column(110, 40, 60)]


def run_sweep(df, t, robot, clusters, plan):
    """Drive the sweep: every check goal succeeds at once; returns the actions per cycle."""
    out = []
    acts = df.cycle(t, robot, slam_map(), clusters, plan)
    out.append((t, acts))
    for a in acts:
        if a[0] == 'send':
            df.goal_done(t, 'succeeded', robot)
    return out


def test_9_sweep_order_checks_gap_and_complete():
    df, rec = make()
    df.started = True
    cl = sweep_world()
    pm = plan_map(door_open=False)
    sent, t = [], 0.0
    while not df.done and t < 400:
        acts = df.cycle(t, ROBOT, slam_map(), cl, pm)
        for a in acts:
            if a[0] == 'send':
                assert a[4] == 'sweep'
                sent.append((t, a[5]))
                df.goal_done(t, 'succeeded', ROBOT)
        t += 1.0
    assert df.done and rec.events('complete')
    assert len(rec.events('sweep_start')) == 1
    a = region_of(df, 5.5).id
    b = region_of(df, 3.75).id
    # nearest path length first (B's check point is nearer), 2 checks each, >= 60 s apart
    assert sent[0][1] == b and sent[1][1] == a
    for rid in (a, b):
        ts = [s for s, r in sent if r == rid]
        assert len(ts) == 2 and ts[1] - ts[0] >= 60
        assert df.regions[rid].checks == 2
    # complete exactly when the last check is used: the cycle right after its dwell
    last_check = max(s for s, _ in sent)
    t_complete = next(r for r in rec.rows if r[0] == 'complete')
    assert 'DEFERRED=2' in t_complete[3]
    assert t - 1.0 == pytest.approx(last_check + 5.0)


def test_9_sweep_resumes_on_readmission():
    df, rec = make()
    df.started = True
    cl = sweep_world()
    acts = df.cycle(0.0, ROBOT, slam_map(), cl, plan_map(door_open=False))
    assert acts[0][4] == 'sweep'
    df.goal_done(0.0, 'succeeded', ROBOT)
    for t in (1.0, 2.0, 3.0, 4.0):
        assert df.cycle(t, ROBOT, slam_map(), cl, plan_map(door_open=True)) == []   # dwell
    acts = df.cycle(5.0, ROBOT, slam_map(), cl, plan_map(door_open=True))
    assert acts[0][0] == 'send' and acts[0][4] == 'explore' and not df.in_sweep


def test_9_backoff_readmitted_once_at_check():
    df, rec = make()
    df.cycle(0.0, ROBOT, slam_map(), [NEAR], plan_map())
    df.goal_done(1.0, 'aborted', ROBOT)                 # BACKOFF 20 s
    rg = region_of(df, 1.5)
    acts = df.cycle(2.0, ROBOT, slam_map(), [NEAR], plan_map())
    assert acts[0][4] == 'sweep'                        # nothing ACTIVE: sweep at once
    df.goal_done(2.0, 'succeeded', ROBOT)
    acts = df.cycle(7.0, ROBOT, slam_map(), [NEAR], plan_map())
    assert rg.backoff_readmitted and ('readmit', rg.id, ACTIVE, 'reason=sweep') in rec.rows
    assert acts[0][4] == 'explore'


def test_9_unobservable_one_check():
    df, rec = make()
    _reach_once(df, 0.0, NEAR)
    _reach_once(df, 10.0, NEAR)
    rg = region_of(df, 1.5)
    assert rg.state == UNOBSERVABLE
    sent, t = 0, 14.0
    if df.goal is not None:                       # its sweep check went out at once
        assert df.goal['kind'] == 'sweep'
        sent += 1
        df.goal_done(t, 'succeeded', ROBOT)
    while not df.done and t < 200:
        for a in df.cycle(t, ROBOT, slam_map(), [NEAR], plan_map()):
            if a[0] == 'send':
                sent += 1
                df.goal_done(t, 'succeeded', ROBOT)
        t += 1.0
    assert sent == 1 and rg.checks == 1 and df.done


def test_9_dfns_completes_immediately():
    df, rec = make(sweep=False)
    df.started = True
    acts = df.cycle(0.0, ROBOT, slam_map(), sweep_world(), plan_map(door_open=False))
    assert acts[0][0] == 'complete' and not rec.events('sweep_start')
    assert acts[0][1].get(DEFERRED) == 2


def test_9_no_target_before_start():
    df, _ = make()
    acts = df.cycle(0.0, ROBOT, slam_map(), sweep_world(), plan_map(door_open=False))
    assert acts == [('no_target',)] and not df.done


# ------------------------------------------------------------------ 10. DFNG
def test_10_dfng_sends_unreachable_and_defers_after_failure():
    df, rec = make(gate=False)
    acts = df.cycle(0.0, ROBOT, slam_map(), [FAR], plan_map(door_open=False))
    rg = region_of(df, 5.0)
    assert acts[0][0] == 'send' and acts[0][5] == rg.id   # unreachable, sent anyway
    for t in (1.0, 2.0, 3.0, 4.0, 5.0):                  # no en-route deferral in DFNG
        assert df.cycle(t, (1.0 + 0.1 * t, 1.5), slam_map(), [FAR],
                        plan_map(door_open=False)) == []
    df.goal_done(6.0, 'aborted', (1.5, 1.5))
    assert rg.state == DEFERRED and rec.events('failure')
    df.cycle(7.0, (1.5, 1.5), slam_map(), [FAR], plan_map(door_open=False))
    assert rg.state == DEFERRED                           # until a path appears
    if df.goal is not None:                               # the sweep went to look at it
        assert df.goal['kind'] == 'sweep'
    df.cycle(8.0, (1.5, 1.5), slam_map(), [FAR], plan_map(door_open=True))
    assert rg.state == ACTIVE
    assert ('readmit', rg.id, ACTIVE, 'reason=path_appeared') in rec.rows


def test_10_df_never_sends_unreachable():
    df, rec = make()
    for t in range(5):
        acts = df.cycle(float(t), ROBOT, slam_map(), [FAR], plan_map(door_open=False))
        assert not any(a[0] == 'send' for a in acts)


# ------------------------------------------------------------------ 11. determinism, speed
def scenario_trace():
    df, rec = make()
    cl = [NEAR, FAR, column(90, 0, 12)]
    out = []
    for t in range(40):
        pm = plan_map(door_open=(t // 7) % 2 == 1)
        acts = df.cycle(float(t), (1.0 + 0.02 * t, 1.5), slam_map(), cl, pm)
        out.append(acts)
        if any(a[0] == 'send' for a in acts) and t % 3 == 0:
            out.append(df.goal_done(float(t) + 0.5, 'aborted', ROBOT))
    return out, rec.rows


def test_11_deterministic():
    a = scenario_trace()
    b = scenario_trace()
    assert a == b


def inflate(grid, res):
    """A Nav2-like global costmap from a SLAM grid: lethal at occupied cells, inscribed (99)
    within 0.175 m, exponential decay (scale 3) to 0.55 m, unknown kept."""
    from scipy.ndimage import distance_transform_edt
    occ = grid >= 50
    d = distance_transform_edt(~occ) * res
    cost = np.zeros(grid.shape, np.int16)
    raw = 252 * np.exp(-3.0 * (d - 0.175))
    band = (d > 0.175) & (d <= 0.55)
    cost[band] = (1 + (97 * (raw[band] - 1)) / 251).astype(np.int16)
    cost[(d <= 0.175)] = 99
    cost[occ] = 100
    cost[grid < 0] = -1
    return cost


def test_11_performance_largest_map():
    """frontier extraction + Dijkstra + scoring < 100 ms on the largest real map (maze, 395 x
    450 cells; the spec's ~463 x 344 is about the same size)."""
    from test_failure_aware import node_methods
    import types
    m = np.load(Path(__file__).parent / 'data' / 'maze_final_map.npz')
    grid = m['grid'].astype(np.int16)
    ox, oy, res = m['info'][:3]
    ns = node_methods('fill_speckles', 'find_frontiers', 'cluster_frontiers')
    node = types.SimpleNamespace(fill_min_free=4, fill_passes=3, min_frontier_size=12)
    for k, f in ns.items():
        f.__globals__.update(FREE=0, UNKNOWN=-1, deque=__import__('collections').deque)
        setattr(node, k, types.MethodType(f, node))
    slam = Grid(grid, ox, oy, res)
    plan = Grid(inflate(grid, res), ox, oy, res)
    free = np.argwhere(plan.data == 0)
    r, c = free[len(free) // 2]
    robot = plan.world(r, c)
    df, _ = make()
    times = []
    for i in range(5):
        t0 = time.perf_counter()
        mask = node.find_frontiers(grid)
        clusters = [np.array(cc) for cc in node.cluster_frontiers(mask, grid.shape[1],
                                                                   grid.shape[0])]
        df.cycle(float(i), robot, slam, clusters, plan)
        times.append(time.perf_counter() - t0)
    assert len(clusters) > 0 and len(df.regions) > 0
    assert sorted(times)[2] < 0.100, f'median cycle {sorted(times)[2] * 1000:.0f} ms'


def test_11_ties_lower_region_id():
    """Two regions with the same size and path length: the lower id is chosen."""
    df, _ = make()
    left, right = column(10, 20, 40), column(10 + 20, 20, 40)    # 1.0 m apart, x 0.5 / 1.5
    acts = df.cycle(0.0, (1.025, 1.5), slam_map(), [left, right], plan_map())
    a, b = sorted(df.regions)
    assert df.regions[a].score == pytest.approx(df.regions[b].score)
    assert acts[0][5] == a


def test_12_node_fallback_map():
    """deferred_node.inflate_inscribed (needs ROS sourced, else skipped)."""
    pytest.importorskip('rclpy')
    from autonomous_exploration.deferred_node import inflate_inscribed
    g = Grid(np.array([[-1, 0, 0, 0, 0, 0, 0, 100, 0]]), 0, 0, RES)
    assert inflate_inscribed(g).data.tolist() == [[-1, 0, 0, 0, 99, 99, 99, 100, 99]]


# ------------------------------------------------------------------ dev-check revision (3 Dec)
def test_r1_instant_reach_no_loop():
    """Goal inside Nav2's tolerance: every goal succeeds at once and the frontier stays. Seen in
    the dev check (warehouse DF_01, maze DF_07, warehouse DFNS_10: 5800-7600 goals to one region,
    each re-dispatch restarted the 2 s settle time so the reach was never judged). The region
    must wait to be judged, become UNOBSERVABLE after 2 reaches, and get few goals."""
    df, rec = make()
    sends = 0
    t = 0.0
    while t < 30.0:
        acts = df.cycle(t, ROBOT, slam_map(), [NEAR], plan_map())
        sends += sum(a[0] == 'send' for a in acts)
        if df.goal is not None:
            df.goal_done(t + 0.1, 'succeeded', ROBOT)
        t += 0.1
    rg = region_of(df, 1.5)
    assert rg.state == UNOBSERVABLE
    assert len(rec.events('unobservable')) == 1
    assert sends <= 4


def test_r1_settling_region_not_selected_but_others_are():
    """While one region's reach is being judged, another ACTIVE region is served."""
    df, _ = make()
    other = column(10)                                # x = 0.5 m
    acts = df.cycle(0.0, ROBOT, slam_map(), [NEAR, other], plan_map())
    first = acts[0][5]
    df.goal_done(0.5, 'succeeded', ROBOT)
    acts = df.cycle(0.6, ROBOT, slam_map(), [NEAR, other], plan_map())
    assert acts and acts[0][0] == 'send' and acts[0][5] != first
