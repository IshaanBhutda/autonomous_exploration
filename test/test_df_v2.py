"""
df-v2 rules (deferred.py), offline tests. Same synthetic world as test_deferred.py (wall at
x = 3.0 m, door y 1.25-1.75 m).

  1. Misregistration tolerance (obstacle_wall_clearance, 0.3 m): a lethal local-costmap cell
     with a planning-map cell >= 99 within 0.3 m is a shifted wall, not an obstacle; the
     slowdown falls through to the 20 s stall rule. <= 0 = df-v1.
  2. Repeat backstop (obstacle_repeat_window, 120 s): a second blocked_obstacle cancel of the
     same region within 120 s is a controller failure (failure row, BACKOFF, recovery).
     <= 0 = df-v1.
"""
import numpy as np
import pytest

from autonomous_exploration.deferred import ACTIVE, BACKOFF, DEFERRED, Grid

from test_deferred import RES, ROBOT, column, make, plan_map, region_of, slam_map

# ------------------------------------------------------------------ 1. wall clearance
R_WALL = (2.2, 1.0)                                   # robot 0.8 m west of the wall
PATH = np.array([[2.2, 1.0], [2.7, 1.3], [3.0, 1.5], [5.5, 1.5]])   # through the door
SHIFTED_WALL = np.array([[2.85, 1.05], [2.85, 1.10]])   # 0.15 m west of the true wall
NEAR_WALL_PERSON = np.array([[2.6, 1.2], [2.6, 1.25]])  # >= 0.4 m from any wall cell


def run_static(df, robot, obstacles, until, path=None):
    """Robot stays put from t = 1 .. until with these local obstacles; returns the actions of
    the cycle at which something happened (or [])."""
    far = [column(110)]
    for t in range(1, until + 1):
        acts = df.cycle(float(t), robot, slam_map(), far, plan_map(door_open=True),
                        obstacles=obstacles, path=path)
        if acts:
            return float(t), acts
    return None, []


def start(df, robot):
    acts = df.cycle(0.0, robot, slam_map(), [column(110)], plan_map(door_open=True))
    assert acts and acts[0][0] == 'send'


def test_v2_shifted_wall_is_not_an_obstacle():
    df, rec = make()                                   # df-v2 defaults
    start(df, R_WALL)
    t, acts = run_static(df, R_WALL, SHIFTED_WALL, 25, PATH)
    assert t == 20.0 and acts[0] == ('cancel', 'stall')
    assert not rec.events('blocked_obstacle') and rec.events('failure')


def test_v1_behaviour_kept_with_clearance_zero():
    df, rec = make(obstacle_wall_clearance=0.0, obstacle_repeat_window=0.0)
    start(df, R_WALL)
    t, acts = run_static(df, R_WALL, SHIFTED_WALL, 25, PATH)
    assert t == 10.0 and acts[0] == ('cancel', 'blocked_obstacle')


def test_v2_obstacle_beyond_clearance_still_blocks():
    df, rec = make()
    start(df, R_WALL)
    t, acts = run_static(df, R_WALL, NEAR_WALL_PERSON, 25, PATH)
    assert t == 10.0 and acts[0] == ('cancel', 'blocked_obstacle')
    assert not rec.events('failure')


def test_v2_clearance_radius_and_inscribed_value():
    df, _ = make()
    d = np.zeros((60, 120), np.int16)
    d[30, 60] = 99                                     # one inscribed cell, centre (3.025, 1.525)
    df.plan = Grid(d, 0.0, 0.0, RES)
    assert df._wall_near(3.025 - 0.29, 1.525)          # 0.29 m: within 0.3 m
    assert not df._wall_near(3.025 - 0.32, 1.525)      # 0.32 m: outside
    d[30, 60] = 98                                     # 98 is traversable, not a wall
    assert not df._wall_near(3.025 - 0.1, 1.525)
    df.p.obstacle_wall_clearance = 0.0
    d[30, 60] = 100
    assert not df._wall_near(3.025 - 0.1, 1.525)       # off


# ------------------------------------------------------------------ 2. repeat backstop
PERSON = np.array([[1.6, 1.5], [1.6, 1.55]])          # 0.6 m ahead, open floor


def block_twice(**kw):
    """far region blocked at t = 10 (robot goes to 'other'), 'other' reached at 21.5, far
    re-dispatched at 22 and blocked again from 22 on. Returns (df, rec, far region, actions of
    the second blocking cycle, its time)."""
    df, rec = make(sweep=False, **kw)
    far, other = column(110), column(5, 0, 14)
    pm = plan_map(door_open=True)
    df.cycle(0.0, ROBOT, slam_map(), [far], pm)
    rg = region_of(df, 5.5)
    for t in range(1, 11):
        acts = df.cycle(float(t), ROBOT, slam_map(), [far, other], pm, obstacles=PERSON)
    assert acts[0] == ('cancel', 'blocked_obstacle') and acts[1][5] != rg.id
    for t in range(11, 22):
        df.cycle(float(t), ROBOT, slam_map(), [far, other], pm)
    assert rg.state == ACTIVE
    df.goal_done(21.5, 'succeeded', ROBOT)             # 'other' done
    acts = df.cycle(22.0, ROBOT, slam_map(), [far, other], pm)
    assert acts[0][0] == 'send' and acts[0][5] == rg.id
    for t in range(23, 40):
        acts = df.cycle(float(t), ROBOT, slam_map(), [far, other], pm, obstacles=PERSON)
        if acts:
            return df, rec, rg, acts, float(t)
    raise AssertionError('not blocked again')


def test_v2_second_block_within_window_is_failure():
    df, rec, rg, acts, t = block_twice()
    assert t == 32.0
    assert acts[0] == ('cancel', 'blocked_repeat') and ('recovery',) in acts
    assert rg.state == BACKOFF and rg.failures == 1
    f = rec.events('failure')
    assert len(f) == 1 and 'why=blocked_repeat' in f[0][3]
    assert len(rec.events('blocked_obstacle')) == 1    # the second one is the failure


def test_v2_second_block_outside_window_is_deferral():
    df, rec, rg, acts, t = block_twice(obstacle_repeat_window=15.0)   # 22 s apart > 15 s
    assert acts[0] == ('cancel', 'blocked_obstacle')
    assert rg.state == DEFERRED and rg.failures == 0 and not rec.events('failure')
    assert len(rec.events('blocked_obstacle')) == 2


def test_v1_repeat_off():
    df, rec, rg, acts, t = block_twice(obstacle_repeat_window=0.0)
    assert acts[0] == ('cancel', 'blocked_obstacle') and rg.failures == 0


def test_v2_repeat_is_per_region():
    """A block of another region does not arm the backstop for this one."""
    df, rec = make(sweep=False)
    far, other = column(110), column(5, 0, 14)
    df.cycle(0.0, ROBOT, slam_map(), [far], plan_map(door_open=True))     # goal: far
    rg_far = region_of(df, 5.5)
    df.cycle(0.5, ROBOT, slam_map(), [far, other], plan_map(door_open=True))
    rg_other = region_of(df, 0.25)
    assert df.goal['rid'] == rg_far.id
    rg_other.last_blocked = 5.0                        # the other region was blocked at 5 s
    for t in range(1, 11):
        acts = df.cycle(float(t), ROBOT, slam_map(), [far, other], plan_map(door_open=True),
                        obstacles=PERSON)
    assert acts[0] == ('cancel', 'blocked_obstacle') and rg_far.failures == 0
