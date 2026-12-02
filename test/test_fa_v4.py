"""
FA v4 (2 Dec): phantom filter (passage confirmation), waiting budgets + stopping rule,
per-scan open check, fa_wait ablation switch.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest test -q -p no:cacheprovider

World and helpers as in test_failure_aware.py (wall at x = 5 m, door y in [2.5, 3.5]).
"""
import math
import types

import numpy as np
import pytest

from autonomous_exploration.failure_aware import FailureAware, Passage
from test_failure_aware import FRAME, GOAL, ROBOT, feed, node_methods, room


def door_pts(n, x=4.97, y0=2.7, y1=3.3):
    """n lidar endpoints on the closed door's face (robot side)."""
    return np.c_[np.full(n, x), np.linspace(y0, y1, n)]


def closed_door(**kw):
    """Door seen open (5 map updates), then closed: one blocked passage, never confirmed."""
    fa = FailureAware(confirm_passages=True, **kw)
    t = feed(fa, [room('open')] * 5)
    t = feed(fa, [room('closed')], t0=t)
    return fa, t


def statuses(fa):
    return [(st, p.id) for _, st, p in fa.drain_events()]


# ------------------------------------------------------------------ phantom filter
def test_unconfirmed_passage_is_phantom_and_target_judged_on_map():
    fa, t = closed_door()
    assert len(fa.passages) == 1 and fa.passages[0].blocked
    assert statuses(fa) == [('unconfirmed', fa.passages[0].id)]
    # no lidar endpoint on the door: phantom -> the target is judged on the map without it
    assert fa.assess(ROBOT, GOAL)['kind'] == 'open'


def test_confirmed_passage_blocks_target():
    fa, t = closed_door()
    fa.drain_events()
    fa.update_scan(door_pts(3), t + 0.2)
    assert fa.passages[0].status == 'confirmed'
    assert statuses(fa) == [('confirmed', fa.passages[0].id)]
    a = fa.assess(ROBOT, GOAL)
    assert a['kind'] == 'blocked_passage' and a['passages'] == [fa.passages[0]]
    assert 'wait_raw' in a


def test_confirmation_needs_three_endpoints_within_two_seconds():
    fa, t = closed_door()
    fa.update_scan(door_pts(2), t + 0.2)                 # 2 endpoints: not enough
    assert fa.passages[0].status == 'unconfirmed'
    fa.update_scan(door_pts(1), t + 2.5)                 # 3rd one 2.3 s after: outside window
    assert fa.passages[0].status == 'unconfirmed'
    fa.update_scan(door_pts(2), t + 3.0)                 # 1 + 2 within 0.5 s
    assert fa.passages[0].status == 'confirmed'


def test_endpoints_one_cell_off_the_passage_count_but_not_two():
    fa, t = closed_door()
    # door cells at x in [4.95, 5.05); one cell (0.05 m) before = x 4.90-4.95 counts
    fa.update_scan(door_pts(3, x=4.92), t + 0.2)
    assert fa.passages[0].status == 'confirmed'
    fa2, t2 = closed_door()
    fa2.update_scan(door_pts(3, x=4.82), t2 + 0.2)       # 3 cells off: does not count
    assert fa2.passages[0].status == 'unconfirmed'


def test_confirmation_expires_after_60_s():
    fa, t = closed_door()
    fa.update_scan(door_pts(3), t + 0.2)
    fa.drain_events()
    fa.update_scan(np.array([[1.0, 1.0]]), t + 59.0)     # no endpoint on the door
    assert fa.passages[0].status == 'confirmed'
    fa.update_scan(np.array([[1.0, 1.0]]), t + 61.0)
    assert fa.passages[0].status == 'expired'
    assert statuses(fa) == [('expired', fa.passages[0].id)]
    assert fa.assess(ROBOT, GOAL)['kind'] == 'open'
    fa.update_scan(door_pts(3), t + 62.0)                # seen again: confirmed again
    assert fa.passages[0].status == 'confirmed'
    assert fa.assess(ROBOT, GOAL)['kind'] == 'blocked_passage'


def test_open_passage_has_no_status_and_raw_occupancy_untouched():
    fa, t = closed_door()
    raw = fa.occ.copy()
    assert fa.phantom.any() and not (fa.occ_nav & fa.phantom).any()
    assert (fa.occ == raw).all() and fa.occ[fa.phantom].all()   # passage learning sees the door
    feed(fa, [room('open')], t0=t + 1)
    assert fa.passages[0].blocked is False and fa.passages[0].status is None
    assert not fa.phantom.any()


def test_no_confirmed_passage_and_still_cut_off_is_geometric_not_given_up():
    # passages too small to count (min_passage_cells huge): the closed door is just 'changed'
    kw = dict(min_passage_cells=10 ** 6)
    fa_v4 = FailureAware(confirm_passages=True, **kw)
    fa_v3 = FailureAware(confirm_passages=False, **kw)
    for fa in (fa_v4, fa_v3):
        t = feed(fa, [room('open')] * 5)
        feed(fa, [room('closed')], t0=t)
    assert fa_v4.assess(ROBOT, GOAL)['kind'] == 'geometric'
    assert fa_v3.assess(ROBOT, GOAL)['kind'] == 'given_up'


def test_baseline_default_unchanged_without_confirmation():
    fa = FailureAware()                                  # confirm_passages False (WS/NF/LF)
    t = feed(fa, [room('open')] * 5)
    feed(fa, [room('closed')], t0=t)
    assert fa.assess(ROBOT, GOAL)['kind'] == 'blocked_passage'
    assert fa.classify_failure(ROBOT, GOAL) == 'dynamic_passage'
    assert fa.phantom is None and fa.events == []


def test_obstacle_wait_cap_separate_from_passage_cap():
    fa = FailureAware(max_wait=60.0, obstacle_max_wait=180.0)
    assert fa.max_wait == 60.0 and fa.obstacle_max_wait == 180.0
    assert FailureAware(max_wait=50.0).obstacle_max_wait == 50.0   # v3 default: same cap


# ------------------------------------------------------------------ waiting spot
def test_wait_spot_sees_the_door_within_2_m_on_robot_side():
    fa, t = closed_door()
    fa.update_scan(door_pts(3), t + 0.2)
    p = fa.passages[0]
    cx, cy = p.centroid(fa.frame)
    s = fa.wait_spot(ROBOT, p, max_dist=2.0)
    assert s is not None
    assert s[0] < 5.0                                    # robot's side of the wall
    assert 0.6 <= math.hypot(s[0] - cx, s[1] - cy) <= 2.0
    ign = np.zeros((FRAME.h, FRAME.w), bool)
    for rc in p.cells:
        ign[rc] = True
    from autonomous_exploration.failure_aware import dilate
    assert fa.line_of_sight(s, (cx, cy), ignore=dilate(ign, 1))
    assert not fa.line_of_sight(s, (cx, cy))             # the closed door itself is in the way


def test_wait_spot_none_when_nothing_within_range():
    fa, t = closed_door()
    fa.update_scan(door_pts(3), t + 0.2)
    assert fa.wait_spot(ROBOT, fa.passages[0], max_dist=0.5) is None   # < min_dist 0.6


def test_wait_spot_must_see_the_passage():
    """A spot within 2 m but behind a wall from the door does not count."""
    fa = FailureAware(confirm_passages=True)
    g_open, g_closed = room('open'), room('closed')
    for g in (g_open, g_closed):
        # wall from (3.4, 0) to (3.4, 4.6) (left part only), room opening at the top
        r1, c = FRAME.cell(3.4, 4.6)
        g[:r1, c:c + 2] = 100
    t = feed(fa, [g_open] * 5)
    feed(fa, [g_closed], t0=t)
    fa.update_scan(door_pts(3), t + 1.2)
    p = fa.passages[0]
    # robot at (2, 3): left of the inner wall; every spot it can reach within 2 m of the door
    # lies right of x = 3.4 (it can get there round the top of the wall)
    s = fa.wait_spot(ROBOT, p, max_dist=2.0)
    assert s is not None and s[0] > 3.45


# ------------------------------------------------------------------ explore_node bookkeeping
def P(pid=1, blocked=True, status='confirmed', mean=30.0):
    p = Passage(pid, {(60, 100)}, 0.0, blocked, prior_blocked=mean, prior_n=1.0)
    p.status = status
    return p


class V4Stub:
    def __init__(self, fa_wait=True, max_wait=60.0):
        self.t = 0.0
        self.log = []
        self.fa_wait, self.max_wait = fa_wait, max_wait
        self.blocked_excl = []
        self.blacklist_clear_period = 30.0
        self.blacklist_radius, self.permanent, self.blacklist = 0.7, [], []
        self.final_wait_cap, self.wait_spot_dist, self.stage_distance = 120.0, 2.0, 1.0
        self.fw = self.wait_ctx = None
        self.goal_active, self.plan_pending, self.motion = False, None, None
        self.logged_rejects = set()
        self.sent, self.requests = [], []
        self.robot = (2.0, 3.0)
        self.waiting_for = self.target_frontier = None
        self.goal_kind, self.stage_target = 'frontier', None
        self.approached = []
        spot = self.spot = [(2.2, 3.0)]
        self.fa = types.SimpleNamespace(
            passages=[], frame=FRAME,
            wait_spot=lambda robot, p, max_dist=2.0: spot[0],
            assess=lambda robot, g: dict(kind=self.kind), safe_goal=lambda r, g: (g[0] - 0.3, g[1]),
            final_wait_ok=lambda p: p.status == 'confirmed')      # v4 confirmation mode
        self.kind = 'blocked_passage'
        for name, fn in node_methods('no_wait_reason', 'exclude_blocked', 'final_wait_step',
                                     'passage_info', 'exclusion_state', 'log_reject',
                                     'check_wait_open', 'dispatch').items():
            if name == 'passage_info':
                setattr(self, name, staticmethod(fn).__func__)
            else:
                setattr(self, name, types.MethodType(fn, self))

    def now_sec(self):
        return self.t

    def get_logger(self):
        return types.SimpleNamespace(info=lambda *a, **k: None, warn=lambda *a, **k: None)

    def log_decision(self, event, kind='', x=float('nan'), y=float('nan'), dist=float('nan'),
                     wait=float('nan'), score=float('nan'), detail=''):
        self.log.append((self.t, event, kind, detail))

    def send_goal(self, x, y, rx, ry):
        self.sent.append((x, y))
        self.robot = (x, y)

    def get_robot_xy(self, quiet=False):
        return self.robot

    def request_or_dispatch(self, req):
        self.requests.append(req)


def test_no_wait_reason():
    n = V4Stub()
    ps = [P()]
    assert n.no_wait_reason(dict(kind='blocked_passage', wait_raw=30.0, passages=ps)) is None
    assert n.no_wait_reason(dict(kind='blocked_passage', wait_raw=60.0, passages=ps)) is None
    assert n.no_wait_reason(dict(kind='blocked_passage', wait_raw=61.0,
                                 passages=ps)) == 'wait_too_long'
    assert n.no_wait_reason(dict(kind='given_up', passages=ps)) == 'budget'
    assert n.no_wait_reason(dict(kind='given_up', passages=[])) is None     # plain reject
    assert n.no_wait_reason(dict(kind='blocked_obstacle', wait=10.0)) is None
    assert n.no_wait_reason(dict(kind='open')) is None
    nw = V4Stub(fa_wait=False)
    assert nw.no_wait_reason(dict(kind='blocked_passage', wait_raw=5.0, passages=ps)) == 'no_wait'
    assert nw.no_wait_reason(dict(kind='blocked_obstacle', wait=5.0)) == 'no_wait'


def test_blocked_exclusion_lasts_30_s():
    n = V4Stub()
    n.exclude_blocked(5.0, 3.0, [P()], 'wait_too_long')
    assert n.exclusion_state(5.2, 3.0, 10.0) == 'blocked'
    assert n.exclusion_state(5.2, 3.0, 31.0) is None
    assert [e[1:3] for e in n.log] == [('reject', 'wait_too_long')]


def run_final_wait(n, until, dt=1.0):
    while n.t <= until:
        if not n.final_wait_step(*n.robot):
            return n.t
        n.t += dt
    return None


def test_final_wait_lasts_twice_the_mean_then_completes():
    n = V4Stub()
    p = P(mean=25.0)
    n.fa.passages = [p]
    n.exclude_blocked(5.0, 3.0, [p], 'wait_too_long')
    end = run_final_wait(n, 500)
    assert p.final_done
    kinds = [e[2] for e in n.log if e[1] == 'final_wait']
    assert kinds[:2] == ['start', 'wait'] and kinds[-1] == 'done'
    t_wait = next(e[0] for e in n.log if e[1:3] == ('final_wait', 'wait'))
    t_done = next(e[0] for e in n.log if e[1:3] == ('final_wait', 'done'))
    assert 2 * p.mean_blocked() <= t_done - t_wait <= 2 * p.mean_blocked() + 1.0
    assert end is not None and end == t_done + 1.0       # next call: nothing left -> complete
    assert n.final_wait_step(*n.robot) is False           # only once per passage


def test_final_wait_capped_at_120_s_and_stages_first():
    n = V4Stub()
    n.robot = (0.0, 0.0)                                  # far from the spot (2.2, 3.0)
    p = P(mean=300.0)
    n.fa.passages = [p]
    n.exclude_blocked(5.0, 3.0, [p], 'budget')
    run_final_wait(n, 1000)
    assert n.sent == [(2.2, 3.0)]                         # drove to the waiting spot first
    t_wait = next(e[0] for e in n.log if e[1:3] == ('final_wait', 'wait'))
    t_done = next(e[0] for e in n.log if e[1:3] == ('final_wait', 'done'))
    assert 120.0 <= t_done - t_wait <= 121.0


def test_final_wait_skipped_without_waiting_or_confirmation():
    for n, p in ((V4Stub(fa_wait=False), P()), (V4Stub(), P(status='expired')),
                 (V4Stub(), P(status='unconfirmed'))):
        n.fa.passages = [p]
        n.exclude_blocked(5.0, 3.0, [p], 'no_wait')
        assert n.final_wait_step(*n.robot) is False
        assert p.final_done and n.sent == []
        assert ('final_wait', 'skip') in [e[1:3] for e in n.log]


def test_final_wait_no_spot_marks_done():
    n = V4Stub()
    n.spot[0] = None
    p = P()
    n.fa.passages = [p]
    n.exclude_blocked(5.0, 3.0, [p], 'no_wait_spot')
    n.final_wait_step(*n.robot)
    assert p.final_done and ('final_wait', 'no_spot') in [e[1:3] for e in n.log]


def test_final_wait_stops_when_passage_opens():
    n = V4Stub()
    p = P()
    n.fa.passages = [p]
    n.exclude_blocked(5.0, 3.0, [p], 'wait_too_long')
    n.final_wait_step(*n.robot)
    assert n.fw is not None and n.wait_ctx is not None
    p.blocked = False
    n.t = 5.0
    assert n.final_wait_step(*n.robot) is False and n.fw is None
    assert not p.final_done


def test_scan_check_sends_goal_as_soon_as_open():
    n = V4Stub()
    n.wait_ctx = dict(target=(5.5, 3.0), kind='blocked_passage', t0=0.0, size=40, score=-3.0)
    n.exclude_blocked(5.5, 3.0, [P()], 'wait_too_long')
    n.t = 3.0
    n.check_wait_open()
    assert n.requests == []                               # still blocked
    n.kind = 'open'
    n.goal_active = True
    n.check_wait_open()
    assert n.requests == []                               # never while a goal is out
    n.goal_active = False
    n.t = 3.2
    n.check_wait_open()
    assert len(n.requests) == 1
    r = n.requests[0]
    assert (r['fx'], r['fy']) == (5.5, 3.0) and r['kind'] == 'open'
    assert n.wait_ctx['t_open'] == 3.2 and n.target_frontier == (5.5, 3.0)
    assert n.blocked_excl == []                           # its exclusion is lifted


def test_dispatch_logs_opened_with_delay():
    n = V4Stub()
    n.wait_ctx = dict(target=(5.5, 3.0), kind='blocked_passage', t0=10.0, t_open=40.0,
                      pinfo='pid=1')
    n.t = 40.6
    n.dispatch(dict(fx=5.5, fy=3.0, gx=5.2, gy=3.0, rx=2.0, ry=3.0, dist=3.5, size=40,
                    score=-3.0, kind='open'))
    rows = [e for e in n.log if e[1] == 'opened']
    assert len(rows) == 1 and rows[0][2] == 'blocked_passage'
    assert rows[0][3].startswith('delay=0.60s')
    assert n.wait_ctx is None and n.sent == [(5.2, 3.0)]
    n.log.clear()
    n.dispatch(dict(fx=9.0, fy=3.0, gx=9.0, gy=3.0, rx=2.0, ry=3.0, dist=7.0, size=40,
                    score=-3.0, kind='open'))
    assert [e for e in n.log if e[1] == 'opened'] == []


def test_phantom_passage_never_used_as_fallback_blocker():
    """Goal cut off by a closure too small to be a passage; the only passage (door at x = 5)
    is unconfirmed. v4: geometric (judged on the map). Using the phantom in the 'several
    passages together' fallback would make it blocked_passage and the robot would wait."""
    def world(closed):
        g = room('closed' if closed else 'open')
        _, c7 = FRAME.cell(7.0, 0)
        g[:, c7] = 100                                   # 1-cell wall at x = 7 m
        r0, _ = FRAME.cell(0, 2.5)
        r1, _ = FRAME.cell(0, 3.5)
        g[r0:r1, c7] = 100 if closed else 0              # its gap: 20 changed cells
        return g
    fa = FailureAware(confirm_passages=True, min_passage_cells=30)
    t = feed(fa, [world(False)] * 5)
    feed(fa, [world(True)], t0=t)
    assert len(fa.passages) == 1 and fa.passages[0].status == 'unconfirmed'
    assert fa.reachable('optimistic', ROBOT, GOAL)
    assert fa.assess(ROBOT, GOAL)['kind'] == 'geometric'


def test_wait_spot_not_behind_a_baffle():
    """A short wall (x = 4.3 m, y 2-4 m) in front of the door: cells behind it are nearer to the
    door than any cell that can see it, but the robot could not see the door open from there."""
    def world(closed):
        g = room('closed' if closed else 'open')
        r0, c = FRAME.cell(4.3, 2.0)
        r1, _ = FRAME.cell(4.3, 4.0)
        g[r0:r1, c:c + 2] = 100
        return g
    fa = FailureAware(confirm_passages=True)
    t = feed(fa, [world(False)] * 5)
    feed(fa, [world(True)], t0=t)
    fa.update_scan(door_pts(3), t + 0.2)
    p = fa.passages[0]
    assert p.status == 'confirmed'
    s = fa.wait_spot(ROBOT, p, max_dist=2.0)
    assert s is not None
    assert not (s[0] < 4.4 and 2.0 <= s[1] <= 4.0), s
