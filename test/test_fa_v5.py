"""
FA v5 (2 Dec): passages from live lidar evidence (seen free AND hit, not near static cells,
blocked only with a hit in the last 2 s) and the wall-hugging frontier filter.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest test -q -p no:cacheprovider

World as in test_failure_aware.py (wall at x = 5 m, door y in [2.5, 3.5]). Scans are simulated:
360 beams from the robot, marched over the TRUE grid until they hit an occupied cell.
"""
import math

import numpy as np

from autonomous_exploration.failure_aware import FailureAware
from test_failure_aware import FRAME, GOAL, ROBOT, RES, node_methods, room

FA5 = dict(live_passages=True)


def scan(truth, origin=ROBOT, n=360, rmax=12.0):
    a = np.linspace(-math.pi, math.pi, n, endpoint=False)
    pts = []
    for ang in a:
        for r in np.arange(0.05, rmax, RES / 2):
            x, y = origin[0] + r * math.cos(ang), origin[1] + r * math.sin(ang)
            rr, cc = FRAME.cell(x, y)
            if not FRAME.inside(rr, cc):
                break
            if truth[rr, cc] >= 50:
                pts.append((x, y))
                break
    return np.array(pts)


def run(fa, slam, truth, t0, t1, dt=0.2, map_every=1.0, origin=ROBOT):
    """Feed scans of `truth` every dt s and the SLAM map `slam` every map_every s."""
    t = t0
    next_map = t0
    S = scan(truth, origin)
    while t < t1 - 1e-9:
        if t >= next_map - 1e-9:
            fa.update_map(slam, FRAME, t, origin)
            next_map += map_every
        fa.update_scan(S, t, origin=origin)
        t += dt
    return t


def door_story(closed_for=5.0):
    """Door seen open for 10 s, then closed (SLAM map follows): one live passage."""
    fa = FailureAware(**FA5)
    t = run(fa, room('open'), room('open'), 0.0, 10.0)
    t = run(fa, room('closed'), room('closed'), t, t + closed_for)
    return fa, t


def test_door_closed_live_is_a_blocked_passage():
    fa, t = door_story()
    ps = [p for p in fa.passages if p.live_blocked]
    assert len(ps) == 1
    cx, cy = ps[0].centroid(FRAME)
    assert abs(cx - 5.0) < 0.2 and abs(cy - 3.0) < 0.3
    a = fa.assess(ROBOT, GOAL)
    assert a['kind'] == 'blocked_passage' and a['passages'] == ps
    kinds = [st for _, st, _ in fa.drain_events()]
    assert 'new' in kinds and 'blocked' in kinds


def test_passage_not_blocked_without_a_hit_in_2_s():
    fa, t = door_story()
    p = [p for p in fa.passages if p.live_blocked][0]
    # door closed and still on the SLAM map, but out of view (no scans cover it) for 3 s
    away = np.array([[1.0, 1.0], [1.0, 1.1], [1.1, 1.0]])
    fa.update_scan(away, t + 1.0)          # no origin: no ray casting, nothing covered
    fa._update_live_blocked(t + 3.0)
    assert not p.live_blocked and p.status == 'open'
    # its cells count as free: judged on the map without it -> open
    assert fa.assess(ROBOT, GOAL)['kind'] == 'open'


def test_door_reopened_and_seen_through_is_open():
    fa, t = door_story()
    t = run(fa, room('closed'), room('open'), t, t + 3.0)    # SLAM still closed, lidar sees open
    p = fa.passages[0]
    assert not p.live_blocked
    assert fa.assess(ROBOT, GOAL)['kind'] == 'open'


def test_slam_mark_never_hit_by_lidar_is_not_a_passage_and_judged_on_map():
    """SLAM says the door is closed, the lidar has always seen it open (stale mark / stripe
    behind a wall): no passage, no waiting; the map alone decides (here: cut off -> geometric,
    v3 would have made it a blocked passage)."""
    fa = FailureAware(**FA5)
    t = run(fa, room('open'), room('open'), 0.0, 5.0, origin=(2.0, 5.5))   # door out of view?
    fa2 = FailureAware(**FA5)
    run(fa2, room('open'), room('none'), 0.0, 5.0)   # lidar: wall, SLAM: open
    # stripe case: SLAM marks the doorway occupied, lidar never hits there (truth open) but
    # also cannot see through (robot far, beams blocked) -> SLAM decides
    fa3 = FailureAware(**FA5)
    tt = run(fa3, room('open'), room('open'), 0.0, 6.0)
    fa3.update_map(room('closed'), FRAME, tt, ROBOT)
    fa3._update_passages_live(tt)
    assert fa3.passages == [] or not any(p.live_blocked for p in fa3.passages)
    v3 = FailureAware()
    t3 = 0.0
    for g in [room('open')] * 6 + [room('closed')]:
        v3.update_map(g, FRAME, t3, ROBOT)
        t3 += 1.0
    assert v3.assess(ROBOT, GOAL)['kind'] == 'blocked_passage'          # v3: waits
    assert fa3.assess(ROBOT, GOAL)['kind'] in ('geometric', 'open')     # v5: never waits


def test_wall_becomes_static_and_kills_passages_next_to_it():
    """A wall hit in every scan that covers it, for >= 30 s, is static; cells within 0.15 m of
    it cannot be changeable even if once seen free (SLAM / ray-casting jitter at wall faces)."""
    fa = FailureAware(**FA5)
    run(fa, room('closed'), room('closed'), 0.0, 32.0, map_every=2.0)
    st = fa._static()
    r, c = FRAME.cell(4.97, 3.0)
    assert st[r, c - 1:c + 2].any()                              # the wall face is static
    r2, c2 = FRAME.cell(4.85, 3.0)                               # 0.1 m in front of it
    fa.seen_t[r2, c2] = fa.hit_t[r2, c2] = 31.0                  # seen free and hit once
    fa._update_passages_live(32.0)
    assert not fa.changeable[r2, c2]


def test_static_needs_30_s_and_80_percent():
    fa = FailureAware(**FA5)
    run(fa, room('closed'), room('closed'), 0.0, 20.0, map_every=2.0)
    r, c = FRAME.cell(4.97, 3.0)
    face = (slice(r - 1, r + 2), slice(c - 1, c + 2))
    assert not fa._static()[face].any()                          # only 20 s
    # a cell hit in 70 % of its covering scans is not static, 80 % is
    fa.n_cover[r, c], fa.t_cov_first[r, c], fa.t_cov_last[r, c] = 10, 0.0, 40.0
    fa.n_hit[r, c] = 7
    assert not fa._static()[r, c]
    fa.n_hit[r, c] = 8
    assert fa._static()[r, c]


def test_baseline_classifier_unchanged_without_live_mode():
    fa = FailureAware()
    assert fa.hit_t is None
    t = 0.0
    for g in [room('open')] * 5 + [room('closed')]:
        fa.update_map(g, FRAME, t, ROBOT)
        t += 1.0
    assert fa.hit_t is None and fa.classify_failure(ROBOT, GOAL) == 'dynamic_passage'


def test_live_arrays_survive_a_map_frame_change():
    from autonomous_exploration.failure_aware import GridFrame
    fa, t = door_story()
    big = GridFrame(-1.0, -1.0, RES, FRAME.w + 20, FRAME.h + 20)
    g = np.full((big.h, big.w), -1, np.int16)
    g[20:, 20:] = room('closed')
    fa.update_map(g, big, t, ROBOT)
    assert fa.hit_t.shape == (big.h, big.w)
    p = [p for p in fa.passages][0]
    cx, cy = p.centroid(big)
    assert abs(cx - 5.0) < 0.2 and abs(cy - 3.0) < 0.3


# ------------------------------------------------------------------ wall-hugging frontiers
def test_wall_hugging_frontier_filter():
    import types
    m = node_methods('wall_hugging')
    n = types.SimpleNamespace(wall_frontier_frac=0.5)
    near_occupied = node_methods('near_occupied')['near_occupied']
    grid = np.zeros((20, 20), np.int16)
    grid[:, 10] = 100                                            # a wall at column 10
    near = near_occupied(grid)
    along = np.array([[r, 9] for r in range(2, 12)])            # cells right next to it
    away = np.array([[r, 4] for r in range(2, 12)])
    half = np.array([[r, 9] for r in range(2, 7)] + [[r, 4] for r in range(2, 7)])
    wh = m['wall_hugging']
    assert wh(n, near, along) is True
    assert wh(n, near, away) is False
    assert wh(n, near, half) is False                            # exactly 50 %: kept
    n.wall_frontier_frac = 2.0
    assert wh(n, near, along) is False                           # off


def test_live_hit_blocks_before_slam_marks_the_door():
    """Door seen open, then closed: the lidar hits it but SLAM still shows it open. The live
    passage makes the target blocked_passage (not just a live obstacle)."""
    fa = FailureAware(**FA5)
    t = run(fa, room('open'), room('open'), 0.0, 10.0)
    t = run(fa, room('open'), room('closed'), t, t + 3.0)
    assert any(p.live_blocked for p in fa.passages)
    assert fa.assess(ROBOT, GOAL)['kind'] == 'blocked_passage'


def test_out_of_view_passage_never_used_as_fallback_blocker():
    """Door at x = 5 out of view (no hit for 3 s); the goal (8, 3) is also cut off by a gap at
    x = 7 that SLAM once showed free but the lidar always hit (no passage: judged on the map).
    v5: geometric. Using the stale door in the 'several passages' fallback would make it
    blocked_passage (or given_up)."""
    def g(door, gap):
        x = room(door)
        _, c7 = FRAME.cell(7.0, 0)
        x[:, c7:c7 + 2] = 100
        r0, _ = FRAME.cell(0, 2.5)
        r1, _ = FRAME.cell(0, 3.5)
        x[r0:r1, c7:c7 + 2] = 0 if gap == 'open' else 100
        return x
    fa = FailureAware(**FA5)
    t = run(fa, g('open', 'open'), g('open', 'closed'), 0.0, 10.0)
    t = run(fa, g('closed', 'closed'), g('closed', 'closed'), t, t + 3.0)
    door = [p for p in fa.passages if abs(p.centroid(FRAME)[0] - 5.0) < 0.3]
    assert door and door[0].live_blocked
    fa.update_scan(np.array([[1.0, 1.0], [1.0, 1.1], [1.1, 1.0]]), t + 1.0)   # look away
    fa._update_live_blocked(t + 3.0)
    fa._cache = {}
    assert not door[0].live_blocked and door[0].blocked       # model state kept, not blocking
    assert fa.reachable('optimistic', ROBOT, (8.0, 3.0))
    assert fa.assess(ROBOT, (8.0, 3.0))['kind'] == 'geometric'
