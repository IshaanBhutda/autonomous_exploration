"""local_view() in tools/analyze_refusals.py: phantom vs real obstacles in the local costmap."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import analyze_refusals as ar  # noqa: E402

RES = 0.05


def dump(tmp_path, wall_x, scan_hits_wall, robot=(1.5, 1.5)):
    loc = np.zeros((60, 60), np.int8)                # 3 m x 3 m, origin (0, 0)
    loc[:, int(wall_x / RES)] = 100                  # a lethal line at x = wall_x
    n = 360
    rg = np.full(n, np.inf, np.float32)
    if scan_hits_wall:
        for i in range(n):
            a = -math.pi + i * 2 * math.pi / n
            if math.cos(a) > 0.05:
                rg[i] = (wall_x + RES / 2 - robot[0]) / math.cos(a)
    f = tmp_path / 'f000.npz'
    np.savez(f, local=loc, local_info=np.array([0, 0, RES, 60, 60]),
             local_robot=np.array([robot[0], robot[1], 0.0]),
             scan_ranges=rg, scan_angles=np.array([-math.pi, 2 * math.pi / n, 0.1, 12.0]),
             scan_pose=np.array([robot[0], robot[1], 0.0]))
    return np.load(f)


def test_phantom_mark(tmp_path):
    v = ar.local_view(dump(tmp_path, 1.9, scan_hits_wall=False))
    assert v['robot_cost'] == 0
    assert abs(v['near'] - 0.425) < 0.06
    assert v['phantom'] == 1.0


def test_real_obstacle(tmp_path):
    v = ar.local_view(dump(tmp_path, 1.9, scan_hits_wall=True))
    assert v['phantom'] < 0.1


def test_robot_inside_lethal(tmp_path):
    v = ar.local_view(dump(tmp_path, 1.52, scan_hits_wall=False, robot=(1.52, 1.5)))
    assert v['robot_cost'] >= 99 and v['near'] < RES


def test_old_dump_without_local(tmp_path):
    f = tmp_path / 'r000.npz'
    np.savez(f, cost=np.zeros((2, 2)))
    assert ar.local_view(np.load(f)) is None


# ------------------------------------------------------------------ plan / motion (1 Dec)
import analyze_failures as af  # noqa: E402

WT = af.WorldTruth('doors')


def plan_dump(tmp_path, xy, slam_unknown=False):
    f = tmp_path / 'f001.npz'
    slam = np.full((10, 10), -1 if slam_unknown else 0, np.int8)
    np.savez(f, t=100.0, slam=slam, slam_info=np.array([-100, -100, 50.0, 10, 10]),
             received_global_plan_xy=np.array(xy, np.float32),
             received_global_plan_t=99.0, received_global_plan_frame='map')
    return np.load(f)


def test_plan_through_wall_is_flagged(tmp_path):
    # corridor (13, 6.5) straight north through the corridor wall (y ~7.5) into the N rooms
    xy = [(13.0, 6.5 + 0.05 * i) for i in range(60)]
    v = ar.plan_view(plan_dump(tmp_path, xy, slam_unknown=True), WT, {})
    assert v['wall'] > 0 and 7.3 < v['first_wall'][1] < 7.7
    assert v['unknown'] == 1.0 and abs(v['age'] - 1.0) < 1e-6


def test_plan_along_corridor_is_clean(tmp_path):
    xy = [(10.0 + 0.05 * i, 6.5) for i in range(80)]
    v = ar.plan_view(plan_dump(tmp_path, xy), WT, {})
    assert v['wall'] == 0 and v['first_wall'] is None and v['unknown'] == 0.0
    assert abs(v['length'] - 3.95) < 0.01


def test_plan_through_closed_door(tmp_path):
    xy = [(9.0, 6.5 + 0.05 * i) for i in range(60)]          # through door_n1
    assert ar.plan_view(plan_dump(tmp_path, xy), WT, {})['wall'] == 0
    assert ar.plan_view(plan_dump(tmp_path, xy), WT, {'door_n1': 'closed'})['wall'] > 0


def test_motion_spinning_in_place(tmp_path):
    f = tmp_path / 'f002.npz'
    ts = np.arange(80.0, 100.0, 0.2)
    odom = np.c_[ts, 13 + 0.01 * np.sin(ts), np.full_like(ts, 6.5), 0.5 * (ts - 80),
                 np.zeros_like(ts), np.full_like(ts, 0.5)]
    cmd = np.c_[ts, np.full_like(ts, 0.1), np.full_like(ts, 0.5)]
    np.savez(f, t=100.0, odom_hist=odom, cmd_hist=cmd)
    v = ar.motion_view(np.load(f))
    assert v['net'] < 0.05 and v['path'] < 0.3 and abs(v['cmd_v'] - 0.1) < 1e-9
    assert abs(math.degrees(v['turn']) - math.degrees(0.5 * 19.8)) < 5
