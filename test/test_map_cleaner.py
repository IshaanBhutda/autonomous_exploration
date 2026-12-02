"""MapCleaner: stale SLAM marks removed from the map Nav2 plans on (all methods)."""
import math

import numpy as np

from autonomous_exploration.map_cleaner import Frame, MapCleaner

RES = 0.05
F = Frame(0.0, 0.0, RES, 200, 120)          # 10 m x 6 m


def cell(x, y):
    return F.cell(x, y)


def walls():
    g = np.zeros((120, 200), np.int16)
    g[:2, :] = g[-2:, :] = 100
    g[:, :2] = g[:, -2:] = 100
    return g


def scan(origin, grid, n=360, rmax=8.0):
    """Ideal lidar on an occupancy grid (cells >= 65 block)."""
    ox, oy = origin
    pts = []
    for a in np.linspace(-math.pi, math.pi, n, endpoint=False):
        for r in np.arange(0.05, rmax, RES / 2):
            x, y = ox + r * math.cos(a), oy + r * math.sin(a)
            rr, cc = F.cell(x, y)
            if not (0 <= rr < 120 and 0 <= cc < 200):
                break
            if grid[rr, cc] >= 65:
                pts.append((x, y))
                break
    return np.array(pts)


def mark_box(g, x0, x1, y0, y1, v=100):
    r0, c0 = cell(x0, y0)
    r1, c1 = cell(x1, y1)
    g[r0:r1 + 1, c0:c1 + 1] = v


def test_stale_person_outline_is_cleared():
    world = walls()
    slam = walls()
    mark_box(slam, 4.0, 4.45, 3.0, 3.05)            # outline of a person who has left
    mark_box(slam, 4.0, 4.05, 3.0, 3.45)
    mc = MapCleaner()
    mc.update_map(slam, F)
    mc.update_scan((2.0, 3.2), scan((2.0, 3.2), world), 1.0)
    out = mc.cleaned()
    r, c = cell(4.2, 3.02)
    assert out[r, c] == 0
    r, c = cell(4.02, 3.3)
    assert out[r, c] == 0


def test_real_walls_and_present_obstacles_stay():
    world = walls()
    mark_box(world, 4.0, 4.45, 2.8, 3.25)           # a person standing there now
    slam = world.copy()
    mc = MapCleaner()
    mc.update_map(slam, F)
    mc.update_scan((2.0, 3.0), scan((2.0, 3.0), world), 1.0)
    out = mc.cleaned()
    r, c = cell(4.02, 3.0)                          # face the robot sees
    assert out[r, c] == 100
    assert (out[:2, :] == 100).all()                # outer walls untouched (seen ones and not)
    assert (out[:, -2:] == 100).all()


def test_mark_under_robot_is_cleared():
    slam = walls()
    mark_box(slam, 3.0, 3.45, 2.95, 3.0)            # 0.1 m from the robot centre
    mc = MapCleaner()
    mc.update_map(slam, F)
    mc.update_scan((3.2, 3.1), np.zeros((0, 2)), 1.0)
    r, c = cell(3.2, 2.97)
    assert mc.cleaned()[r, c] == 0


def test_door_that_closes_again_is_marked_again():
    door = (5.0, 5.05, 2.5, 3.5)
    closed = walls()
    mark_box(closed, *door)
    opened = walls()
    mc = MapCleaner()
    mc.update_map(closed, F)                        # SLAM still has the door closed
    mc.update_scan((3.0, 3.0), scan((3.0, 3.0), opened), 1.0)
    r, c = cell(5.02, 3.0)
    assert mc.cleaned()[r, c] == 0                  # door open: seen through
    mc.update_scan((3.0, 3.0), scan((3.0, 3.0), closed), 2.0)
    assert mc.cleaned()[r, c] == 100                # closed again: beams end on it


def test_nothing_added_and_unknown_kept():
    slam = walls()
    slam[50:60, 100:110] = -1
    mc = MapCleaner()
    mc.update_map(slam, F)
    world = walls()
    mark_box(world, 6.0, 6.5, 1.0, 1.5)             # obstacle SLAM does not know
    mc.update_scan((3.0, 3.0), scan((3.0, 3.0), world), 1.0)
    out = mc.cleaned()
    assert (out[50:60, 100:110] == -1).all()
    r, c = cell(6.02, 1.2)
    assert out[r, c] == 0                           # not added (SLAM's job)
    assert ((out >= 65) <= (slam >= 65)).all()      # only removals


def test_map_growth_keeps_history():
    slam = walls()
    mark_box(slam, 4.0, 4.45, 3.0, 3.05)
    mc = MapCleaner()
    mc.update_map(slam, F)
    mc.update_scan((2.0, 3.2), scan((2.0, 3.2), walls()), 1.0)
    F2 = Frame(-1.0, -1.0, RES, 240, 160)           # map grew by 1 m on two sides
    big = np.zeros((160, 240), np.int16)
    big[20:140, 20:220] = slam
    mc.update_map(big, F2)
    r, c = F2.cell(4.2, 3.02)
    assert mc.cleaned()[r, c] == 0
