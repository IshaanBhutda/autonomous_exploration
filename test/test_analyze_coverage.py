"""Per-room coverage in tools/analyze_coverage.py, on the real doors-world geometry."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import analyze_coverage as ac  # noqa: E402
import check_worlds as cw      # noqa: E402


@pytest.fixture(scope='module')
def rooms():
    return ac.Rooms(ac.world_by_name('doors'))


def full_map(rooms):
    g = rooms.grid
    return (np.where(rooms.ref, 0, -1).astype(np.int8),
            [g.x0, g.y0, cw.RES, g.w, g.h])


def test_rooms_cover_reference(rooms):
    assert set(rooms.names.values()) == {'main', 'door_s2', 'door_n0', 'door_n1'}
    assert sum(rooms.cells.values()) == int(rooms.ref.sum())


def test_missing_room_shows_up(rooms):
    grid, info = full_map(rooms)
    k = next(k for k, n in rooms.names.items() if n == 'door_n0')
    grid[rooms.lab == k] = -1                        # never seen
    s0 = rooms.world['starts'][0]
    cov = rooms.coverage(grid, info, np.array([[s0[0], s0[1]]]))
    assert cov['door_n0']['mapped'] == 0.0 and not cov['door_n0']['entered']
    assert cov['main']['mapped'] == 1.0 and cov['main']['entered']
    share = rooms.cells[k] / rooms.ref.sum()
    assert cov['TOTAL']['mapped'] == pytest.approx(1 - share)


def test_entered_from_trajectory(rooms):
    grid, info = full_map(rooms)
    k = next(k for k, n in rooms.names.items() if n == 'door_n1')
    r, c = np.argwhere(rooms.lab == k)[len(np.argwhere(rooms.lab == k)) // 2]
    x, y = rooms.grid.X[r, c], rooms.grid.Y[r, c]
    cov = rooms.coverage(grid, info, np.array([[x, y]]))
    assert cov['door_n1']['entered'] and not cov['door_s2']['entered']


def test_map_with_other_origin(rooms):
    """The SLAM map's origin and size differ from the truth grid: lookup by world position."""
    grid, info = full_map(rooms)
    big = np.full((grid.shape[0] + 40, grid.shape[1] + 20), -1, np.int8)
    big[40:, 20:] = grid
    info2 = [info[0] - 20 * cw.RES, info[1] - 40 * cw.RES, cw.RES, big.shape[1], big.shape[0]]
    cov = rooms.coverage(big, info2, np.zeros((0, 2)))
    assert cov['TOTAL']['mapped'] == pytest.approx(1.0)


# ------------------------------------------------------------------ availability / loops
def ev(t, name, e):
    return {'t': str(t), 'entity': name, 'event': e}


def test_door_open_intervals():
    evs = [ev(4, 'd', 'start opening'), ev(5, 'd', 'open'), ev(50, 'd', 'start closing'),
           ev(51, 'd', 'closed'), ev(90, 'd', 'start opening'), ev(91, 'd', 'open'),
           ev(10, 'other', 'open')]
    assert ac.door_open_intervals(evs, 'd', 200) == [(5, 50), (91, 200)]
    # first event a closing: open from the start
    assert ac.door_open_intervals([ev(30, 'd', 'start closing')], 'd', 99) == [(0.0, 30)]
    assert ac.door_open_intervals([], 'd', 99) == [(0.0, 99)]          # never moves


def test_available_needs_open_door_and_robot_near(rooms):
    n0 = next(d for d in rooms.world['doors'] if d['name'] == 'door_n0')
    cx, cy = n0['closed'][0], n0['closed'][1]
    closed_all = [ev(1, d['name'], 'start closing') for d in rooms.world['doors']]
    evs = closed_all + [ev(100, 'door_n0', 'open'), ev(200, 'door_n0', 'start closing')]
    near_late = np.array([[50, cx, cy - 1], [300, cx, cy - 1]])        # near, but door shut
    assert ac.available_rooms(rooms, evs, near_late) == {'main'}
    near_open = np.array([[150, cx + 7.0, cy - 1]])                     # 7.07 m, door open
    assert ac.available_rooms(rooms, evs, near_open) == {'main', 'door_n0'}
    far_open = np.array([[150, cx + 9.0, cy - 1]])
    assert ac.available_rooms(rooms, evs, far_open) == {'main'}


def test_loop_length():
    rows = [{'event': 'dispatch', 'x': '6.17', 'y': '9.62'}] * 12 + \
        [{'event': 'reached', 'x': '6.17', 'y': '9.62'},
         {'event': 'dispatch', 'x': '1.0', 'y': '1.0'},
         {'event': 'dispatch', 'x': 'nan', 'y': 'nan'}]
    assert ac.loop_length(rows) == 12
    assert ac.loop_length([]) == 0


def test_coverage_at():
    series = [{'t': str(t), 'free': str(t * 10)} for t in range(0, 500, 10)]
    out = ac.coverage_at(series, 20.0, (100, 300, 900), 1000)
    assert out == [1.2, 3.2, 4.9]                                       # last carried forward


# --- rigid alignment (1 Dec) -------------------------------------------------------------------

def moved_map(rooms, th_deg, tx, ty):
    """The ground truth as a SLAM map would hold it if SLAM had rotated it by th about (5, 5) and
    shifted it by (tx, ty): free cells only, unknown elsewhere."""
    g = rooms.grid
    pts = np.stack([g.X[rooms.ref], g.Y[rooms.ref]], 1)
    q = ac._rot(pts, np.radians(th_deg), np.array([5.0, 5.0])) + [tx, ty]
    ox, oy = q.min(0) - 1.0
    w, h = (np.ceil((q.max(0) - [ox, oy] + 1.0) / cw.RES)).astype(int)
    grid = np.full((h, w), -1, np.int8)
    grid[((q[:, 1] - oy) / cw.RES).astype(int), ((q[:, 0] - ox) / cw.RES).astype(int)] = 0
    grid = np.where(ac.ndi.binary_closing(grid == 0), 0, grid).astype(np.int8)  # raster holes
    return grid, [ox, oy, cw.RES, w, h]


def test_alignment_undoes_a_rigid_slam_error(rooms):
    grid, info = moved_map(rooms, 10.0, 3.0, -1.5)
    al = ac.Aligner(rooms)
    T = al.align(grid, info)
    assert T['accuracy_raw'] < 0.85                        # misplaced map scores badly raw
    assert T['accuracy'] > 0.97                            # and well once aligned
    # a world point -> where the moved map holds it -> back: must land where it started
    p = np.array([[3.0, 6.5], [14.0, 2.0]])
    held = ac._rot(p, np.radians(10.0), np.array([5.0, 5.0])) + [3.0, -1.5]
    assert np.abs(al.to_world(held, T) - p).max() < 0.15
    cov = rooms.coverage(grid, info, np.zeros((0, 2)), T, al)
    raw = rooms.coverage(grid, info, np.zeros((0, 2)))
    assert cov['TOTAL']['mapped'] > 0.95 and raw['TOTAL']['mapped'] < 0.8


def test_alignment_keeps_a_correct_map_in_place(rooms):
    grid, info = full_map(rooms)
    T = ac.Aligner(rooms).align(grid, info)
    assert abs(T['th']) < 1e-9 and T['tx'] == 0 and T['ty'] == 0
    assert T['accuracy'] == T['accuracy_raw'] > 0.99
