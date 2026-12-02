"""Ground-truth labelling in tools/analyze_failures.py, on the real doors-world geometry.

Robot in the corridor at (9, 6.5); goal in the room behind door_n1 at (9, 9.5).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import analyze_failures as af  # noqa: E402

R, G = (9.0, 6.5), (9.0, 9.5)
FAR = [(0.0, 16.0, 6.5, 'moving')]          # person well away from the path


@pytest.fixture(scope='module')
def wt():
    return af.WorldTruth('doors')


def poses(wt, n1, person):
    p = {d: [(0.0, 0.0, 0.0, 'open')] for d in wt.doors}
    p['door_n1'] = n1
    p['person_1'] = person
    return p


def test_geometry(wt):
    assert wt.reachable({}, R, G)
    assert not wt.reachable({'door_n1': 'closed'}, R, G)
    assert wt.reachable({k: 'closed' for k in wt.doors if k != 'door_n1'}, R, G)
    assert not wt.reachable({}, R, (9.0, 14.5))                 # outside the building


@pytest.mark.parametrize('name,n1,person,window,expected', [
    ('door closed at t', [(0, 0, 0, 'open'), (95, 0, 0, 'closed')], FAR, 0, 'dynamic_passage'),
    ('door closed until 5 s before', [(0, 0, 0, 'closed'), (95, 0, 0, 'open')], FAR, 10,
     'dynamic_passage'),
    ('same, window 0', [(0, 0, 0, 'closed'), (95, 0, 0, 'open')], FAR, 0, 'controller'),
    ('door opening counts as closed', [(0, 0, 0, 'open'), (99, 0, 0, 'opening')], FAR, 0,
     'dynamic_passage'),
    ('person on path at t', [(0, 0, 0, 'open')], [(99.0, 9.0, 7.2, 'paused')], 0,
     'dynamic_obstacle'),
    ('person on path 8 s before', [(0, 0, 0, 'open')],
     [(92.0, 9.0, 7.2, 'paused'), (93.0, 16.0, 6.5, 'moving')], 10, 'dynamic_obstacle'),
    ('person on path 8 s before, window 0', [(0, 0, 0, 'open')],
     [(92.0, 9.0, 7.2, 'paused'), (93.0, 16.0, 6.5, 'moving')], 0, 'controller'),
    ('person far away', [(0, 0, 0, 'open')], FAR, 10, 'controller'),
])
def test_truth(wt, name, n1, person, window, expected):
    assert af.truth(wt, poses(wt, n1, person), 100.0, R, G, window, 3.0) == expected


def test_goal_outside_is_geometric(wt):
    assert af.truth(wt, poses(wt, [(0, 0, 0, 'open')], FAR), 100.0, R, (9.0, 14.5), 10, 3.0) \
        == 'geometric'
