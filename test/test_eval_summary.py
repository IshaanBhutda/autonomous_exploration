"""eval_summary() in explore_node.py: DWB /evaluation messages -> dump arrays.
Needs ROS (dwb_msgs, rclpy serialization); skipped without them."""
import types
from collections import deque

import numpy as np
import pytest

dwb = pytest.importorskip('dwb_msgs.msg')
ser = pytest.importorskip('rclpy.serialization')

from test_failure_aware import node_methods  # noqa: E402


def traj(vx, wz, total, scores):
    ts = dwb.TrajectoryScore()
    ts.traj.velocity.x, ts.traj.velocity.theta = vx, wz
    ts.total = total
    ts.scores = [dwb.CriticScore(name=n, raw_score=r, scale=s) for n, r, s in scores]
    return ts


def evaluation():
    ev = dwb.LocalPlanEvaluation()
    ev.twists = [
        traj(0.0, 0.5, 10.0, [('RotateToGoal', 0.0, 16.0), ('PathAlign', 0.5, 16.0)]),
        traj(0.3, 0.0, 40.0, [('RotateToGoal', 0.0, 16.0), ('PathAlign', 2.5, 16.0)]),
        traj(0.4, 0.0, -1.0, [('BaseObstacle', -1.0, 0.5)]),
        traj(0.2, 0.1, -1.0, [('BaseObstacle', -1.0, 0.5)]),
        traj(0.0, -0.5, -1.0, [('Oscillation', -1.0, 5.0)]),
    ]
    ev.best_index = 0
    return ser.serialize_message(ev)


class Node:
    def __init__(self):
        self.dump_eval = deque([(5.0, evaluation(), None), (5.5, evaluation(), None)])
        self.dump_eval_last = 5.7
        for name, fn in node_methods('eval_summary').items():
            setattr(self, name, types.MethodType(fn, self))


def test_eval_summary():
    out = Node()
    # node_methods' namespace lacks numpy: give it
    out.eval_summary.__func__.__globals__['np'] = np
    s = out.eval_summary()
    names = list(s['eval_names'])
    assert set(names) == {'RotateToGoal', 'PathAlign', 'BaseObstacle', 'Oscillation'}
    assert s['eval_best'].shape == (2, 3)
    assert tuple(s['eval_best'][0]) == (0.0, 0.5, 10.0)           # chose to spin
    assert tuple(s['eval_fwd'][0]) == pytest.approx((0.3, 0.0, 40.0))
    assert s['eval_fwd_c'][0, names.index('PathAlign')] == pytest.approx(40.0)
    assert s['eval_legal'][0] == 2 and s['eval_fwd_legal'][0] == 1
    assert s['eval_illegal'][0, names.index('BaseObstacle')] == 2
    assert s['eval_illegal'][0, names.index('Oscillation')] == 1
    assert s['eval_fwd_illegal'][0, names.index('BaseObstacle')] == 2
    assert s['eval_fwd_illegal'][0, names.index('Oscillation')] == 0
    assert s['eval_last'] == 5.7


def test_eval_view_reads_summary(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
    import analyze_refusals as ar
    n = Node()
    n.eval_summary.__func__.__globals__['np'] = np
    f = tmp_path / 'f000.npz'
    np.savez(f, t=10.0, **n.eval_summary())
    v = ar.eval_view(np.load(f))
    assert v['n'] == 2 and v['spin'] == 1.0 and v['fwd_ok'] == 1.0
    assert v['why'][0] == 'PathAlign' and v['why'][1] == pytest.approx(32.0)
    assert v['gap'] == pytest.approx(30.0)
    assert v['fwd_illegal'] == {'BaseObstacle': 4}
    assert abs(v['last_age'] - 4.3) < 1e-9
    np.savez(f, t=30.0, **n.eval_summary())                    # evaluations too old
    assert ar.eval_view(np.load(f))['n'] == 0
