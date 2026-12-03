#!/usr/bin/env python3
"""
Records one exploration trial in simulation time.

Started by run_trials.py alongside each launch. It listens to:
  /map     -> number of free and occupied cells (for coverage)
  /odom    -> distance travelled
  /rosout  -> the explorer's own log lines (goals sent, failures, completion)
  navigate_to_pose/_action/status -> every goal Nav2 receives and how it ended.
             This works for any explorer (ours or explore_lite), so goal counts are
             comparable between methods.

Writes into the run folder:
  series.csv   one row per simulated second: t, free, occupied, distance, goals, failures
  started      empty marker file, created when the explorer sends its first goal
  status.json  final summary, written when the run completes or times out
  trajectory.csv  t, x, y of the robot in the map frame (TF map -> base_footprint), 1 Hz
  final_map.npz   the last /map (grid int8, info = [origin x, origin y, res, w, h], t),
                  written with status.json (tools/analyze_coverage.py: per-room coverage)

The logger exits by itself when the explorer reports completion, or when the
time limit (simulated seconds after the first goal) is reached. With --idle-complete N
it also treats N simulated seconds without any active Nav2 goal as completion (used for
explore_lite, which may stop without a log line we recognise).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import rclpy
import tf2_ros
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy
from nav_msgs.msg import OccupancyGrid, Odometry
from rcl_interfaces.msg import Log
from action_msgs.msg import GoalStatus, GoalStatusArray

# Node names given to the explorers in explore.launch.py.
EXPLORER_NODES = ('explorer', 'explore_node')

# Substrings of the explorers' log messages (explore_node.py; explore_lite's explore.cpp).
MSG_UP = 'Rover explorer up'
MSG_GOAL = 'Exploring frontier'
MSG_REACHED = 'Reached frontier'
MSG_FAILED = ('Goal status', 'Goal rejected')
MSG_DONE = ('No frontiers left', 'stopping', 'Exploration stopped')
MSG_CAUSE = 'failure classified as '
CAUSES = ('geometric', 'dynamic_passage', 'dynamic_obstacle', 'controller', 'unobservable',
          'unknown')

ACTIVE = (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING)


class TrialLogger(Node):
    def __init__(self, out_dir: Path, timeout_s: float, idle_complete: float = 0.0):
        super().__init__('trial_logger', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.out = out_dir
        self.timeout_s = timeout_s
        self.idle_complete = idle_complete
        self.done = False
        # Nav2 action status: goal id -> last status, plus counters
        self.nav_status = {}
        self.nav = {'goals': 0, 'succeeded': 0, 'aborted': 0, 'canceled': 0}
        self.t_last_active = None
        self.causes = {c: 0 for c in CAUSES}
        self.waits = 0

        self.t_up = None
        self.t_first_goal = None
        self.t_done = None
        self.goals_sent = 0
        self.goals_reached = 0
        self.goals_failed = 0
        self.free = 0
        self.occupied = 0
        self.distance = 0.0
        self.last_xy = None

        self.map_msg = None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.traj = open(self.out / 'trajectory.csv', 'w')
        self.traj.write('t,x,y\n')

        self.csv = open(self.out / 'series.csv', 'w')
        self.csv.write('t,free,occupied,distance,goals_sent,goals_failed,'
                       'nav_goals,nav_failed\n')

        map_qos = QoSProfile(depth=1)
        map_qos.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
        map_qos.reliability = QoSReliabilityPolicy.RELIABLE
        self.create_subscription(OccupancyGrid, '/map', self.on_map, map_qos)
        self.create_subscription(Odometry, '/odom', self.on_odom, 50)
        self.create_subscription(Log, '/rosout', self.on_log, 500)
        status_qos = QoSProfile(depth=10)
        status_qos.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
        status_qos.reliability = QoSReliabilityPolicy.RELIABLE
        self.create_subscription(GoalStatusArray, '/navigate_to_pose/_action/status',
                                 self.on_nav_status, status_qos)
        self.create_timer(1.0, self.on_tick)   # 1 Hz in simulated time

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ---------------------------------------------------------------- inputs
    def on_map(self, msg: OccupancyGrid):
        self.map_msg = msg
        data = np.asarray(msg.data, dtype=np.int16)
        self.free = int(np.count_nonzero(data == 0))
        self.occupied = int(np.count_nonzero(data >= 50))

    def on_odom(self, msg: Odometry):
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        if self.last_xy is not None:
            step = math.hypot(x - self.last_xy[0], y - self.last_xy[1])
            if step < 0.5:          # ignore resets/teleports
                self.distance += step
        self.last_xy = (x, y)

    def on_nav_status(self, msg: GoalStatusArray):
        if self.done:
            return
        t = self.now()
        any_active = False
        for st in msg.status_list:
            gid = bytes(st.goal_info.goal_id.uuid)
            prev = self.nav_status.get(gid)
            if prev is None:
                self.nav['goals'] += 1
                self.mark_started(t)
            if prev != st.status:
                if st.status == GoalStatus.STATUS_SUCCEEDED:
                    self.nav['succeeded'] += 1
                elif st.status == GoalStatus.STATUS_ABORTED:
                    self.nav['aborted'] += 1
                elif st.status == GoalStatus.STATUS_CANCELED:
                    self.nav['canceled'] += 1
            self.nav_status[gid] = st.status
            any_active |= st.status in ACTIVE
        if any_active:
            self.t_last_active = t

    def mark_started(self, t):
        if self.t_first_goal is None:
            self.t_first_goal = t
            self.t_last_active = t
            (self.out / 'started').touch()

    def on_log(self, msg: Log):
        if msg.name not in EXPLORER_NODES or self.done:
            return
        text = msg.msg
        t = self.now()
        if MSG_UP in text and self.t_up is None:
            self.t_up = t
        elif MSG_GOAL in text:
            self.goals_sent += 1
            self.mark_started(t)
        elif MSG_REACHED in text:
            self.goals_reached += 1
        elif any(m in text for m in MSG_FAILED):
            self.goals_failed += 1
            if MSG_CAUSE in text:
                cause = text.split(MSG_CAUSE, 1)[1].split(';')[0].strip()
                self.causes[cause if cause in self.causes else 'unknown'] += 1
        elif text.startswith('Waiting for the way'):
            self.waits += 1
        elif any(m in text for m in MSG_DONE) and self.t_first_goal is not None:
            self.t_done = t
            self.write_row(t)
            self.finish('complete')

    # ---------------------------------------------------------------- output
    def write_row(self, t):
        self.csv.write(f'{t:.2f},{self.free},{self.occupied},{self.distance:.3f},'
                       f'{self.goals_sent},{self.goals_failed},{self.nav["goals"]},'
                       f'{self.nav["aborted"] + self.nav["canceled"]}\n')
        self.csv.flush()

    def write_pose(self, t):
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
        except Exception:
            return                           # no SLAM yet
        p = tf.transform.translation
        self.traj.write(f'{t:.2f},{p.x:.3f},{p.y:.3f}\n')
        self.traj.flush()

    def save_map(self):
        m = self.map_msg
        if m is None:
            return
        i = m.info
        try:
            np.savez_compressed(
                self.out / 'final_map.npz',
                grid=np.asarray(m.data, np.int8).reshape(i.height, i.width),
                info=np.array([i.origin.position.x, i.origin.position.y, i.resolution,
                               i.width, i.height]),
                t=self.now())
        except Exception as e:               # diagnostics must never break a run
            self.get_logger().warn(f'final map not saved: {e}')

    def on_tick(self):
        if self.done:
            return
        t = self.now()
        if t <= 0.0:
            return
        self.write_row(t)
        self.write_pose(t)
        if int(t) % 60 == 0:
            self.save_map()                  # a run cut off later still leaves a map
        if self.t_first_goal is not None and t - self.t_first_goal > self.timeout_s:
            self.finish('timeout')
        elif (self.idle_complete > 0 and self.t_last_active is not None
              and t - self.t_last_active > self.idle_complete):
            # no Nav2 goal active for a while: the explorer has stopped
            self.t_done = self.t_last_active
            self.finish('complete')

    def finish(self, result: str):
        if self.done:
            return
        self.done = True
        completion = None
        if result == 'complete' and self.t_first_goal is not None:
            completion = round(self.t_done - self.t_first_goal, 2)
        status = {
            'result': result,
            'completion_s': completion,
            't_explorer_up': self.t_up,
            't_first_goal': self.t_first_goal,
            't_done': self.t_done,
            'goals_sent': self.goals_sent,
            'goals_reached': self.goals_reached,
            'goals_failed': self.goals_failed,
            # 'unobservable' (FA: region reached twice, frontier persists) is not a navigation
            # failure: report it separately (v4, 2 Dec)
            'goals_failed_nav': self.goals_failed - self.causes.get('unobservable', 0),
            'unobservable': self.causes.get('unobservable', 0),
            'nav_goals': self.nav['goals'],
            'nav_succeeded': self.nav['succeeded'],
            'nav_aborted': self.nav['aborted'],
            'nav_canceled': self.nav['canceled'],
            'failure_causes': self.causes,
            'distance_m': round(self.distance, 2),
            'final_free_cells': self.free,
            'final_occupied_cells': self.occupied,
            'timeout_s': self.timeout_s,
        }
        df_state = self.out / 'df_state.json'
        if df_state.exists():
            # deferred explorer: event counts and final region states (DEFERRED_EXPLORER_SPEC 8)
            try:
                st = json.loads(df_state.read_text())
                status['df_events'] = st.get('events', {})
                status['df_region_states'] = st.get('region_states', {})
                status['df_planning_map_fallback'] = st.get('fallback', False)
            except (OSError, ValueError) as e:
                self.get_logger().warn(f'df_state.json not read: {e}')
        self.csv.close()
        self.traj.close()
        self.save_map()
        with open(self.out / 'status.json', 'w') as f:
            json.dump(status, f, indent=2)
        self.get_logger().info(f'Trial finished: {result}, completion={completion}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, help='run folder')
    ap.add_argument('--timeout', type=float, default=900.0,
                    help='simulated seconds allowed after the first goal')
    ap.add_argument('--idle-complete', type=float, default=0.0,
                    help='treat this many simulated seconds with no active Nav2 goal as '
                         'completion (0 = off)')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = TrialLogger(out, args.timeout, args.idle_complete)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        node.finish('interrupted')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
