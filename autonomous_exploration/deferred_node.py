"""
ROS glue for the deferred explorer (explorer_mode: deferred; DEFERRED_EXPLORER_SPEC.md).

DeferredExplorer reuses RoverExplorer's start-up (Nav2 ACTIVE check, start-up spins), bounded
recovery motion, frontier extraction / clustering, failure classifier (log only) and failure
dumps; every decision is made by deferred.Deferred, which this node feeds at 1 Hz with:
  * the planning map: Nav2's /global_costmap/costmap (fallback after 5 s without it: the cleaned
    SLAM map /map_clean inflated by the inscribed radius 0.175 m, 'planning_map_fallback' row);
  * the SLAM map's frontier clusters, the robot pose (TF map -> base_footprint);
  * lethal cells of Nav2's local costmap (odom frame, transformed to map) and the last /plan.
decisions.csv columns: t, event, region, state, x, y, L, score, detail.
<run>/df_state.json: event counts and region states (trial_logger copies them into status.json).
"""
import json
import math
import os

import numpy as np
import rclpy
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Point
from nav_msgs.msg import OccupancyGrid, Path
from nav2_msgs.action import NavigateToPose
from visualization_msgs.msg import Marker, MarkerArray

from autonomous_exploration.deferred import (
    ACTIVE, BACKOFF, DEFERRED, STATES, UNOBSERVABLE, WALL, DFParams, Deferred, Grid)
from autonomous_exploration.explore_node import RoverExplorer

COLOURS = {ACTIVE: (1.0, 0.6, 0.0), DEFERRED: (0.9, 0.1, 0.1), BACKOFF: (0.9, 0.1, 0.9),
           UNOBSERVABLE: (0.6, 0.6, 0.6), WALL: (0.25, 0.25, 0.25)}
CHOSEN = (0.0, 1.0, 0.0)
INSCRIBED = 0.175                     # m, inscribed radius of the 0.35 m square footprint


def grid_of(msg):
    i = msg.info
    data = np.array(msg.data, dtype=np.int16).reshape(i.height, i.width)
    return Grid(data, i.origin.position.x, i.origin.position.y, i.resolution)


def inflate_inscribed(g, radius=INSCRIBED):
    """Fallback planning map from an occupancy grid: occupied -> 100, within radius -> 99,
    unknown -> -1, free -> 0."""
    occ = g.data >= 50
    k = int(math.ceil(radius / g.res))
    near = occ.copy()
    h, w = occ.shape
    p = np.pad(occ, k)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            if (dy * dy + dx * dx) * g.res * g.res <= radius * radius + 1e-9:
                near |= p[k + dy:k + dy + h, k + dx:k + dx + w]
    out = np.where(g.data < 0, -1, 0).astype(np.int16)
    out[near] = 99
    out[occ] = 100
    return Grid(out, g.ox, g.oy, g.res)


class DeferredExplorer(RoverExplorer):
    def __init__(self):
        super().__init__()
        d = self.declare_parameter
        d('df_size_weight', 1.0)
        d('df_distance_weight', 2.0)
        d('df_region_radius', 1.5)
        d('df_goal_search', 0.6)
        d('df_goal_max_cost', 50)
        d('df_wall_fraction', 0.5)
        d('df_backoff_base', 20.0)
        d('df_backoff_cap', 160.0)
        d('df_unobservable_reaches', 2)
        d('df_defer_confirm', 3.0)
        d('df_stall_window', 20.0)
        d('df_stall_move', 0.3)
        d('df_sweep', True)
        d('df_sweep_checks', 2)
        d('df_sweep_dwell', 5.0)
        d('df_sweep_gap', 60.0)
        d('df_gate', True)
        d('df_obstacle_wall_clearance', 0.3)  # df-v2 (<= 0: df-v1)
        d('df_obstacle_repeat_window', 120.0)  # df-v2 (<= 0: df-v1)
        d('df_costmap_timeout', 5.0)          # s without the global costmap -> fallback
        gp = lambda n: self.get_parameter(n).value
        params = DFParams(
            size_weight=float(gp('df_size_weight')),
            distance_weight=float(gp('df_distance_weight')),
            region_radius=float(gp('df_region_radius')), goal_search=float(gp('df_goal_search')),
            goal_max_cost=int(gp('df_goal_max_cost')), wall_fraction=float(gp('df_wall_fraction')),
            backoff_base=float(gp('df_backoff_base')), backoff_cap=float(gp('df_backoff_cap')),
            unobservable_reaches=int(gp('df_unobservable_reaches')),
            defer_confirm=float(gp('df_defer_confirm')),
            stall_window=float(gp('df_stall_window')), stall_move=float(gp('df_stall_move')),
            sweep=bool(gp('df_sweep')), sweep_checks=int(gp('df_sweep_checks')),
            sweep_dwell=float(gp('df_sweep_dwell')), sweep_gap=float(gp('df_sweep_gap')),
            gate=bool(gp('df_gate')),
            obstacle_wall_clearance=float(gp('df_obstacle_wall_clearance')),
            obstacle_repeat_window=float(gp('df_obstacle_repeat_window')),
            goal_timeout_base=float(self.goal_timeout_base),
            goal_timeout_per_m=float(self.goal_timeout_per_m))
        self.costmap_timeout = float(gp('df_costmap_timeout'))
        self.core = Deferred(params, log=self.df_log, classify=self.df_classify)
        self.state_path = None
        if self.dlog is not None:
            self.dlog.seek(0)
            self.dlog.truncate()
            self.dlog.write('t,event,region,state,x,y,L,score,detail\n')
            self.dlog.flush()
            self.state_path = os.path.join(os.path.dirname(gp('decision_log')),
                                           'df_state.json')
        self.t_costmap = None
        self.t_wait0 = None            # first cycle with Nav2 active (costmap timeout clock)
        self.fallback = False
        self.clean_msg = None
        self.plan_path = None          # (t, (N, 2)) last /plan in the map frame
        self.seq = 0                   # goal sequence number; results of older goals ignored
        self.goal_kind_df = None       # 'explore' / 'sweep' of the active goal
        self.last_state_dump = None
        map_qos = QoSProfile(depth=1)
        map_qos.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
        map_qos.reliability = QoSReliabilityPolicy.RELIABLE
        if self.dump_dir is None:      # RoverExplorer subscribes to these only for dumps
            self.create_subscription(OccupancyGrid, 'global_costmap/costmap', self.costmap_cb,
                                     map_qos)
            self.create_subscription(OccupancyGrid, 'local_costmap/costmap', self.local_cb,
                                     map_qos)
        self.create_subscription(OccupancyGrid, '/map_clean', self.clean_cb, map_qos)
        self.create_subscription(Path, 'plan', self.df_plan_cb, 2)
        self.get_logger().info(
            f"Deferred explorer: gate={params.gate} sweep={params.sweep} "
            f"(condition {'DFNG' if not params.gate else 'DF' if params.sweep else 'DFNS'})")

    # ------------------------------------------------------------ inputs
    def costmap_cb(self, msg):
        self.costmap_msg = msg
        self.t_costmap = self.now_sec()

    def clean_cb(self, msg):
        self.clean_msg = msg

    def df_plan_cb(self, msg):
        xy = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses],
                      float).reshape(-1, 2)
        if msg.header.frame_id in ('', self.map_frame):
            self.plan_path = (self.now_sec(), xy)

    def planning_map(self, now):
        fresh = self.t_costmap is not None and now - self.t_costmap <= self.costmap_timeout
        if fresh:
            if self.fallback:
                self.fallback = False
                self.df_log('planning_map_restored', '', '', math.nan, math.nan, math.nan,
                            math.nan, '')
            return grid_of(self.costmap_msg)
        if self.t_wait0 is None or now - self.t_wait0 <= self.costmap_timeout:
            return None                # give the costmap its 5 s
        src = self.clean_msg or self.map_msg
        if src is None:
            return None
        if not self.fallback:
            self.fallback = True
            age = 'never' if self.t_costmap is None else f'{now - self.t_costmap:.1f}s'
            self.df_log('planning_map_fallback', '', '', math.nan, math.nan, math.nan, math.nan,
                        f"source={'map_clean' if self.clean_msg else 'map'};costmap_age={age}")
            self.get_logger().warn('Global costmap unavailable: planning on the inflated '
                                   'SLAM map.')
        return inflate_inscribed(grid_of(src))

    def local_obstacles(self, robot):
        """Lethal local-costmap cells within 1.5 m of the robot, in the map frame."""
        m = self.local_msg
        if m is None:
            return None
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, m.header.frame_id,
                                                 rclpy.time.Time())
        except Exception:
            return None
        g = grid_of(m)
        rr, cc = np.nonzero(g.data >= 100)
        if not len(rr):
            return np.zeros((0, 2))
        x = g.ox + (cc + 0.5) * g.res
        y = g.oy + (rr + 0.5) * g.res
        q = tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        tx, ty = tf.transform.translation.x, tf.transform.translation.y
        mx = tx + x * math.cos(yaw) - y * math.sin(yaw)
        my = ty + x * math.sin(yaw) + y * math.cos(yaw)
        keep = np.hypot(mx - robot[0], my - robot[1]) <= 1.5
        return np.stack([mx[keep], my[keep]], axis=1)

    # ------------------------------------------------------------ logging
    def df_log(self, event, region, state, x, y, L, score, detail):
        if self.dlog is not None:
            f = lambda v, n: '' if v is None or (isinstance(v, float) and math.isnan(v)) \
                else (f'{v:.{n}f}' if math.isfinite(v) else 'inf')
            self.dlog.write(f'{self.now_sec():.2f},{event},{region},{state},{f(x, 3)},'
                            f'{f(y, 3)},{f(L, 3)},{f(score, 3)},{detail}\n')
            self.dlog.flush()
        if event == 'failure':
            cause = detail.split('cause=', 1)[1].split(';')[0] if 'cause=' in detail else 'unknown'
            # trial_logger counts failed goals and their causes from this line
            self.get_logger().warn(f'Goal status failed ({detail}); failure classified as '
                                   f'{cause}; deferred handling.')
            self.dump_failure(cause, detail)
        elif event == 'reached':
            self.get_logger().info(f'Reached frontier ({detail or "explore"}). Re-evaluating.')
        elif event in ('defer', 'readmit', 'backoff', 'unobservable', 'deferred_en_route',
                       'blocked_obstacle', 'target_explored', 'sweep_start', 'sweep_check'):
            self.get_logger().info(f'DF {event} region {region} {state} {detail}')

    def df_classify(self, target):
        robot = self.get_robot_xy(quiet=True)
        if self.fa is None or robot is None or self.fa.frame is None:
            return 'unknown'
        try:
            return self.fa.classify_failure(robot, target)
        except Exception as e:          # never let the logging path stop exploration
            self.get_logger().warn(f'Failure classification error: {e}')
            return 'unknown'

    def dump_failure(self, cause, detail):
        if not (self.dump_failures and self.dump_dir and self.current_goal is not None):
            return
        robot = self.get_robot_xy(quiet=True)
        start = self.goal_start or robot or (math.nan, math.nan)
        g = self.current_goal
        self.dump_refusal(dict(rx=start[0], ry=start[1], gx=g[0], gy=g[1], fx=g[0], fy=g[1]),
                          GoalStatus.STATUS_ABORTED, prefix='f',
                          extra=dict(robot_now=list(robot) if robot else [math.nan, math.nan],
                                     cause=cause, detail=detail))

    def dump_state(self):
        if self.state_path is None:
            return
        st = dict(events=dict(self.core.counts), region_states=self.core.state_counts(),
                  fallback=self.fallback)
        if st == self.last_state_dump:
            return
        self.last_state_dump = st
        try:
            with open(self.state_path + '.tmp', 'w') as f:
                json.dump(st, f)
            os.replace(self.state_path + '.tmp', self.state_path)
        except OSError:
            pass

    # ------------------------------------------------------------ 1 Hz cycle
    def explore_step(self):
        if self.core.done or self.motion is not None or self.map_msg is None:
            return
        if not self.check_nav2_active():
            return
        now = self.now_sec()
        if self.t_wait0 is None:
            self.t_wait0 = now
        robot = self.get_robot_xy()
        if robot is None:
            return
        plan = self.planning_map(now)
        if plan is None:
            return
        info = self.map_msg.info
        slam = grid_of(self.map_msg)
        mask = self.find_frontiers(slam.data)
        clusters = [np.array(c) for c in self.cluster_frontiers(mask, info.width, info.height)]
        path = None
        if self.plan_path is not None and now - self.plan_path[0] <= 3.0:
            path = self.plan_path[1]
        obstacles = self.local_obstacles(robot) if self.goal_active else None
        actions = self.core.cycle(now, robot, slam, clusters, plan, obstacles=obstacles,
                                  path=path)
        self.execute(actions, robot)
        self.publish_regions()
        self.dump_state()

    def execute(self, actions, robot):
        for a in actions:
            kind = a[0]
            if kind == 'cancel':
                self.cancel_current()
            elif kind == 'recovery':
                self.start_motion('recovery', self.recovery_speed, 0.0, self.recovery_duration)
            elif kind == 'send':
                _, x, y, yaw, gk, rid = a
                self.send_df_goal(x, y, yaw, gk, rid, robot)
            elif kind == 'no_target':
                if self.spins_done < self.max_startup_spins:
                    self.startup_spin_or_wait()
                else:
                    # nothing reachable after the start-up spins: let the sweep / completion
                    # logic run (it visits the deferred regions)
                    self.core.started = True
            elif kind == 'complete':
                counts = a[1]
                self.goal_active = False
                self.get_logger().info(
                    'No frontiers left -> exploration COMPLETE (deferred: '
                    + ', '.join(f'{s} {counts.get(s, 0)}' for s in STATES) + ').')

    # ------------------------------------------------------------ goals
    def cancel_current(self):
        self.seq += 1                  # its result is ignored from now on
        h = self.goal_handle
        if h is not None:
            h.cancel_goal_async()
        self.goal_handle = None
        self.goal_active = False
        self.current_goal = None

    def send_df_goal(self, x, y, yaw, gk, rid, robot):
        if not self.nav_client.server_is_ready():
            self.get_logger().info('Nav2 navigate_to_pose not available yet.',
                                   throttle_duration_sec=5.0)
            self.core.goal = None      # re-selected next cycle
            return
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = self.map_frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = float(x)
        ps.pose.position.y = float(y)
        ps.pose.orientation.z = math.sin(yaw / 2.0)
        ps.pose.orientation.w = math.cos(yaw / 2.0)
        goal.pose = ps
        self.seq += 1
        seq = self.seq
        self.current_goal = (x, y)
        self.target_frontier = (x, y)
        self.goal_start = tuple(robot)
        self.goal_kind_df = gk
        self.goal_active = True
        self.goal_handle = None
        fut = self.nav_client.send_goal_async(goal)
        fut.add_done_callback(lambda f, s=seq: self.df_goal_response(f, s, rid))

    def df_goal_response(self, future, seq, rid):
        handle = future.result()
        if seq != self.seq:            # cancelled / replaced before Nav2 answered
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
            return
        if handle is None or not handle.accepted:
            self.goal_active = False
            self.rejections += 1
            if self.rejections >= 3:
                self.get_logger().warn('Nav2 refused the goal 3 times.')
                self.rejections = 0
                self.execute(self.core.goal_done(self.now_sec(), 'rejected',
                                                 self.get_robot_xy(quiet=True) or (0, 0)), None)
            else:
                self.get_logger().info('Nav2 did not accept the goal; retrying shortly.')
                self.core.goal = None  # re-selected next cycle
            return
        self.rejections = 0
        self.has_explored = True
        self.goal_handle = handle
        x, y = self.current_goal
        what = 'frontier' if self.goal_kind_df == 'explore' else 'frontier (sweep check)'
        self.get_logger().info(f'Exploring {what} at ({x:.2f}, {y:.2f}) region {rid}')
        handle.get_result_async().add_done_callback(lambda f, s=seq: self.df_goal_result(f, s))

    def df_goal_result(self, future, seq):
        if seq != self.seq:
            return                     # a goal we cancelled or replaced
        status = future.result().status
        self.goal_handle = None
        self.goal_active = False
        robot = self.get_robot_xy(quiet=True) or (math.nan, math.nan)
        outcome = 'succeeded' if status == GoalStatus.STATUS_SUCCEEDED else 'aborted'
        acts = self.core.goal_done(self.now_sec(), outcome, robot)
        self.current_goal = None
        self.execute(acts, robot)
        if self.motion is None and not self.core.done:
            self.explore_step()        # event-driven: choose the next target at once

    # ------------------------------------------------------------ markers
    def publish_regions(self):
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        chosen = self.core.goal['rid'] if self.core.goal is not None else None
        for rid, rg in sorted(self.core.regions.items()):
            m = Marker()
            m.header.frame_id = self.map_frame
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'regions'
            m.id = rid
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            x, y = rg.anchor
            m.pose.position = Point(x=float(x), y=float(y), z=0.1)
            m.pose.orientation.w = 1.0
            n = rg.cluster['n'] if rg.cluster else 0
            m.scale.x = m.scale.y = m.scale.z = min(0.15 + 0.01 * n, 0.6)
            r, g, b = CHOSEN if rid == chosen else COLOURS.get(rg.state, (1.0, 1.0, 1.0))
            m.color.r, m.color.g, m.color.b = r, g, b
            m.color.a = 0.9
            ma.markers.append(m)
        self.marker_pub.publish(ma)
