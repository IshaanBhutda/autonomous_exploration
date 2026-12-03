#!/usr/bin/env python3
"""
Autonomous frontier-based exploration.

Reads /map from SLAM Toolbox, finds frontiers (free cells bordering unknown
space), clusters and scores them, and sends the best as a NavigateToPose goal
to Nav2. Repeats until no frontiers remain. The exclusion list (blacklist)
clears periodically so transient failures don't permanently exclude regions.

Frontier extraction first fills small unknown holes inside observed free
space (see fill_speckles), and each cluster's goal is the frontier cell
nearest its centroid.

Start-up sequence:
  1. wait for /map, the map->base transform, and for Nav2's bt_navigator to
     report the ACTIVE lifecycle state (goals sent earlier would be rejected);
  2. if no admissible frontier exists yet, rotate in place for one revolution
     (at most max_startup_spins times) to grow the map;
  3. explore.

All motion commanded by this node (start-up rotation, recovery reverse) is
time-bounded, non-blocking, and always ends with an explicit zero command,
because the Gazebo drive plugin keeps executing the last /cmd_vel it received.

Failure-aware mode (failure_aware: true, see failure_aware.py)
  * candidates that can never be reached on what has been observed are skipped;
  * candidates behind a blocked door / passage or a standing obstacle stay in the
    ranking, with the expected waiting time added as extra distance:
        S = w_s ln(n+1) - w_d (d + v_bar * W);
  * if such a candidate is still the best, the robot moves to the nearest point it can
    reach next to it and waits there, watching for the way to clear;
  * when a goal fails, the cause is classified (geometric / dynamic_passage /
    dynamic_obstacle / controller); only controller failures use the exclusion list.
The classifier also runs (log only) when failure_aware is false, so baseline runs
record failure causes too. With decision_log set, every decision goes to a CSV.
"""

import math
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy

from action_msgs.msg import GoalStatus
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from geometry_msgs.msg import PoseStamped, Point, Twist
from visualization_msgs.msg import Marker, MarkerArray
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from sensor_msgs.msg import LaserScan
import tf2_ros

from autonomous_exploration.failure_aware import FailureAware, GridFrame

FREE = 0
UNKNOWN = -1
LIFECYCLE_ACTIVE = 3


class RoverExplorer(Node):
    def __init__(self):
        super().__init__('explorer')

        self.declare_parameter('robot_base_frame', 'base_footprint')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('min_frontier_size', 6)
        self.declare_parameter('distance_weight', 2.0)
        self.declare_parameter('size_weight', 1.0)
        self.declare_parameter('replan_period', 2.0)
        self.declare_parameter('blacklist_radius', 0.4)
        self.declare_parameter('min_goal_distance', 0.3)
        self.declare_parameter('blacklist_clear_period', 30.0)
        self.declare_parameter('nav2_state_service', '/bt_navigator/get_state')
        self.declare_parameter('startup_spin_speed', 0.5)      # rad/s
        self.declare_parameter('max_startup_spins', 3)
        self.declare_parameter('recovery_speed', -0.15)        # m/s
        self.declare_parameter('recovery_duration', 1.5)       # s
        # Speckle filling: an unknown cell with at least this many free cells
        # among its 8 neighbours is treated as free before frontier extraction.
        self.declare_parameter('fill_min_free_neighbours', 4)
        self.declare_parameter('fill_passes', 3)
        # A region that fails this many times is treated as unreachable.
        self.declare_parameter('max_region_failures', 3)
        # Goals are cancelled after base + per_m * straight-line distance seconds.
        self.declare_parameter('goal_timeout_base', 30.0)
        self.declare_parameter('goal_timeout_per_m', 6.0)
        # weighted (WS/NF/LF baselines), failure_aware (FA v5) or deferred (deferred_node.py,
        # DEFERRED_EXPLORER_SPEC.md). failure_aware: true still selects FA (older param files).
        self.declare_parameter('explorer_mode', 'weighted')
        # failure-aware selection (Phase 2)
        self.declare_parameter('failure_aware', False)
        self.declare_parameter('classify_failures', True)    # log causes even when off
        self.declare_parameter('fa_robot_radius', 0.17)
        self.declare_parameter('fa_v_bar', 0.3)              # m/s, converts waiting to distance
        self.declare_parameter('fa_prior_blocked', 30.0)     # s, prior mean blocked time
        self.declare_parameter('fa_prior_open', 60.0)        # s, prior mean open time
        # waiting budget. v3 (final evaluation, 1 Dec): 180 / 300 s (120 / 120 was tried on dev5
        # and reverted). v4 (2 Dec): the final evaluation showed 92 % of FA's passage-waiting time
        # at phantom passages (stale SLAM marks) and 12 of 181 waits ending with the robot
        # through, so v4 waits only for CONFIRMED passages (fa_confirm_*), only if the expected
        # wait is <= fa_max_wait (else the target is excluded for blacklist_clear_period), at
        # most fa_max_total_wait per passage.
        self.declare_parameter('fa_max_wait', 60.0)          # s, longest expected wait accepted
        self.declare_parameter('fa_max_total_wait', 120.0)   # s, budget per passage
        self.declare_parameter('fa_obstacle_max_wait', 180.0)  # s, cap on an obstacle's wait (v3)
        # v4 phantom filter: a passage blocks a target only while confirmed: >= fa_confirm_hits
        # lidar endpoints inside its cells (dilated 1 cell) within fa_confirm_window s, at most
        # fa_confirm_valid s ago; otherwise targets behind it are judged on the map alone
        # (v5: off; replaced by fa_live_passages)
        self.declare_parameter('fa_confirm_passages', False)
        self.declare_parameter('fa_confirm_hits', 3)
        self.declare_parameter('fa_confirm_window', 2.0)     # s
        self.declare_parameter('fa_confirm_valid', 60.0)     # s
        # v5: passages from live lidar evidence only (FailureAware live_passages): a cell is
        # changeable if seen free AND hit by the lidar with no static cell (hit in >=
        # fa_static_ratio of the scans covering it, over >= fa_static_span s) within
        # fa_static_buffer m; a passage blocks only with a hit in the last fa_live_block_s s
        self.declare_parameter('fa_live_passages', True)
        self.declare_parameter('fa_static_ratio', 0.8)
        self.declare_parameter('fa_static_span', 30.0)       # s
        self.declare_parameter('fa_static_buffer', 0.15)     # m
        self.declare_parameter('fa_live_block_s', 2.0)       # s
        # v5: skip frontier clusters with more than this share of cells next to (8-neighbour) an
        # occupied cell ('reject','wall_frontier'): warehouse dev v4, the robot pinned itself on
        # the west wall chasing such frontiers. > 1: off
        self.declare_parameter('fa_wall_frontier_frac', 0.5)
        # v4 ablation switch: false = blocked targets are only excluded for
        # blacklist_clear_period s, never waited for or staged (run_trials condition FANW)
        self.declare_parameter('fa_wait', True)
        # v4 waiting spot: line of sight to the passage, within this distance of it
        self.declare_parameter('fa_wait_spot_dist', 2.0)     # m
        # v4 stopping rule: when only blocked targets remain, one final wait per confirmed
        # passage of min(2 x learned mean blocked time, this), then complete
        self.declare_parameter('fa_final_wait_cap', 120.0)   # s
        self.declare_parameter('fa_stage_distance', 1.0)     # m, how close to wait
        # before finishing, wait this long next to each frontier that was judged unreachable
        # without ever being tried (<= 0: 2 x fa_prior_blocked)
        self.declare_parameter('fa_final_check_wait', -1.0)  # s
        # total time (driving + waiting) for all final checks in a run (<= 0: 2 x the wait)
        self.declare_parameter('fa_final_check_budget', -1.0)  # s
        # only frontiers at least this long (m) get a final check: narrower than the
        # footprint (0.35 m) plus clearance on both sides is not a usable passage
        self.declare_parameter('fa_final_check_min_len', 0.7)   # m
        # before sending a frontier goal, ask Nav2's planner for a path on ITS costmap (which can
        # disagree with ours: stale SLAM marks, map edges); no path -> don't send the goal
        self.declare_parameter('fa_plan_check', True)
        self.declare_parameter('fa_plan_check_timeout', 5.0)   # s; no answer -> send anyway
        # this many planner refusals on one region (1.5 m) count as one failed goal
        self.declare_parameter('fa_plan_reject_limit', 3)
        # the planner has already refused this many goals from the robot's spot (0.5 m, 120 s):
        # its refusals no longer say anything about the goals (seed 1007, 1 Dec: NavFn "failed
        # to create a plan from potential" for every goal from one pose, the run ended at 4 %)
        # -> send the next goal anyway; Nav2's own recoveries and the goal result decide
        self.declare_parameter('fa_plan_override', 2)          # <= 0: off
        # a frontier rejected on the current map (geometric / no safe parking spot) is first
        # approached once: drive to the reachable point within this many metres of it that can
        # see it, if that is >= 0.5 m nearer than the robot. Seen from afar, lidar rays leave
        # unknown gaps that make open floor look cut off (final evaluation 30 Nov, doors: FA
        # never went down the corridor end the baselines mapped). <= 0: off
        self.declare_parameter('fa_approach_dist', 3.0)
        # Nav2 refuses this many different goals (> 1 m apart) from one spot (0.5 m) within
        # 120 s -> the robot is boxed in on Nav2's costmap: clear it and drive out (B1b)
        # (off by default since 29 Nov: on seed 1010 the refusals came from a stale doorway on
        # Nav2's map, not from the start pose, and escapes did not help)
        self.declare_parameter('fa_stuck_refusals', 0)       # <= 0: off
        # diagnosis: save Nav2's global costmap + SLAM map + FA's view at each refusal
        self.declare_parameter('fa_dump_refusals', True)
        # diagnosis, ALL modes (log only): the same dump at every failed frontier goal
        # (<run>/refusals/fNNN.npz), to see why a goal failed (e.g. WS stuck in open space)
        self.declare_parameter('dump_failures', True)
        # this many failed goals to one waiting spot's target -> leave that target for a while
        self.declare_parameter('fa_stage_fail_limit', 2)
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('decision_log', '')

        gp = lambda n: self.get_parameter(n).value
        self.base_frame = gp('robot_base_frame')
        self.map_frame = gp('map_frame')
        self.min_frontier_size = gp('min_frontier_size')
        self.distance_weight = gp('distance_weight')
        self.size_weight = gp('size_weight')
        self.blacklist_radius = gp('blacklist_radius')
        self.min_goal_distance = gp('min_goal_distance')
        self.blacklist_clear_period = gp('blacklist_clear_period')
        self.spin_speed = gp('startup_spin_speed')
        self.max_startup_spins = gp('max_startup_spins')
        self.recovery_speed = gp('recovery_speed')
        self.recovery_duration = gp('recovery_duration')
        self.fill_min_free = gp('fill_min_free_neighbours')
        self.fill_passes = gp('fill_passes')
        self.max_region_failures = gp('max_region_failures')
        self.goal_timeout_base = gp('goal_timeout_base')
        self.goal_timeout_per_m = gp('goal_timeout_per_m')
        self.explorer_mode = str(gp('explorer_mode'))
        if self.explorer_mode not in ('weighted', 'failure_aware', 'deferred'):
            raise ValueError(f'explorer_mode {self.explorer_mode!r}: weighted, failure_aware '
                             'or deferred')
        self.failure_aware = (bool(gp('failure_aware'))
                              or self.explorer_mode == 'failure_aware')
        if self.explorer_mode == 'deferred' and self.failure_aware:
            raise ValueError('explorer_mode deferred with failure_aware: true')
        self.v_bar = gp('fa_v_bar')
        self.stage_distance = gp('fa_stage_distance')
        self.max_wait = gp('fa_max_wait')
        self.fa_wait = bool(gp('fa_wait'))
        self.wait_spot_dist = gp('fa_wait_spot_dist')
        self.final_wait_cap = gp('fa_final_wait_cap')
        self.wall_frontier_frac = gp('fa_wall_frontier_frac')
        self.blocked_excl = []          # v4: (x, y, t, passages, reason) blocked targets excluded
        self.wait_ctx = None            # v4: what the robot is waiting at (checked on every scan)
        self.fw = None                  # v4: final wait in progress (stopping rule)
        self.final_check_wait = gp('fa_final_check_wait')
        if self.final_check_wait <= 0.0:
            self.final_check_wait = 2.0 * gp('fa_prior_blocked')
        self.final_check_budget = gp('fa_final_check_budget')
        if self.final_check_budget <= 0.0:
            self.final_check_budget = 2.0 * self.final_check_wait
        self.final_check_min_len = gp('fa_final_check_min_len')
        self.plan_check = self.failure_aware and bool(gp('fa_plan_check'))
        self.plan_check_timeout = gp('fa_plan_check_timeout')
        self.plan_reject_limit = gp('fa_plan_reject_limit')
        self.plan_override = gp('fa_plan_override')
        self.approach_dist = gp('fa_approach_dist')
        self.approached = []            # (x, y): frontier points already approached once
        self.plan_pending = None        # dict while a ComputePathToPose check is out
        self.plan_rejects = []          # [x, y, n]: planner refusals per region
        self.stuck_refusals = gp('fa_stuck_refusals')
        self.stage_fail_limit = gp('fa_stage_fail_limit')
        self.start_refusals = []        # (t, rx, ry, gx, gy): goals Nav2 refused / aborted at once
        self.stage_target = None        # target of the waiting spot being driven to
        self.stage_fails = []           # [x, y, n]: failed waiting-spot goals per target
        self.goal_start = None          # robot position when the current goal was sent
        self.front_min = (0.0, float('inf'))   # (t, nearest lidar range ahead)
        self.motion_queue = []          # further motions after the current one
        self.costmap_msg = None
        self.local_msg = None           # Nav2 local costmap (odom frame), for the dumps
        self.dump_scan = None           # last LaserScan, for the dumps
        self.dump_plans = {}            # topic -> (t, (N, 2) xy): last global plan per topic
        self.dump_cmd = deque()         # (t, vx, wz) of /cmd_vel, last 30 s
        self.dump_odom = deque()        # (t, x, y, yaw, vx, wz) from /odom at <= 5 Hz, 30 s
        self.dump_eval = deque()        # (t, raw bytes) of DWB /evaluation, <= 2 Hz, 20 s
        self.dump_eval_last = -1.0      # time of the last /evaluation received (any)
        self.dump_dir = None
        self.dump_failures = bool(gp('dump_failures'))
        if gp('decision_log') and ((self.plan_check and gp('fa_dump_refusals'))
                                   or self.dump_failures):
            import os
            self.dump_dir = os.path.join(os.path.dirname(gp('decision_log')), 'refusals')
            os.makedirs(self.dump_dir, exist_ok=True)
        self.n_dumps = 0
        self.fa = None
        if self.failure_aware or gp('classify_failures'):
            self.fa = FailureAware(robot_radius=gp('fa_robot_radius'), v_bar=self.v_bar,
                                   prior_blocked=gp('fa_prior_blocked'),
                                   prior_open=gp('fa_prior_open'), max_wait=gp('fa_max_wait'),
                                   max_total_wait=gp('fa_max_total_wait'),
                                   obstacle_max_wait=gp('fa_obstacle_max_wait'),
                                   # FA only: baselines keep classifying on the raw map
                                   confirm_passages=self.failure_aware
                                   and bool(gp('fa_confirm_passages')),
                                   confirm_hits=gp('fa_confirm_hits'),
                                   confirm_window=gp('fa_confirm_window'),
                                   confirm_valid=gp('fa_confirm_valid'),
                                   live_passages=self.failure_aware
                                   and bool(gp('fa_live_passages')),
                                   static_ratio=gp('fa_static_ratio'),
                                   static_span=gp('fa_static_span'),
                                   static_buffer=gp('fa_static_buffer'),
                                   live_block_s=gp('fa_live_block_s'))
        self.goal_kind = 'frontier'        # 'frontier' or 'staging' (waiting spot)
        self.waiting_for = None
        self.wait_t0 = 0.0
        self.track = []                 # recent (t, x, y) while a goal is active
        self.final_pass_done = False
        self.reach_counts = []          # [x, y, n]: frontier regions reached (FA mode)
        self.logged_rejects = set()     # (x, y, kind) rejections already logged
        self.checked = []               # (x, y) untried-unreachable frontiers already checked
        self.check_target = None        # final check in progress: (x, y)
        self.check_t0 = None
        self.check_tries = 0
        self.check_spent = 0.0          # s spent on final checks so far (driving + waiting)
        self.check_share_end = 0.0      # check_spent value at which the current target's share ends
        self.check_last = None          # time of the last final_check call while checking
        self.obstacle_cancels = []      # [x, y, n]: consecutive blocked_obstacle stall cancels
        self.blocked_since = None
        self.preempted = None
        self.t_last_scan = 0.0
        self.dlog = None
        if gp('decision_log'):
            self.dlog = open(gp('decision_log'), 'w')
            self.dlog.write('t,event,kind,x,y,dist,wait,score,detail\n')

        self.map_msg = None
        self.blacklist = []
        self.current_goal = None
        self.target_frontier = None
        self.goal_active = False
        self.has_explored = False      # True once Nav2 has accepted a goal
        self.spins_done = 0
        self.rejections = 0
        self.retry_after = 0.0
        self.permanent = []            # regions treated as unreachable
        self.fail_counts = []          # [x, y, failures] per region
        self.goal_handle = None
        self.goal_dist = 0.0
        self.goal_deadline = None
        self.cancel_sent = False
        self.complete_cycles = 0
        self.motion = None             # (name, Twist, end_time) while moving
        self.nav2_ready = False
        self.state_future = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        map_qos = QoSProfile(depth=1)
        map_qos.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
        map_qos.reliability = QoSReliabilityPolicy.RELIABLE
        self.create_subscription(OccupancyGrid, '/map', self.map_cb, map_qos)
        if self.dump_dir is not None:
            self.create_subscription(OccupancyGrid, 'global_costmap/costmap', self.costmap_cb,
                                     map_qos)
            # the controller plans on the local costmap: a goal can fail with a global path
            # (WS stuck in the open corridor, abccheck), so dump that one too
            self.create_subscription(OccupancyGrid, 'local_costmap/costmap', self.local_cb,
                                     map_qos)
            self.create_subscription(LaserScan, gp('scan_topic'), self.dump_scan_cb, 2)
            # what the planner produced ('plan', also FA's plan checks) and what the
            # controller is following ('received_global_plan', DWB), plus the velocity
            # commands and the motion they produced: is the stall a bad plan or the controller?
            for topic in ('plan', 'received_global_plan'):
                self.create_subscription(Path, topic,
                                         lambda m, tp=topic: self.dump_plan_cb(tp, m), 2)
            self.create_subscription(Twist, 'cmd_vel', self.dump_cmd_cb, 20)
            self.create_subscription(Odometry, 'odom', self.dump_odom_cb, 20)
            # DWB's scores for every candidate motion (publish_evaluation in nav2_params):
            # ~800 trajectories per cycle, so kept as raw bytes, decoded only for a dump
            try:
                from dwb_msgs.msg import LocalPlanEvaluation
                self.create_subscription(LocalPlanEvaluation, 'evaluation', self.dump_eval_cb,
                                         2, raw=True)
            except ImportError:
                self.get_logger().warn('dwb_msgs not found: no controller evaluations in dumps')
        if self.fa is not None:
            self.create_subscription(LaserScan, gp('scan_topic'), self.scan_cb, 5)

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.plan_client = (ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
                            if self.plan_check else None)
        self.clear_clients = ([self.create_client(ClearEntireCostmap, n) for n in
                               ('global_costmap/clear_entirely_global_costmap',
                                'local_costmap/clear_entirely_local_costmap')]
                              if self.failure_aware else [])
        self.state_client = self.create_client(GetState, gp('nav2_state_service'))
        self.marker_pub = self.create_publisher(MarkerArray, '/frontier_markers', 1)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.timer = self.create_timer(gp('replan_period'), self.explore_step)
        self.motion_timer = self.create_timer(0.1, self.motion_tick)
        self.get_logger().info('Rover explorer up. Waiting for /map and Nav2... '
                               f'(failure-aware: {"on" if self.failure_aware else "off"})')

    def now_sec(self):
        return self.get_clock().now().nanoseconds / 1e9

    def costmap_cb(self, msg):
        self.costmap_msg = msg

    def local_cb(self, msg):
        self.local_msg = msg

    def dump_scan_cb(self, msg):
        self.dump_scan = msg

    def dump_plan_cb(self, topic, msg):
        xy = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses],
                      np.float32).reshape(-1, 2)
        self.dump_plans[topic] = (self.now_sec(), msg.header.frame_id, xy)

    @staticmethod
    def _trim(dq, t, keep=30.0):
        while dq and t - dq[0][0] > keep:
            dq.popleft()

    def dump_cmd_cb(self, msg):
        t = self.now_sec()
        self.dump_cmd.append((t, msg.linear.x, msg.angular.z))
        self._trim(self.dump_cmd, t)

    def dump_eval_cb(self, raw):
        t = self.now_sec()
        self.dump_eval_last = t
        if self.dump_eval and t - self.dump_eval[-1][0] < 0.5:
            self.dump_eval[-1] = (self.dump_eval[-1][0], self.dump_eval[-1][1], raw)
            return
        self.dump_eval.append((t, raw, raw))         # (t, first in slot, latest in slot)
        self._trim(self.dump_eval, t, keep=20.0)

    def eval_summary(self):
        """Decode the kept DWB evaluations into arrays for a dump (see analyze_refusals.py)."""
        if not self.dump_eval:
            return dict(eval_last=self.dump_eval_last)
        from dwb_msgs.msg import LocalPlanEvaluation
        from rclpy.serialization import deserialize_message
        names, rows = [], []
        for t, raw, _ in self.dump_eval:
            try:
                ev = deserialize_message(raw, LocalPlanEvaluation)
            except Exception:
                continue
            rows.append((t, ev))
            for ts in ev.twists:
                for cs in ts.scores:
                    if cs.name not in names:
                        names.append(cs.name)
        k = len(names)
        n = len(rows)
        t_arr = np.zeros(n)
        best = np.full((n, 3), np.nan)       # vx, wz, total of the chosen trajectory
        fwd = np.full((n, 3), np.nan)        # same for the best legal one with vx >= 0.05
        best_c = np.full((n, k), np.nan)     # weighted critic scores (raw * scale)
        fwd_c = np.full((n, k), np.nan)
        illegal = np.zeros((n, k))           # illegal trajectories, by the critic that failed
        legal = np.zeros(n)
        fwd_illegal = np.zeros((n, k))       # same, forward ones only
        fwd_legal = np.zeros(n)
        for i, (t, ev) in enumerate(rows):
            t_arr[i] = t
            bi, bf, bft = ev.best_index, None, None
            for j, ts in enumerate(ev.twists):
                v = ts.traj.velocity
                forward = v.x >= 0.05
                if ts.total < 0:
                    for cs in ts.scores[:1]:
                        illegal[i, names.index(cs.name)] += 1
                        if forward:
                            fwd_illegal[i, names.index(cs.name)] += 1
                    continue
                legal[i] += 1
                if forward:
                    fwd_legal[i] += 1
                    if bft is None or ts.total < bft:
                        bf, bft = j, ts.total
            for idx, dst, dc in ((bi, best, best_c), (bf, fwd, fwd_c)):
                if idx is None or idx >= len(ev.twists):
                    continue
                ts = ev.twists[idx]
                dst[i] = (ts.traj.velocity.x, ts.traj.velocity.theta, ts.total)
                for cs in ts.scores:
                    dc[i, names.index(cs.name)] = cs.raw_score * cs.scale
        return dict(eval_last=self.dump_eval_last, eval_names=np.array(names), eval_t=t_arr,
                    eval_best=best, eval_fwd=fwd, eval_best_c=best_c, eval_fwd_c=fwd_c,
                    eval_illegal=illegal, eval_legal=legal, eval_fwd_illegal=fwd_illegal,
                    eval_fwd_legal=fwd_legal)

    def dump_odom_cb(self, msg):
        t = self.now_sec()
        if self.dump_odom and t - self.dump_odom[-1][0] < 0.2:
            return
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.dump_odom.append((t, msg.pose.pose.position.x, msg.pose.pose.position.y, yaw,
                               msg.twist.twist.linear.x, msg.twist.twist.angular.z))
        self._trim(self.dump_odom, t)

    def odom_pose(self, child):
        """(x, y, yaw) of a frame in the local costmap's frame, or NaNs."""
        frame = self.local_msg.header.frame_id if self.local_msg is not None else 'odom'
        try:
            t = self.tf_buffer.lookup_transform(frame, child, rclpy.time.Time())
        except Exception:
            return [math.nan] * 3
        q = t.transform.rotation
        return [t.transform.translation.x, t.transform.translation.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))]

    def dump_refusal(self, req, status, prefix='r', extra=None):
        """Save what Nav2 and FA each believe at a planner refusal (prefix 'r') or a failed goal
        (prefix 'f') (tools/analyze_refusals.py)."""
        if self.dump_dir is None or self.n_dumps >= 400:
            return
        import os

        def grid(msg):
            if msg is None:
                return np.zeros((0, 0), np.int8), np.zeros(5)
            i = msg.info
            return (np.array(msg.data, np.int8).reshape(i.height, i.width),
                    np.array([i.origin.position.x, i.origin.position.y, i.resolution,
                              i.width, i.height]))
        cost, cost_info = grid(self.costmap_msg)
        slam, slam_info = grid(self.map_msg)
        local, local_info = grid(self.local_msg)
        sc = self.dump_scan
        scan = dict(scan_ranges=np.array(sc.ranges, np.float32),
                    scan_angles=np.array([sc.angle_min, sc.angle_increment, sc.range_min,
                                          sc.range_max]),
                    scan_pose=self.odom_pose(sc.header.frame_id)) if sc is not None else {}
        for topic, (tp, frame, xy) in self.dump_plans.items():
            scan[f'{topic}_xy'] = xy
            scan[f'{topic}_t'] = tp
            scan[f'{topic}_frame'] = frame
        scan['cmd_hist'] = np.array(self.dump_cmd, np.float64).reshape(-1, 3)
        scan['odom_hist'] = np.array(self.dump_odom, np.float64).reshape(-1, 6)
        try:
            scan.update(self.eval_summary())
        except Exception as e:           # never let diagnostics stop exploration
            self.get_logger().warn(f'evaluation summary failed: {e}', throttle_duration_sec=30.0)
        out = dict(t=self.now_sec(), status=status, robot=[req['rx'], req['ry']],
                   goal=[req['gx'], req['gy']], frontier=[req['fx'], req['fy']],
                   cost=cost, cost_info=cost_info, slam=slam, slam_info=slam_info,
                   cost_stamp=(self.costmap_msg.header.stamp.sec +
                               self.costmap_msg.header.stamp.nanosec * 1e-9
                               if self.costmap_msg is not None else -1.0),
                   kind=prefix, local=local, local_info=local_info,
                   local_robot=self.odom_pose(self.base_frame), **scan, **(extra or {}))
        fa = self.fa
        if fa is not None and fa.frame is not None:
            f = fa.frame
            out.update(fa_info=np.array([f.ox, f.oy, f.res, f.w, f.h]),
                       fa_occ=fa.occ, fa_recent=fa.recent,
                       fa_live=fa._traversable('live')[0])
        try:
            np.savez_compressed(os.path.join(self.dump_dir, f'{prefix}{self.n_dumps:03d}.npz'),
                                **out)
            self.n_dumps += 1
        except Exception as e:           # never let diagnostics stop exploration
            self.get_logger().warn(f'Refusal dump failed: {e}', throttle_duration_sec=30.0)

    def map_cb(self, msg):
        self.map_msg = msg
        if self.fa is not None:
            info = msg.info
            frame = GridFrame(info.origin.position.x, info.origin.position.y, info.resolution,
                              info.width, info.height)
            grid = np.array(msg.data, dtype=np.int16).reshape(info.height, info.width)
            self.fa.update_map(grid, frame, self.now_sec(), self.get_robot_xy(quiet=True))
            self.log_passage_events()

    def scan_cb(self, msg):
        """Lidar points in the map frame -> unexplained obstacles and tracks (5 Hz is enough)."""
        t = self.now_sec()
        if t - self.t_last_scan < 0.2 or self.fa.frame is None:
            return
        self.t_last_scan = t
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, msg.header.frame_id,
                                                 rclpy.time.Time())
        except Exception:
            return
        r = np.asarray(msg.ranges, dtype=float)
        a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        ok = np.isfinite(r) & (r > msg.range_min) & (r < msg.range_max - 0.05)
        r, a = r[ok], a[ok]
        ahead = np.abs(np.arctan2(np.sin(a), np.cos(a))) < 0.5
        self.front_min = (t, float(r[ahead].min()) if ahead.any() else float('inf'))
        q = tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        tx, ty = tf.transform.translation.x, tf.transform.translation.y
        pts = np.stack([tx + r * np.cos(a + yaw), ty + r * np.sin(a + yaw)], axis=1)
        self.fa.update_scan(pts, t, origin=(tx, ty))
        self.log_passage_events()
        if self.failure_aware and self.wait_ctx is not None:
            self.check_wait_open()

    def log_passage_events(self):
        """v4: passage confirmation changes (confirmed / unconfirmed / expired) -> decisions.csv"""
        if self.fa is None or not self.fa.events:
            return
        for t, st, p in self.fa.drain_events():
            try:
                cx, cy = p.centroid(self.fa.frame)
            except Exception:
                cx = cy = float('nan')
            self.log_decision('passage', st, cx, cy,
                              detail=f'pid={p.id};cells={len(p.cells)};'
                                     f'mean_blocked={p.mean_blocked():.0f}')

    def check_wait_open(self):
        """v4, on every scan (5 Hz) while waiting at a blocked target: send the goal as soon as
        the way is open, instead of at the next replan (1-2 s later)."""
        ctx = self.wait_ctx
        if self.goal_active or self.plan_pending is not None or self.motion is not None:
            return
        robot = self.get_robot_xy(quiet=True)
        if robot is None or self.fa.frame is None:
            return
        fx, fy = ctx['target']
        info = self.fa.assess(robot, (fx, fy))
        if info['kind'] != 'open':
            return
        now = self.now_sec()
        if ctx.get('t_open') is None:
            ctx['t_open'] = now
        g = self.fa.safe_goal(robot, (fx, fy))
        gx, gy = g if g is not None else (fx, fy)
        self.blocked_excl = [e for e in self.blocked_excl
                             if math.hypot(e[0] - fx, e[1] - fy) >= 1.5]
        self.waiting_for = None
        self.fw = None
        self.target_frontier = (fx, fy)
        self.goal_kind = 'frontier'
        rx, ry = robot
        req = dict(fx=fx, fy=fy, gx=gx, gy=gy, rx=rx, ry=ry, dist=math.hypot(fx - rx, fy - ry),
                   size=ctx.get('size', 0), score=ctx.get('score', float('nan')), kind='open',
                   t=now)
        self.request_or_dispatch(req)

    def request_or_dispatch(self, req):
        if self.plan_check and self.plan_client.server_is_ready():
            self.request_plan(req)
        else:
            self.dispatch(req)

    def log_decision(self, event, kind='', x=float('nan'), y=float('nan'), dist=float('nan'),
                     wait=float('nan'), score=float('nan'), detail=''):
        if self.dlog is None:
            return
        self.dlog.write(f'{self.now_sec():.2f},{event},{kind},{x:.3f},{y:.3f},{dist:.3f},'
                        f'{wait:.2f},{score:.3f},{detail}\n')
        self.dlog.flush()

    def pose_detail(self, robot):
        """robot=(x;y);goal=(x;y) for failure rows (log only, all modes): lets
        tools/analyze_failures.py check each classified cause against the world's ground truth."""
        r = f'robot=({robot[0]:.2f};{robot[1]:.2f})' if robot is not None else 'robot=()'
        g = self.current_goal
        return r + (f';goal=({g[0]:.2f};{g[1]:.2f})' if g is not None else '')

    def get_robot_xy(self, quiet=False):
        try:
            t = self.tf_buffer.lookup_transform(
                self.map_frame, self.base_frame, rclpy.time.Time())
            return (t.transform.translation.x, t.transform.translation.y)
        except Exception as e:
            if not quiet:
                self.get_logger().warn(f'TF lookup failed: {e}', throttle_duration_sec=5.0)
            return None

    def get_robot_yaw(self):
        try:
            q = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame,
                                                rclpy.time.Time()).transform.rotation
            return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        except Exception:
            return None

    # ------------------------------------------------------------ Nav2 readiness
    def check_nav2_active(self):
        """Non-blocking check that bt_navigator is ACTIVE before sending goals."""
        if self.nav2_ready:
            return True
        if self.state_future is None:
            if self.state_client.service_is_ready():
                self.state_future = self.state_client.call_async(GetState.Request())
            else:
                self.get_logger().info('Waiting for Nav2 to start...', throttle_duration_sec=5.0)
            return False
        if not self.state_future.done():
            return False
        res = self.state_future.result()
        self.state_future = None
        if res is not None and res.current_state.id == LIFECYCLE_ACTIVE:
            self.nav2_ready = True
            self.get_logger().info('Nav2 is active.')
            return True
        label = res.current_state.label if res is not None else 'unknown'
        self.get_logger().info(f'Waiting for Nav2 to become active (state: {label})...',
                               throttle_duration_sec=5.0)
        return False

    # ------------------------------------------------- bounded, non-blocking motion
    def start_motion(self, name, linear, angular, duration):
        tw = Twist()
        tw.linear.x = float(linear)
        tw.angular.z = float(angular)
        self.motion = (name, tw, self.now_sec() + duration)
        self.cmd_pub.publish(tw)

    def motion_tick(self):
        if self.motion is None:
            return
        name, tw, end = self.motion
        now = self.now_sec()
        blocked = (name == 'escape_drive' and now - self.front_min[0] < 0.5
                   and self.front_min[1] < 0.25)
        if now < end and not blocked:
            self.cmd_pub.publish(tw)
            return
        self.motion = None
        stop = Twist()
        self.cmd_pub.publish(stop)
        self.cmd_pub.publish(stop)
        if blocked:
            self.motion_queue = []
            self.get_logger().info('Escape: obstacle ahead, stopping early.')
        if self.motion_queue:
            self.start_motion(*self.motion_queue.pop(0))
            return
        if name == 'recovery':
            self.get_logger().info('Backed out; will try a different frontier.')

    def report_no_candidate(self, mask, rx, ry, too_close, excluded, nearest):
        """Explain, once every few seconds, why no frontier was admissible."""
        sizes = sorted(getattr(self, 'last_raw_sizes', []), reverse=True)
        near = f'{nearest:.2f} m' if nearest is not None else 'n/a'
        self.get_logger().info(
            f'Diagnostics: {int(mask.sum())} frontier cells in {len(sizes)} clusters '
            f'(largest {sizes[:5]}; need >= {self.min_frontier_size}); '
            f'rejected {too_close} too close (nearest {near}, min {self.min_goal_distance} m), '
            f'{excluded} excluded; robot at ({rx:.2f}, {ry:.2f})',
            throttle_duration_sec=5.0)

    def startup_spin_or_wait(self):
        if self.spins_done < self.max_startup_spins:
            self.spins_done += 1
            duration = 2.0 * math.pi / abs(self.spin_speed)
            self.get_logger().info(
                f'Startup spin {self.spins_done}/{self.max_startup_spins}: '
                'growing map to find frontiers...')
            self.start_motion('startup_spin', 0.0, self.spin_speed, duration)
        else:
            self.get_logger().info('No admissible frontier yet after start-up spins; waiting.',
                                   throttle_duration_sec=10.0)

    def grid_to_world(self, mx, my, info):
        x = info.origin.position.x + (mx + 0.5) * info.resolution
        y = info.origin.position.y + (my + 0.5) * info.resolution
        return x, y

    def fill_speckles(self, free, unknown):
        """Treat small unknown holes inside observed free space as free.

        A fresh occupancy grid contains isolated unknown cells between laser
        rays (SLAM marks a cell free only after enough rays pass through it).
        Each such hole would otherwise produce frontier cells, and they merge
        with the real frontier into one large cluster. An unknown cell with at
        least fill_min_free free cells among its 8 neighbours is filled; a
        straight or diagonal boundary with unknown space has at most 3, so real
        frontiers are never filled."""
        h, w = free.shape
        for _ in range(int(self.fill_passes)):
            p = np.pad(free, 1).astype(np.uint8)
            n = np.zeros((h, w), dtype=np.uint8)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy or dx:
                        n += p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            fill = unknown & (n >= self.fill_min_free)
            if not fill.any():
                break
            free = free | fill
            unknown = unknown & ~fill
        return free, unknown

    def find_frontiers(self, grid):
        free = (grid == FREE)
        unknown = (grid == UNKNOWN)
        free, unknown = self.fill_speckles(free, unknown)
        nbr_unknown = np.zeros_like(unknown)
        nbr_unknown[1:, :]  |= unknown[:-1, :]
        nbr_unknown[:-1, :] |= unknown[1:, :]
        nbr_unknown[:, 1:]  |= unknown[:, :-1]
        nbr_unknown[:, :-1] |= unknown[:, 1:]
        return free & nbr_unknown

    def cluster_frontiers(self, mask, w, h):
        visited = np.zeros_like(mask, dtype=bool)
        clusters = []
        raw_sizes = []
        ys, xs = np.where(mask)
        for (sy, sx) in zip(ys.tolist(), xs.tolist()):
            if visited[sy, sx]:
                continue
            q = deque([(sy, sx)])
            visited[sy, sx] = True
            comp = []
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            raw_sizes.append(len(comp))
            if len(comp) >= self.min_frontier_size:
                clusters.append(comp)
        self.last_raw_sizes = raw_sizes
        return clusters

    def exclusion_state(self, x, y, now):
        r = self.blacklist_radius
        if any(math.hypot(x - px, y - py) < r for px, py in self.permanent):
            return 'permanent'
        if any(math.hypot(x - bx, y - by) < r and now - t < self.blacklist_clear_period
               for bx, by, t in self.blacklist):
            return 'temporary'
        if any(math.hypot(x - e[0], y - e[1]) < r and now - e[2] < self.blacklist_clear_period
               for e in self.blocked_excl):
            return 'blocked'
        return None

    def explore_step(self):
        if self.goal_active:
            self.check_goal_timeout()
            return
        if self.plan_pending is not None:
            req = self.plan_pending
            if self.now_sec() - req['t'] > self.plan_check_timeout:
                # planner did not answer: behave as without the check
                self.plan_pending = None
                self.log_decision('plan_check', 'timeout', req['fx'], req['fy'])
                self.dispatch(req)
            return
        if self.motion is not None:
            return
        if self.now_sec() < self.retry_after or self.map_msg is None:
            return
        if not self.check_nav2_active():
            return

        now = self.now_sec()
        # Each exclusion expires blacklist_clear_period seconds after its failure.
        self.blacklist = [(bx, by, t) for (bx, by, t) in self.blacklist
                          if now - t < self.blacklist_clear_period]
        self.blocked_excl = [e for e in self.blocked_excl
                             if now - e[2] < self.blacklist_clear_period]

        info = self.map_msg.info
        w, h = info.width, info.height
        grid = np.array(self.map_msg.data, dtype=np.int16).reshape(h, w)

        robot = self.get_robot_xy()
        if robot is None:
            return
        rx, ry = robot

        mask = self.find_frontiers(grid)
        clusters = self.cluster_frontiers(mask, w, h)
        if not clusters:
            self.publish_markers([], None)
            if self.has_explored:
                self.get_logger().info('No frontiers left -> exploration COMPLETE.')
            else:
                self.report_no_candidate(mask, rx, ry, 0, 0, None)
                self.startup_spin_or_wait()
            return

        best, best_score, best_info = None, -float('inf'), None
        candidates = []
        near_wall = (self.near_occupied(grid)
                     if self.failure_aware and self.wall_frontier_frac <= 1.0 else None)
        too_close = excluded = unreachable = 0
        blocked = geometric = 0
        excluded_blocked = 0            # v4: blocked targets excluded (not waitable)
        nearest = None
        for comp in clusters:
            arr = np.array(comp)
            cy, cx = arr[:, 0].mean(), arr[:, 1].mean()
            # Goal = the frontier cell nearest the centroid, so the target always
            # lies on the frontier itself (a centroid can fall inside a wall,
            # in unknown space, or on the robot for a curved frontier).
            k = int(np.argmin((arr[:, 0] - cy) ** 2 + (arr[:, 1] - cx) ** 2))
            wx, wy = self.grid_to_world(arr[k, 1], arr[k, 0], info)
            dist = math.hypot(wx - rx, wy - ry)
            nearest = dist if nearest is None else min(nearest, dist)
            if dist < self.min_goal_distance:
                too_close += 1
                continue
            state = self.exclusion_state(wx, wy, now)
            if state == 'permanent':
                unreachable += 1
                continue
            if state == 'temporary':
                excluded += 1
                continue
            if state == 'blocked':
                excluded_blocked += 1
                continue
            info_a = None
            if near_wall is not None and self.wall_hugging(near_wall, arr):
                geometric += 1
                candidates.append((wx, wy, len(comp), 'wall_frontier'))
                self.log_reject(wx, wy, 'wall_frontier', dist, len(comp))
                continue
            if self.failure_aware:
                # assess several cells of the frontier, not only the one nearest the centroid
                # (that one may sit on a door jamb: FailureAware.frontier_goal)
                order = np.argsort((arr[:, 0] - cy) ** 2 + (arr[:, 1] - cx) ** 2,
                                   kind='stable')
                pts = [self.grid_to_world(arr[i, 1], arr[i, 0], info) for i in order]

                def skip(x, y):
                    return (math.hypot(x - rx, y - ry) < self.min_goal_distance
                            or self.exclusion_state(x, y, now) is not None)
                pick = self.fa.frontier_goal((rx, ry), pts, skip=skip)
                if pick is not None:
                    wx, wy, info_a = pick
                    dist = math.hypot(wx - rx, wy - ry)
                else:
                    info_a = dict(kind='geometric', wait=math.inf)
                if info_a['kind'] in ('geometric', 'no_safe_goal') and pick is not None:
                    ap = self.approach_point((rx, ry), wx, wy)
                    if ap is not None:
                        info_a = dict(kind='approach', wait=0.0, goal=ap,
                                      reason=info_a['kind'])
                why = self.no_wait_reason(info_a)
                if why is not None:
                    ps = info_a.get('passages') or []
                    if ps and all(p.final_done for p in ps):
                        # its passage had its final wait: unreachable for this run
                        info_a = dict(info_a, kind='given_up')
                    else:
                        self.exclude_blocked(wx, wy, ps, why, dist, len(comp))
                        excluded_blocked += 1
                        candidates.append((wx, wy, len(comp), info_a['kind']))
                        continue
                if info_a['kind'] in ('geometric', 'given_up', 'no_safe_goal'):
                    geometric += 1
                    candidates.append((wx, wy, len(comp), info_a['kind']))
                    self.log_reject(wx, wy, info_a['kind'], dist, len(comp))
                    continue
                d_eff = self.fa.effective_distance(dist, info_a['wait'])
                if info_a['kind'] not in ('open', 'approach'):
                    blocked += 1
            else:
                d_eff = dist
            score = self.size_weight * math.log(len(comp) + 1) - self.distance_weight * d_eff
            candidates.append((wx, wy, len(comp), info_a['kind'] if info_a else 'open'))
            if score > best_score:
                best_score, best, best_info = score, (wx, wy), (info_a, dist, len(comp))

        self.publish_markers(candidates, best)
        unreachable += geometric
        if best is None:
            if not self.has_explored:
                self.report_no_candidate(mask, rx, ry, too_close,
                                         excluded + unreachable, nearest)
                self.startup_spin_or_wait()
            elif excluded == 0 and self.failure_aware and excluded_blocked \
                    and self.final_wait_step(rx, ry):
                pass                    # v4 stopping rule: one final wait per confirmed passage
            elif excluded == 0 and self.failure_aware and self.final_check(candidates, rx, ry):
                pass
            elif excluded == 0 and self.failure_aware and self.permanent \
                    and not self.final_pass_done:
                # before giving up on areas that failed repeatedly (often because a person or a
                # door was in the way at the time), clear the exclusions and try once more
                self.final_pass_done = True
                self.get_logger().info(f'Final pass: retrying {len(self.permanent)} excluded '
                                       'region(s) before finishing.')
                self.log_decision('final_pass', detail=f'{len(self.permanent)} regions')
                self.permanent, self.fail_counts, self.blacklist = [], [], []
                self.blocked_excl = []
                self.reach_counts, self.plan_rejects, self.stage_fails = [], [], []
                self.approached = []
                self.complete_cycles = 0
            elif excluded == 0:
                # Only unreachable or robot-adjacent frontiers remain.
                self.complete_cycles += 1
                if self.complete_cycles == 3:
                    self.log_decision('complete', detail=f'{unreachable} unreachable')
                if self.complete_cycles >= 3:
                    self.get_logger().info(
                        f'No frontiers left -> exploration COMPLETE ({unreachable} unreachable '
                        f'region(s), {too_close} adjacent frontier(s) ignored).')
            else:
                self.complete_cycles = 0
                self.get_logger().info('Remaining frontiers temporarily excluded; waiting.',
                                       throttle_duration_sec=5.0)
            return

        self.complete_cycles = 0
        self.check_target, self.check_last = None, None    # exploring again: stop the clock
        self.fw = None
        fx, fy = best
        info_a, dist, size = best_info
        if info_a is not None and info_a['kind'] not in ('open', 'approach'):
            self.wait_for_blocked(fx, fy, rx, ry, info_a, best_score, size)
            return
        ctx = self.wait_ctx
        if ctx is not None and math.hypot(ctx['target'][0] - fx, ctx['target'][1] - fy) < 1.5:
            if ctx.get('t_open') is None:
                ctx['t_open'] = now                 # seen open by the replan, not the scan check
        else:
            self.wait_ctx = None                    # going somewhere else
        self.waiting_for = None
        self.target_frontier = (fx, fy)
        self.goal_kind = 'frontier'
        if self.failure_aware and self.reach_count(fx, fy) >= 2:
            # reached this region twice and a frontier is still there: from the reachable
            # spots the robot cannot see it, so going again would loop forever
            self.log_decision('failure', 'unobservable', fx, fy,
                              detail=self.pose_detail((rx, ry)))
            self.get_logger().warn(f'Goal status reached twice but frontier near ({fx:.2f}, '
                                   f'{fy:.2f}) persists; failure classified as unobservable; '
                                   'excluding the region.')
            self.record_failure()
            return
        gx, gy = info_a['goal'] if info_a and 'goal' in info_a else (fx, fy)
        req = dict(fx=fx, fy=fy, gx=gx, gy=gy, rx=rx, ry=ry, dist=dist, size=size,
                   score=best_score, kind=info_a['kind'] if info_a else 'open', t=now)
        if req['kind'] == 'approach':
            req['reason'] = info_a['reason']
        self.request_or_dispatch(req)

    @staticmethod
    def near_occupied(grid, occ_threshold=50):
        """Cells within 1 cell (8-neighbourhood) of an occupied SLAM cell (v5)."""
        occ = grid >= occ_threshold
        h, w = occ.shape
        p = np.pad(occ, 1)
        out = np.zeros((h, w), bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                out |= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        return out

    def wall_hugging(self, near_wall, arr):
        """v5: a frontier cluster (cells arr: (n, 2) rows, cols) with more than
        fa_wall_frontier_frac of its cells next to an occupied cell runs along a wall: skip it."""
        return float(near_wall[arr[:, 0], arr[:, 1]].mean()) > self.wall_frontier_frac

    def dispatch(self, req):
        ctx = self.wait_ctx
        if ctx is not None and ctx.get('t_open') is not None and math.hypot(
                ctx['target'][0] - req['fx'], ctx['target'][1] - req['fy']) < 1.5:
            # v4: the way opened while waiting: how long until the goal went out
            now = self.now_sec()
            self.log_decision('opened', ctx['kind'], req['fx'], req['fy'],
                              wait=now - ctx['t0'],
                              detail=f"delay={now - ctx['t_open']:.2f}s;{ctx.get('pinfo', '')}")
        self.wait_ctx = None
        detail = f"size={req['size']};goal=({req['gx']:.2f};{req['gy']:.2f})"
        if req['kind'] == 'approach':
            # driving closer to a frontier that looks unreachable from here: the target's own
            # assessment says 'geometric' until the map fills in, so check_preempt ignores
            # it for goal_kind 'approach' (the stall rule still applies)
            self.approached.append((req['fx'], req['fy']))
            self.goal_kind = 'approach'
            detail += f";rejected={req['reason']}"
        self.log_decision('dispatch', req['kind'], req['fx'], req['fy'], req['dist'], 0.0,
                          req['score'], detail)
        self.send_goal(req['gx'], req['gy'], req['rx'], req['ry'])

    def approach_point(self, robot_xy, fx, fy):
        """Where to drive to look at a rejected frontier from close up (FA only), or None: off,
        already approached (1.5 m), or no reachable point that is nearer and can see it."""
        if self.approach_dist <= 0.0:
            return None
        if any(math.hypot(fx - x, fy - y) < 1.5 for x, y in self.approached):
            return None
        return self.fa.approach_goal(robot_xy, (fx, fy), max_dist=self.approach_dist)

    def request_plan(self, req):
        """Ask Nav2's planner for a path from the robot to the goal point (FA only). The goal is
        sent from plan_result_cb if a path exists."""
        goal = ComputePathToPose.Goal()
        goal.goal.header.frame_id = self.map_frame
        goal.goal.header.stamp = self.get_clock().now().to_msg()
        goal.goal.pose.position.x = req['gx']
        goal.goal.pose.position.y = req['gy']
        goal.goal.pose.orientation.w = 1.0
        goal.use_start = False                      # plan from the robot's current pose
        self.plan_pending = req
        self.plan_client.send_goal_async(goal).add_done_callback(
            lambda fut, r=req: self.plan_response_cb(fut, r))

    def plan_response_cb(self, future, req):
        if self.plan_pending is not req:            # timed out meanwhile
            return
        handle = future.result()
        if handle is None or not handle.accepted:
            self.plan_pending = None
            self.dispatch(req)                      # planner busy / not ready: no check
            return
        handle.get_result_async().add_done_callback(
            lambda fut, r=req: self.plan_result_cb(fut, r))

    def plan_result_cb(self, future, req):
        if self.plan_pending is not req:
            return
        self.plan_pending = None
        res = future.result()
        if res.status == GoalStatus.STATUS_SUCCEEDED and len(res.result.path.poses) > 0:
            self.dispatch(req)
            return
        if self.override_refusal(req):
            self.dispatch(req)
            return
        # Nav2 cannot plan there on its own costmap: sending the goal would only stall
        self.wait_ctx = None            # v4: stop the per-scan open check for this target
        fx, fy = req['fx'], req['fy']
        entry = next((e for e in self.plan_rejects if math.hypot(fx - e[0], fy - e[1]) < 1.5),
                     None)
        if entry is None:
            entry = [fx, fy, 0]
            self.plan_rejects.append(entry)
        entry[2] += 1
        counted = entry[2] >= self.plan_reject_limit
        self.dump_refusal(req, res.status)
        self.log_decision('reject', 'no_nav2_path', fx, fy, req['dist'],
                          detail=f"n={entry[2]};robot=({req['rx']:.2f};{req['ry']:.2f});"
                                 f"goal=({req['gx']:.2f};{req['gy']:.2f})")
        self.get_logger().warn(f'Nav2 planner finds no path to ({req["gx"]:.2f}, '
                               f'{req["gy"]:.2f}) (status {res.status}, refusal {entry[2]}); '
                               'excluding the frontier for now'
                               + (' and counting a failure.' if counted else '.'))
        self.target_frontier = (fx, fy)
        self.record_failure(count=counted)
        if counted:
            self.plan_rejects.remove(entry)
        self.note_refusal(req['rx'], req['ry'], req['gx'], req['gy'])

    def override_refusal(self, req):
        """True if the planner has refused fa_plan_override goals from this spot recently: then
        the check itself is unreliable here and the goal is sent anyway."""
        if self.plan_override <= 0:
            return False
        now, rx, ry = self.now_sec(), req['rx'], req['ry']
        n = sum(1 for e in self.start_refusals
                if now - e[0] < 120.0 and math.hypot(e[1] - rx, e[2] - ry) < 0.5)
        if n < self.plan_override:
            return False
        self.start_refusals = []
        self.log_decision('plan_check', 'override', req['fx'], req['fy'], req['dist'],
                          detail=f"{n} refusals here;robot=({rx:.2f};{ry:.2f})")
        self.get_logger().warn(f'Nav2 planner refused {n} goals from ({rx:.2f}, {ry:.2f}); '
                               'sending the goal anyway.')
        return True

    def note_refusal(self, rx, ry, gx, gy):
        """Nav2 refused (or aborted at once) a goal from (rx, ry). If it has refused several
        different goals from this spot, the problem is the start, not the goals: the robot is
        boxed in on Nav2's costmap (stale marks of a person / door / wall it is pressed
        against). Clear the costmaps and drive straight to the roomiest spot nearby."""
        now = self.now_sec()
        self.start_refusals = [e for e in self.start_refusals if now - e[0] < 120.0
                               and math.hypot(e[1] - rx, e[2] - ry) < 0.5]
        self.start_refusals.append((now, rx, ry, gx, gy))
        goals = []
        for e in self.start_refusals:
            if all(math.hypot(e[3] - g[0], e[4] - g[1]) > 1.0 for g in goals):
                goals.append((e[3], e[4]))
        if self.stuck_refusals <= 0 or len(goals) < self.stuck_refusals:
            return False
        self.start_refusals = []
        for cl in self.clear_clients:
            if cl.service_is_ready():
                cl.call_async(ClearEntireCostmap.Request())
        p = self.fa.escape_point((rx, ry)) if self.fa.frame is not None else None
        yaw = self.get_robot_yaw()
        self.motion_queue = []
        if p is None or yaw is None:
            self.log_decision('stuck', 'backup', rx, ry, detail=f'{len(goals)} goals refused')
            self.get_logger().warn(f'Nav2 refuses {len(goals)} different goals from '
                                   f'({rx:.2f}, {ry:.2f}); clearing costmaps and backing up.')
            self.start_motion('recovery', self.recovery_speed, 0.0, self.recovery_duration)
            return True
        ex, ey = p
        d = math.hypot(ex - rx, ey - ry)
        turn = math.atan2(ey - ry, ex - rx) - yaw
        turn = math.atan2(math.sin(turn), math.cos(turn))
        self.log_decision('stuck', 'escape', ex, ey, d,
                          detail=f'{len(goals)} goals refused;robot=({rx:.2f};{ry:.2f})')
        self.get_logger().warn(f'Nav2 refuses {len(goals)} different goals from ({rx:.2f}, '
                               f'{ry:.2f}); clearing costmaps and driving out to ({ex:.2f}, '
                               f'{ey:.2f}).')
        self.motion_queue = [('escape_drive', 0.1, 0.0, d / 0.1)]
        self.start_motion('escape_turn', 0.0, math.copysign(0.5, turn), abs(turn) / 0.5)
        return True

    def no_wait_reason(self, info_a):
        """v4: why a blocked target is not waited for (None = wait for it): fa_wait off, its
        passage's waiting budget is spent, or the expected wait is above fa_max_wait.
        (Unconfirmed passages never get here: FailureAware.assess judges those targets on the
        map alone.)"""
        kind = info_a['kind']
        if kind == 'given_up' and info_a.get('passages'):
            return 'no_wait' if not self.fa_wait else 'budget'
        if kind not in ('blocked_passage', 'blocked_obstacle'):
            return None
        if not self.fa_wait:
            return 'no_wait'
        if kind == 'blocked_passage' and info_a.get('wait_raw', 0.0) > self.max_wait:
            return 'wait_too_long'
        return None

    def exclude_blocked(self, x, y, passages, reason, dist=float('nan'), size=0):
        """v4: leave a blocked target for blacklist_clear_period s (not a failure)."""
        self.blocked_excl.append((x, y, self.now_sec(), list(passages), reason))
        self.log_reject(x, y, reason, dist, size)

    @staticmethod
    def passage_info(passages, frame):
        out = []
        for p in passages[:3]:
            cx, cy = p.centroid(frame)
            out.append(f'pid={p.id};passage=({cx:.2f};{cy:.2f});status={p.status}')
        return '|'.join(out)

    def final_wait_step(self, rx, ry):
        """v4 stopping rule: only blocked (not waitable) targets remain and nothing is open.
        Each confirmed passage behind them gets one final wait of min(2 x its learned mean
        blocked time, fa_final_wait_cap) at a waiting spot that sees it; afterwards targets
        behind it count as unreachable, so the run completes. fa_wait off: no final waits.
        Returns True while a final wait is in progress."""
        now = self.now_sec()
        live = {id(p) for p in self.fa.passages}
        if self.fw is not None and (id(self.fw['p']) not in live or not self.fw['p'].blocked):
            self.fw = None              # passage gone / open: normal selection takes over
        if self.fw is None:
            cands = []
            for e in self.blocked_excl:
                for p in e[3]:
                    if id(p) in live and not p.final_done and p.blocked:
                        if not self.fa_wait or not self.fa.final_wait_ok(p):
                            p.final_done = True       # nothing to wait for
                            self.log_decision('final_wait', 'skip', e[0], e[1],
                                              detail=f'pid={p.id};fa_wait={self.fa_wait};'
                                                     f'status={p.status}')
                        else:
                            cands.append((e, p))
            if not cands:
                return False
            e, p = min(cands, key=lambda c: math.hypot(c[0][0] - rx, c[0][1] - ry))
            dur = min(2.0 * p.mean_blocked(), self.final_wait_cap)
            self.fw = dict(p=p, target=(e[0], e[1]), dur=dur, t0=None, tries=0)
            self.log_decision('final_wait', 'start', e[0], e[1], wait=dur,
                              detail=self.passage_info([p], self.fa.frame))
        fw = self.fw
        p = fw['p']
        fx, fy = fw['target']
        if fw['t0'] is None:
            spot = self.fa.wait_spot((rx, ry), p, max_dist=self.wait_spot_dist)
            if spot is None or fw['tries'] >= 2:
                p.final_done = True
                self.log_decision('final_wait', 'no_spot', fx, fy,
                                  detail=self.passage_info([p], self.fa.frame))
                self.fw = None
                return True
            sx, sy = spot
            if math.hypot(sx - rx, sy - ry) > self.stage_distance:
                fw['tries'] += 1
                self.target_frontier = None
                self.goal_kind = 'staging'
                self.stage_target = None
                self.log_decision('final_wait', 'stage', sx, sy, math.hypot(sx - rx, sy - ry),
                                  detail=f'target=({fx:.2f};{fy:.2f});'
                                         + self.passage_info([p], self.fa.frame))
                self.send_goal(sx, sy, rx, ry)
                return True
            fw['t0'] = now
            self.wait_ctx = dict(target=(fx, fy), kind='final', t0=now, size=0,
                                 pinfo=self.passage_info([p], self.fa.frame))
            self.log_decision('final_wait', 'wait', fx, fy, math.hypot(fx - rx, fy - ry),
                              fw['dur'], detail=self.passage_info([p], self.fa.frame))
        if now - fw['t0'] < fw['dur']:
            self.get_logger().info(f'Final wait at passage {p.id} for ({fx:.2f}, {fy:.2f}).',
                                   throttle_duration_sec=10.0)
            return True
        p.final_done = True
        self.log_decision('final_wait', 'done', fx, fy, detail=f'{now - fw["t0"]:.0f}s')
        self.fw = None
        self.wait_ctx = None
        return True

    def wait_for_blocked(self, fx, fy, rx, ry, info_a, score, size=0):
        """The best target is blocked for now: go next to it and wait for the way to clear.
        v4: for a passage, the waiting spot must see the passage and be within
        fa_wait_spot_dist of it (FailureAware.wait_spot); none -> exclude the target."""
        ps = info_a.get('passages') or []
        wait = info_a['wait']
        pinfo = ''
        if ps:
            p0 = min(ps, key=lambda p: p.mean_wait())
            pinfo = self.passage_info([p0], self.fa.frame)
            spot = self.fa.wait_spot((rx, ry), p0, max_dist=self.wait_spot_dist)
            if spot is None:
                self.waiting_for = None
                self.wait_ctx = None
                self.exclude_blocked(fx, fy, ps, 'no_wait_spot', math.hypot(fx - rx, fy - ry),
                                     size)
                return
            sx, sy = spot
        else:
            sx, sy = self.staging_point((rx, ry), (fx, fy))
        if math.hypot(sx - rx, sy - ry) > self.stage_distance:
            self.target_frontier = None
            self.goal_kind = 'staging'
            self.stage_target = (fx, fy)
            self.wait_ctx = None
            self.get_logger().info(
                f'Target ({fx:.2f}, {fy:.2f}) is {info_a["kind"].replace("_", " ")}; moving to '
                f'wait near it at ({sx:.2f}, {sy:.2f}), expected wait {wait:.0f} s.')
            self.log_decision('stage', info_a['kind'], sx, sy, math.hypot(sx - rx, sy - ry),
                              wait, score, f'target=({fx:.2f};{fy:.2f})'
                              + (';' + pinfo if pinfo else ''))
            self.send_goal(sx, sy, rx, ry)
            return
        for p in ps:
            p.wait_spent += float(self.get_parameter('replan_period').value)
        now = self.now_sec()
        if self.waiting_for != (round(fx, 1), round(fy, 1)):
            self.waiting_for = (round(fx, 1), round(fy, 1))
            self.wait_t0 = now
            self.log_decision('wait', info_a['kind'], fx, fy, math.hypot(fx - rx, fy - ry),
                              wait, score, pinfo)
            self.wait_ctx = dict(target=(fx, fy), kind=info_a['kind'], t0=now, size=size,
                                 score=score, pinfo=pinfo)
        waited = now - self.wait_t0
        budget = (max(20.0, 2.0 * wait) if info_a['kind'] == 'blocked_obstacle'
                  else float(self.get_parameter('fa_max_total_wait').value))
        if waited > budget:
            # e.g. a person who is waiting for the robot while the robot waits for them:
            # give the target up for a while and back away
            self.get_logger().warn(f'Waited {waited:.0f} s for ({fx:.2f}, {fy:.2f}); '
                                   'excluding it for now and backing off.')
            self.log_decision('give_up_wait', info_a['kind'], fx, fy, detail=f'{waited:.0f}s')
            self.target_frontier = (fx, fy)
            if ps:
                self.blocked_excl.append((fx, fy, now, list(ps), 'give_up_wait'))
            else:
                self.record_failure(count=False)  # a blocked way is not evidence of unreachability
            self.waiting_for = None
            self.wait_ctx = None
            self.start_motion('recovery', self.recovery_speed, 0.0, self.recovery_duration)
            return
        self.get_logger().info(
            f'Waiting for the way to ({fx:.2f}, {fy:.2f}) to clear '
            f'({info_a["kind"].replace("_", " ")}, expected {wait:.0f} s, '
            f'P(open on arrival) {info_a["p_open"]:.2f}).', throttle_duration_sec=5.0)

    def log_reject(self, x, y, kind, dist, size):
        key = (round(x * 2) / 2, round(y * 2) / 2, kind)      # 0.5 m bins
        if key not in self.logged_rejects:
            self.logged_rejects.add(key)
            self.log_decision('reject', kind, x, y, dist, detail=f'size={size}')

    def tried(self, x, y, radius=1.5):
        """Has a goal ever been sent to (failed at, reached) or a final check made near (x, y)?"""
        pts = [(e[0], e[1]) for e in self.fail_counts + self.reach_counts] + self.checked
        return any(math.hypot(x - px, y - py) < radius for px, py in pts)

    def final_check(self, candidates, rx, ry):
        """Before finishing: a frontier judged unreachable without ever being tried may sit behind
        a door that has been closed since the start (never seen open, so it looks like wall).
        Go next to each such frontier once and wait final_check_wait seconds; if the way opens,
        the normal selection takes over. Returns True while a check is in progress."""
        now = self.now_sec()
        if self.check_last is not None:
            self.check_spent += now - self.check_last      # includes driving to the spot
        self.check_last = now
        if self.check_spent >= self.final_check_budget:
            if self.check_target is not None:
                self.log_decision('final_check', 'budget', *self.check_target,
                                  detail=f'{self.check_spent:.0f}s spent')
            self.check_target, self.check_last = None, None
            return False
        min_cells = self.final_check_min_len / self.map_msg.info.resolution
        # given_up = FA stopped waiting for that passage (its waiting budget is spent), possibly
        # while misjudging the door: worth one last look even if a goal was sent there before
        def done(x, y):
            return any(math.hypot(x - px, y - py) < 1.5 for px, py in self.checked)
        # v4: given_up targets had their final wait (final_wait_step) and are not checked again
        todo = [(x, y) for x, y, size, kind in candidates
                if kind in ('geometric', 'no_safe_goal') and size >= min_cells
                and not done(x, y) and not self.tried(x, y)]
        if not todo:
            self.check_target, self.check_last = None, None
            return False
        # frontier points shift a little on every map update: same target if within 1.5 m
        if self.check_target is None or not any(
                math.hypot(x - self.check_target[0], y - self.check_target[1]) < 1.5
                for x, y in todo):
            self.check_target = min(todo, key=lambda p: math.hypot(p[0] - rx, p[1] - ry))
            self.check_t0, self.check_tries = None, 0
            # each target gets an equal share of what is left, so one target (a long drive, or
            # a SLAM artefact beyond an outer wall) cannot use the whole budget
            self.check_share_end = self.check_spent + \
                (self.final_check_budget - self.check_spent) / len(todo)
            self.log_decision('final_check', 'target', *self.check_target,
                              detail=f'share={self.check_share_end - self.check_spent:.0f}s;'
                                     f'targets={len(todo)}')
        fx, fy = self.check_target
        if self.check_spent >= self.check_share_end:
            self.log_decision('final_check', 'share', fx, fy,
                              detail=f'{self.check_spent:.0f}s spent')
            self.checked.append((fx, fy))
            self.check_target = None
            return True
        sx, sy = self.staging_point((rx, ry), (fx, fy))
        if math.hypot(sx - rx, sy - ry) > self.stage_distance and self.check_tries < 2:
            self.check_tries += 1
            self.target_frontier = None
            self.goal_kind = 'staging'
            self.stage_target = None        # final checks have their own retry limit
            self.get_logger().info(f'Final check: moving next to untried frontier ({fx:.2f}, '
                                   f'{fy:.2f}) at ({sx:.2f}, {sy:.2f}).')
            self.log_decision('final_check', 'stage', sx, sy, math.hypot(sx - rx, sy - ry),
                              detail=f'target=({fx:.2f};{fy:.2f})')
            self.send_goal(sx, sy, rx, ry)
            return True
        if self.check_t0 is None:
            self.check_t0 = now
            self.log_decision('final_check', 'wait', fx, fy, math.hypot(fx - rx, fy - ry),
                              self.final_check_wait)
        if now - self.check_t0 < self.final_check_wait and self.check_spent < self.check_share_end:
            self.get_logger().info(f'Final check: waiting at untried frontier ({fx:.2f}, '
                                   f'{fy:.2f}).', throttle_duration_sec=10.0)
            return True
        self.log_decision('final_check', 'done', fx, fy, detail=f'{now - self.check_t0:.0f}s')
        self.checked.append((fx, fy))
        self.check_target = None
        return True

    def staging_point(self, robot_xy, goal_xy):
        """Nearest point the robot can reach now (live view) to a blocked target."""
        fa = self.fa
        trav, lab = fa._traversable('live')
        s = fa._start_label(lab, trav, robot_xy)
        if s == 0:
            return robot_xy
        rows, cols = np.nonzero(lab == s)
        gr, gc = fa.frame.cell(*goal_xy)
        k = int(np.argmin((rows - gr) ** 2 + (cols - gc) ** 2))
        return fa.frame.world(rows[k], cols[k])

    # ------------------------------------------------------------- goal handling
    def send_goal(self, x, y, rx, ry):
        if not self.nav_client.server_is_ready():
            self.get_logger().info('Nav2 navigate_to_pose not available yet.',
                                   throttle_duration_sec=5.0)
            self.retry_after = self.now_sec() + 1.0
            return
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = self.map_frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = x
        ps.pose.position.y = y
        yaw = math.atan2(y - ry, x - rx)
        ps.pose.orientation.z = math.sin(yaw / 2.0)
        ps.pose.orientation.w = math.cos(yaw / 2.0)
        goal.pose = ps

        self.current_goal = (x, y)
        self.goal_start = (rx, ry)
        self.goal_dist = math.hypot(x - rx, y - ry)
        self.goal_active = True
        fut = self.nav_client.send_goal_async(goal)
        fut.add_done_callback(self.goal_response_cb)

    def goal_response_cb(self, future):
        handle = future.result()
        if handle is None or not handle.accepted:
            # Usually Nav2 not ready yet: retry instead of excluding the frontier.
            self.goal_active = False
            self.rejections += 1
            if self.rejections >= 3:
                self.get_logger().warn('Goal rejected by Nav2 3 times; excluding this frontier.')
                self.record_failure()
                self.rejections = 0
            else:
                self.get_logger().info('Nav2 did not accept the goal; retrying shortly.')
            self.retry_after = self.now_sec() + 2.0
            return
        self.rejections = 0
        self.has_explored = True
        self.goal_handle = handle
        self.cancel_sent = False
        self.track = []
        self.blocked_since = None
        self.preempted = None
        self.goal_deadline = (self.now_sec() + self.goal_timeout_base
                              + self.goal_timeout_per_m * self.goal_dist)
        x, y = self.current_goal
        if self.goal_kind == 'frontier':
            self.get_logger().info(f'Exploring frontier at ({x:.2f}, {y:.2f})')
        handle.get_result_async().add_done_callback(self.goal_result_cb)

    def goal_result_cb(self, future):
        status = future.result().status
        if self.preempted is not None and self.preempted != 'stalled':
            # we cancelled it ourselves because the way was blocked: not a navigation failure
            self.get_logger().info(f'Goal pre-empted ({self.preempted}); re-evaluating.')
            if self.failure_aware and self.preempted == 'blocked_obstacle' \
                    and self.target_frontier is not None:
                # a person who stops for the robot while the robot stops for them: after 3
                # cancels in a row on one region, leave it for a while (not a failure)
                fx, fy = self.target_frontier
                entry = next((e for e in self.obstacle_cancels
                              if math.hypot(fx - e[0], fy - e[1]) < 1.5), None)
                if entry is None:
                    entry = [fx, fy, 0]
                    self.obstacle_cancels.append(entry)
                entry[2] += 1
                if entry[2] >= 3:
                    self.get_logger().warn(f'Stalled next to a moving obstacle 3 times on the way '
                                           f'to ({fx:.2f}, {fy:.2f}); excluding it for now.')
                    self.log_decision('give_up_obstacle', 'blocked_obstacle', fx, fy,
                                      detail=f'{entry[2]} cancels')
                    self.record_failure(count=False)
                    self.obstacle_cancels.remove(entry)
                    self.start_motion('recovery', self.recovery_speed, 0.0,
                                      self.recovery_duration)
            self.preempted = None
        elif self.goal_kind == 'staging':
            # reaching (or failing to reach) a waiting spot is not a frontier outcome
            self.get_logger().info(f'Staging goal ended (status {status}); re-evaluating.')
            self.goal_kind = 'frontier'
            if self.failure_aware and status != GoalStatus.STATUS_SUCCEEDED \
                    and self.stage_target is not None:
                # a waiting spot Nav2 cannot reach: without a limit FA re-stages there forever
                tx, ty = self.stage_target
                entry = next((e for e in self.stage_fails
                              if math.hypot(tx - e[0], ty - e[1]) < 1.5), None)
                if entry is None:
                    entry = [tx, ty, 0]
                    self.stage_fails.append(entry)
                entry[2] += 1
                if entry[2] >= self.stage_fail_limit:
                    self.get_logger().warn(f'Waiting spot for ({tx:.2f}, {ty:.2f}) failed '
                                           f'{entry[2]} times; excluding the target for now.')
                    self.log_decision('give_up_stage', '', tx, ty, detail=f'{entry[2]} fails')
                    self.target_frontier = (tx, ty)
                    self.record_failure(count=False)
                    self.target_frontier = None
                    self.stage_fails.remove(entry)
        elif status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info('Reached frontier. Re-evaluating.')
            self.log_decision('reached', '', *self.current_goal)
            if self.failure_aware and self.target_frontier is not None:
                self.reach_count(*self.target_frontier, add=True)
                tx, ty = self.target_frontier
                self.obstacle_cancels = [e for e in self.obstacle_cancels
                                         if math.hypot(tx - e[0], ty - e[1]) >= 1.5]
                self.plan_rejects = [e for e in self.plan_rejects
                                     if math.hypot(tx - e[0], ty - e[1]) >= 1.5]
        else:
            cause = self.classify_current_failure()
            if self.dump_failures and self.current_goal is not None:
                robot = self.get_robot_xy(quiet=True)
                start = self.goal_start or robot or (math.nan, math.nan)
                tf_ = self.target_frontier or self.current_goal
                self.dump_refusal(
                    dict(rx=start[0], ry=start[1], gx=self.current_goal[0],
                         gy=self.current_goal[1], fx=tf_[0], fy=tf_[1]), status, prefix='f',
                    extra=dict(robot_now=list(robot) if robot else [math.nan, math.nan],
                               cause=cause))
            if self.failure_aware and cause != 'controller':
                # the cause is in the map or the scan: the assessment will keep the target
                # out (geometric) or price in the wait (dynamic); no timer-based exclusion
                self.get_logger().warn(f'Goal status {status}; failure classified as {cause}; '
                                       'backing out.')
            else:
                # controller failure (or baseline mode): exclude the region for a while and
                # reverse briefly so the next goal starts with room to manoeuvre
                self.get_logger().warn(f'Goal status {status}; failure classified as {cause}; '
                                       'blacklisting and backing out.')
                self.record_failure()
            self.start_motion('recovery', self.recovery_speed, 0.0, self.recovery_duration)
        if self.failure_aware and status == GoalStatus.STATUS_ABORTED \
                and self.current_goal is not None:
            robot = self.get_robot_xy(quiet=True)
            if robot is not None and self.goal_start is not None and \
                    math.hypot(robot[0] - self.goal_start[0], robot[1] - self.goal_start[1]) < 0.2:
                self.note_refusal(robot[0], robot[1], *self.current_goal)
        self.goal_handle = None
        self.goal_deadline = None
        self.goal_active = False

    def check_preempt(self, window=5.0, min_move=0.2, persist=3.0, stall_window=20.0,
                      stall_move=0.3, person_radius=1.5):
        """While driving, re-assess the target every cycle.

        * If the way has become blocked (person, closed door, now unreachable) and the robot has
          stalled, cancel the goal at once; the selection then decides to wait or move on.
        * If the robot has moved less than stall_move metres in stall_window seconds for any
          reason, cancel and treat it as a failed goal, instead of waiting for the goal timer
          (which can be a minute while Nav2 keeps retrying its recoveries). If a confirmed
          moving obstacle is within person_radius of the robot, the stall is blamed on it:
          pre-empt as blocked_obstacle (no failure counted; the selection waits or replans)."""
        now = self.now_sec()
        robot = self.get_robot_xy(quiet=True)
        target = self.target_frontier
        if robot is None or target is None or self.fa.frame is None:
            return False
        self.track = [(t, x, y) for t, x, y in self.track if now - t <= stall_window] + \
            [(now, *robot)]
        recent = [(t, x, y) for t, x, y in self.track if now - t <= window]
        t0, x0, y0 = recent[0]
        stalled = now - t0 >= window * 0.8 and math.hypot(robot[0] - x0, robot[1] - y0) < min_move
        T0, X0, Y0 = self.track[0]
        stalled_long = now - T0 >= stall_window * 0.9 and \
            max(math.hypot(x - X0, y - Y0) for _, x, y in self.track) < stall_move
        kind = self.fa.assess(robot, target)['kind']
        if kind == 'open':
            self.blocked_since = None
        elif self.blocked_since is None:
            self.blocked_since = now
        reason = None
        if self.goal_kind == 'approach':
            kind = 'open'           # the target looks unreachable until seen from close up
            self.blocked_since = None
        if kind != 'open' and now - self.blocked_since >= persist and \
                (stalled or kind == 'geometric'):
            reason = kind
        elif stalled_long:
            near = any(math.hypot(tr.x[0] - robot[0], tr.x[1] - robot[1]) < person_radius
                       for tr in self.fa.tracker.confirmed())
            reason = 'blocked_obstacle' if near else 'stalled'
        if reason is None:
            return False
        self.get_logger().info(f'Way to ({target[0]:.2f}, {target[1]:.2f}): '
                               f'{reason.replace("_", " ")}; pre-empting the goal.')
        self.log_decision('preempt', reason, target[0], target[1],
                          detail=self.pose_detail(robot))
        self.preempted = reason
        self.cancel_sent = True
        self.goal_handle.cancel_goal_async()
        return True

    def classify_current_failure(self):
        target = self.target_frontier or self.current_goal
        robot = self.get_robot_xy(quiet=True)
        cause = 'unknown'
        if self.fa is not None and target is not None and robot is not None \
                and self.fa.frame is not None:
            try:
                cause = self.fa.classify_failure(robot, target)
            except Exception as e:          # never let the logging path stop exploration
                self.get_logger().warn(f'Failure classification error: {e}')
        if target is not None:
            self.log_decision('failure', cause, target[0], target[1],
                              detail=self.pose_detail(robot))
        return cause

    def check_goal_timeout(self):
        if self.goal_handle is None or self.cancel_sent or self.goal_deadline is None:
            return
        if self.failure_aware and self.goal_kind in ('frontier', 'approach') \
                and self.check_preempt():
            return
        if self.now_sec() > self.goal_deadline:
            limit = self.goal_timeout_base + self.goal_timeout_per_m * self.goal_dist
            self.get_logger().warn(f'Goal timed out after {limit:.0f} s; cancelling.')
            self.cancel_sent = True
            self.goal_handle.cancel_goal_async()

    def reach_count(self, x, y, add=False, radius=1.5):
        """How often the frontier region (radius m) around (x, y) has been reached."""
        for entry in self.reach_counts:
            if math.hypot(x - entry[0], y - entry[1]) < radius:
                if add:
                    entry[2] += 1
                return entry[2]
        if add:
            self.reach_counts.append([x, y, 1])
            return 1
        return 0

    def record_failure(self, count=True):
        """Exclude the target region for blacklist_clear_period seconds, and (if count is set)
        treat it as unreachable once it has failed max_region_failures times."""
        target = self.target_frontier if self.target_frontier is not None else self.current_goal
        if target is None:
            return
        x, y = target
        now = self.now_sec()
        self.blacklist.append((x, y, now))
        if not count:
            return
        count = 1
        # in failure-aware mode, failures within 1.5 m count as the same spot: frontier points
        # shift a little between attempts, and four near-identical targets are one problem
        radius = max(self.blacklist_radius, 1.5) if self.failure_aware else self.blacklist_radius
        for entry in self.fail_counts:
            if math.hypot(x - entry[0], y - entry[1]) < radius:
                entry[2] += 1
                count = entry[2]
                break
        else:
            self.fail_counts.append([x, y, 1])
        if count >= self.max_region_failures and self.blacklist_radius > 0.0:
            self.permanent.append((x, y))
            self.get_logger().warn(
                f'Frontier region near ({x:.2f}, {y:.2f}) failed {count} times; '
                'treating it as unreachable.')

    def publish_markers(self, candidates, best):
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        colours = {'open': (1.0, 0.6, 0.0), 'blocked_passage': (0.9, 0.1, 0.1),
                   'blocked_obstacle': (0.9, 0.1, 0.6), 'geometric': (0.5, 0.5, 0.5),
                   'given_up': (0.3, 0.3, 0.3), 'no_safe_goal': (0.3, 0.3, 0.6)}
        for i, (x, y, size, kind) in enumerate(candidates):
            m = Marker()
            m.header.frame_id = self.map_frame
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'frontiers'
            m.id = i + 1
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position = Point(x=x, y=y, z=0.1)
            m.pose.orientation.w = 1.0
            s = min(0.15 + 0.01 * size, 0.6)
            m.scale.x = m.scale.y = m.scale.z = s
            is_best = best is not None and abs(x - best[0]) < 1e-6 and abs(y - best[1]) < 1e-6
            r, g, b = (0.0, 1.0, 0.0) if is_best else colours.get(kind, (1.0, 0.6, 0.0))
            m.color.r, m.color.g, m.color.b = r, g, b
            m.color.a = 0.9
            ma.markers.append(m)
        self.marker_pub.publish(ma)


def explorer_mode_of(args=None):
    """The explorer_mode parameter given to this process (params file / -p), read with a short-
    lived probe node before the explorer itself is built."""
    probe = rclpy.create_node('explorer', allow_undeclared_parameters=True,
                              automatically_declare_parameters_from_overrides=True)
    try:
        p = probe.get_parameter('explorer_mode') if probe.has_parameter('explorer_mode') \
            else None
        return str(p.value) if p is not None else 'weighted'
    finally:
        probe.destroy_node()


def main(args=None):
    rclpy.init(args=args)
    if explorer_mode_of() == 'deferred':
        from autonomous_exploration.deferred_node import DeferredExplorer
        node = DeferredExplorer()
    else:
        node = RoverExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.cmd_pub.publish(Twist())   # never leave the robot moving
            if node.dlog:
                node.dlog.close()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
