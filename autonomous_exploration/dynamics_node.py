#!/usr/bin/env python3
"""
Moves the dynamic parts of a test world: people / forklifts and doors.

    ros2 run autonomous_exploration dynamics --ros-args \
        -p scenario:=<path>/scenarios/doors.yaml -p seed:=3 -p use_sim_time:=true

Normally started by explore.launch.py with dynamic:=true.

At start-up it spawns every obstacle and door from the scenario file as a kinematic box
(the lidar sees it, physics does not push it around), then moves them at `rate` Hz in
simulated time through Gazebo's /set_entity_state service. The world file must load
libgazebo_ros_state.so (all worlds made by tools/generate_worlds.py do).

The robot's position is taken from /odom plus the spawn pose (robot_x, robot_y, robot_yaw),
so obstacles can wait for the robot instead of driving into it.

If log_dir is set it writes the ground truth used later in the analysis:
  dynamics_events.csv  t, entity, event           (door opened/closed, obstacle waiting, ...)
  dynamics_poses.csv   t, entity, x, y, z, state  (every 0.5 s)
The explorer never sees any of this; it has to work it out from its sensors.
"""
import math
from pathlib import Path

import rclpy
import yaml
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist
from nav_msgs.msg import Odometry
from gazebo_msgs.srv import SpawnEntity, SetEntityState, GetEntityState
from gazebo_msgs.msg import EntityState

from autonomous_exploration.dynamics_model import Mover, Door

SHIRTS = ['Gazebo/Orange', 'Gazebo/Blue', 'Gazebo/Green', 'Gazebo/Red', 'Gazebo/Purple']


def _mat(name):
    return (f'<material><script><uri>file://media/materials/scripts/gazebo.material</uri>'
            f'<name>{name}</name></script></material>')


def _box(sx, sy, sz):
    return f'<geometry><box><size>{sx} {sy} {sz}</size></box></geometry>'


def _visual(name, x, y, z, geometry, material):
    return f'<visual name="{name}"><pose>{x} {y} {z} 0 0 0</pose>{geometry}{_mat(material)}</visual>'


def entity_sdf(kind, name, size, index=0):
    """Kinematic model: one box collision (what the lidar sees) plus visuals that look the part."""
    sx, sy, sz = size
    collision = (f'<collision name="c"><pose>0 0 {sz / 2} 0 0 0</pose>{_box(sx, sy, sz)}'
                 '<surface><friction><ode><mu>0.1</mu><mu2>0.1</mu2></ode></friction></surface>'
                 '</collision>')
    if kind == 'person':
        r = min(sx, sy) / 2 - 0.03
        visuals = (_visual('legs', 0, 0, 0.42, f'<geometry><cylinder><radius>{r * 0.8}</radius>'
                           f'<length>0.84</length></cylinder></geometry>', 'Gazebo/DarkGrey')
                   + _visual('torso', 0, 0, 1.12, f'<geometry><cylinder><radius>{r}</radius>'
                             f'<length>0.56</length></cylinder></geometry>',
                             SHIRTS[index % len(SHIRTS)])
                   + _visual('head', 0, 0, sz - 0.12, '<geometry><sphere><radius>0.11</radius>'
                             '</sphere></geometry>', 'Gazebo/Wood'))
    elif kind == 'forklift':
        visuals = (_visual('body', -sx * 0.1, 0, 0.32, _box(sx * 0.75, sy, 0.5), 'Gazebo/Yellow')
                   + _visual('seat', -sx * 0.2, 0, 0.7, _box(0.3, 0.35, 0.25), 'Gazebo/Black')
                   + _visual('guard', -sx * 0.15, 0, sz - 0.03, _box(sx * 0.55, sy, 0.05),
                             'Gazebo/DarkGrey')
                   + _visual('mast', sx * 0.32, 0, sz / 2, _box(0.08, sy * 0.85, sz),
                             'Gazebo/DarkGrey')
                   + _visual('forks', sx * 0.42, 0, 0.1, _box(0.12, sy * 0.7, 0.06),
                             'Gazebo/DarkGrey')
                   + _visual('wheels', 0, 0, 0.1, _box(sx * 0.9, sy + 0.02, 0.2), 'Gazebo/Black'))
    elif kind == 'roller':
        visuals = _visual('panel', 0, 0, sz / 2, _box(sx, sy, sz), 'Gazebo/Grey')
    else:   # sliding door
        visuals = (_visual('panel', 0, 0, sz / 2, _box(sx, sy, sz), 'Gazebo/Wood')
                   + _visual('handle', sx * 0.4, 0, 1.0, _box(0.04, sy + 0.04, 0.15),
                             'Gazebo/DarkGrey'))
    return f"""<?xml version="1.0"?>
<sdf version="1.6"><model name="{name}"><static>false</static>
  <link name="body"><gravity>false</gravity><kinematic>true</kinematic>
    <inertial><mass>20</mass></inertial>{collision}{visuals}
  </link></model></sdf>"""


def yaw_quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


class Dynamics(Node):
    def __init__(self):
        super().__init__('dynamics')
        self.declare_parameter('scenario', '')
        self.declare_parameter('seed', 0)
        self.declare_parameter('rate', 20.0)
        self.declare_parameter('stop_radius', 0.8)
        self.declare_parameter('robot_x', 0.0)
        self.declare_parameter('robot_y', 0.0)
        self.declare_parameter('robot_yaw', 0.0)
        self.declare_parameter('log_dir', '')
        self.declare_parameter('doors', True)
        self.declare_parameter('obstacles', True)
        self.declare_parameter('robot_entity', 'rover')

        path = self.get_parameter('scenario').value
        if not path:
            raise RuntimeError('parameter "scenario" is required')
        with open(path) as f:
            sc = yaml.safe_load(f)
        seed = int(self.get_parameter('seed').value)
        stop = float(self.get_parameter('stop_radius').value)
        self.spawn_xy = (float(self.get_parameter('robot_x').value),
                         float(self.get_parameter('robot_y').value),
                         float(self.get_parameter('robot_yaw').value))

        self.entities = []      # (kind, model, index)
        if self.get_parameter('obstacles').value:
            for i, o in enumerate(sc.get('obstacles', [])):
                m = Mover(o, sc['graphs'][o['graph']], seed, stop)
                kind = 'forklift' if 'forklift' in o['name'] else 'person'
                self.entities.append((kind, m, i))
        if self.get_parameter('doors').value:
            for i, d in enumerate(sc.get('doors', [])):
                door = Door(d, seed, stop)
                self.entities.append(('roller' if door.lift else 'door', door, i))

        self.robot = None
        self.spawned = False
        self.spawn_futures = []
        self.pending = {}
        self.t_last = None
        self.t_logged = -1.0

        log_dir = self.get_parameter('log_dir').value
        self.ev_log = self.pose_log = None
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self.ev_log = open(Path(log_dir) / 'dynamics_events.csv', 'w')
            self.ev_log.write('t,entity,event\n')
            self.pose_log = open(Path(log_dir) / 'dynamics_poses.csv', 'w')
            self.pose_log.write('t,entity,x,y,z,state\n')

        self.spawn_cli = self.create_client(SpawnEntity, '/spawn_entity')
        self.state_cli = self.create_client(SetEntityState, '/set_entity_state')
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        # the robot's true pose from Gazebo (odometry drifts, and a wrong pose lets a
        # person walk into the robot); odometry is only the fallback
        self.get_cli = self.create_client(GetEntityState, '/get_entity_state')
        self.get_future = None
        self.robot_truth = None
        self.timer = self.create_timer(1.0 / float(self.get_parameter('rate').value), self.tick)
        self.get_logger().info(
            f"Dynamics for '{sc.get('world')}' seed={seed}: "
            f"{sum(1 for e in self.entities if e[0] in ('person', 'forklift'))} moving, "
            f"{sum(1 for e in self.entities if e[0] in ('door', 'roller'))} doors.")

    # ------------------------------------------------------------------ io
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def poll_robot(self):
        if self.get_future is not None:
            if not self.get_future.done():
                return
            res = self.get_future.result()
            if res is not None and res.success:
                p = res.state.pose.position
                self.robot_truth = (p.x, p.y)
                self.robot = self.robot_truth
            self.get_future = None
        if self.get_cli.service_is_ready():
            req = GetEntityState.Request()
            req.name = self.get_parameter('robot_entity').value
            req.reference_frame = 'world'
            self.get_future = self.get_cli.call_async(req)

    def on_odom(self, msg):
        if self.robot_truth is not None:
            return
        sx, sy, syaw = self.spawn_xy
        ox, oy = msg.pose.pose.position.x, msg.pose.pose.position.y
        c, s = math.cos(syaw), math.sin(syaw)
        self.robot = (sx + c * ox - s * oy, sy + s * ox + c * oy)

    def log_event(self, t, name, ev):
        self.get_logger().info(f'{name}: {ev}')
        if self.ev_log:
            self.ev_log.write(f'{t:.2f},{name},{ev}\n')
            self.ev_log.flush()

    # ------------------------------------------------------------------ spawning
    def try_spawn(self):
        if not self.spawn_futures:
            if not (self.spawn_cli.service_is_ready() and self.state_cli.service_is_ready()):
                self.get_logger().info('Waiting for /spawn_entity and /set_entity_state ...',
                                       throttle_duration_sec=10.0)
                return
            for kind, model, index in self.entities:
                req = SpawnEntity.Request()
                req.name = model.name
                req.xml = entity_sdf(kind, model.name, model.size, index)
                x, y, z, yaw = model.pose()
                req.initial_pose = self.make_pose(x, y, z, yaw)
                req.reference_frame = 'world'
                self.spawn_futures.append(self.spawn_cli.call_async(req))
            return
        if all(f.done() for f in self.spawn_futures):
            bad = [e[1].name for e, f in zip(self.entities, self.spawn_futures)
                   if not (f.result() and f.result().success)]
            if bad:
                self.get_logger().error(f'Could not spawn {bad}; check the world file.')
            self.spawned = True
            self.get_logger().info('All dynamic entities spawned; starting motion.')

    @staticmethod
    def make_pose(x, y, z, yaw):
        p = Pose()
        p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
        qx, qy, qz, qw = yaw_quat(yaw)
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
        return p

    # ------------------------------------------------------------------ main loop
    def tick(self):
        t = self.now()
        if t <= 0.0:
            return                       # no /clock yet
        if not self.spawned:
            self.try_spawn()
            self.t_last = t
            return
        dt = t - self.t_last if self.t_last is not None else 0.0
        self.t_last = t
        if dt <= 0.0:
            return
        dt = min(dt, 0.2)                # after a pause, do not jump
        self.poll_robot()
        log_poses = t - self.t_logged >= 0.5
        for kind, model, _ in self.entities:
            for ev in model.step(dt, self.robot):
                self.log_event(t, model.name, ev)
            x, y, z, yaw = model.pose()
            fut = self.pending.get(model.name)
            if fut is None or fut.done():
                req = SetEntityState.Request()
                req.state = EntityState()
                req.state.name = model.name
                req.state.pose = self.make_pose(x, y, z, yaw)
                req.state.twist = Twist()
                req.state.reference_frame = 'world'
                self.pending[model.name] = self.state_cli.call_async(req)
            if log_poses and self.pose_log:
                state = model.state if kind in ('door', 'roller') else ('waiting' if model.waiting else
                                                             ('moving' if model.target else 'paused'))
                self.pose_log.write(f'{t:.2f},{model.name},{x:.3f},{y:.3f},{z:.3f},{state}\n')
        if log_poses:
            self.t_logged = t
            if self.pose_log:
                self.pose_log.flush()

    def close(self):
        for f in (self.ev_log, self.pose_log):
            if f:
                f.close()


def main(args=None):
    rclpy.init(args=args)
    node = Dynamics()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
