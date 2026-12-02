#!/usr/bin/env python3
"""
Start-up spin, the same for EVERY method (ours and explore_lite): once SLAM is up (map ->
base_footprint TF) and /odom arrives, turn one full circle in place, stop, exit. The launch
file starts the explorer only when this node has exited.

Why (30 Nov): in office the robot starts in a large room; the first 360-beam scan is sparse
beyond ~3 m, so every frontier but one tiny one fell below the minimum size, the robot moved
0.14 m (< slam_toolbox minimum_travel_distance 0.2 m, no map update) and all methods ended at
once (ours: 'complete' after 3 s; explore_lite: 11k goals to a spot it was already at).
Turning updates SLAM every minimum_travel_heading (0.2 rad) with beams at shifted angles.
"""
import math

import rclpy
import tf2_ros
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node


class WarmupSpin(Node):
    def __init__(self):
        super().__init__('warmup_spin')
        self.declare_parameter('angular_speed', 0.6)      # rad/s
        self.declare_parameter('turn', 2 * math.pi)       # rad
        self.declare_parameter('wait_limit', 120.0)       # s (sim) for SLAM/odom, then give up
        self.declare_parameter('spin_limit', 40.0)        # s (sim) for the turn itself
        gp = lambda n: self.get_parameter(n).value
        self.w, self.turn = gp('angular_speed'), gp('turn')
        self.wait_limit, self.spin_limit = gp('wait_limit'), gp('spin_limit')
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.create_subscription(Odometry, 'odom', self.odom_cb, 20)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.yaw = None
        self.turned = 0.0
        self.t_start = self.t_spin = None
        self.done = False
        self.create_timer(0.05, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def odom_cb(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.yaw is not None and self.t_spin is not None:
            d = yaw - self.yaw
            self.turned += abs(math.atan2(math.sin(d), math.cos(d)))
        self.yaw = yaw

    def stop(self, why):
        for _ in range(5):
            self.pub.publish(Twist())
        self.get_logger().info(f'start-up spin: {why}; turned {math.degrees(self.turned):.0f} '
                               'deg. Starting the explorer.')
        self.done = True

    def tick(self):
        if self.done:
            return
        t = self.now()
        if t <= 0.0:
            return                                       # sim clock not running yet
        if self.t_start is None:
            self.t_start = t
        if self.t_spin is None:
            ready = self.yaw is not None and self.tf_buffer.can_transform(
                'map', 'base_footprint', rclpy.time.Time())
            if ready:
                self.t_spin = t
                self.get_logger().info('start-up spin: SLAM and odom up, turning one circle.')
            elif t - self.t_start > self.wait_limit:
                self.stop('SLAM/odom not up in time, no spin')
            return
        if self.turned >= self.turn:
            self.stop('done')
        elif t - self.t_spin > self.spin_limit:
            self.stop('time limit')
        else:
            cmd = Twist()
            cmd.angular.z = self.w
            self.pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = WarmupSpin()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
