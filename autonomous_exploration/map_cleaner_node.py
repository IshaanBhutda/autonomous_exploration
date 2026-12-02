#!/usr/bin/env python3
"""
/map (SLAM) + /scan -> /map_clean: the SLAM map with stale occupied marks removed
(map_cleaner.py). Nav2's global costmap static layer reads /map_clean, for EVERY method
(WS, NF, FA, EL), so all plan on the same map. Frontier detection still uses /map.
"""
import math

import numpy as np
import rclpy
import tf2_ros
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import LaserScan

from autonomous_exploration.map_cleaner import Frame, MapCleaner


class MapCleanerNode(Node):
    def __init__(self):
        super().__init__('map_cleaner')
        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('out_topic', '/map_clean')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('robot_radius', 0.2)
        self.declare_parameter('scan_period', 0.2)       # s between processed scans
        self.declare_parameter('publish_period', 1.0)    # s
        gp = lambda n: self.get_parameter(n).value
        self.map_frame = gp('map_frame')
        self.scan_period = gp('scan_period')
        self.mc = MapCleaner(robot_radius=gp('robot_radius'))
        self.map_msg = None
        self.t_scan = -1e9
        self.dirty = False
        qos = QoSProfile(depth=1)
        qos.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
        qos.reliability = QoSReliabilityPolicy.RELIABLE
        self.pub = self.create_publisher(OccupancyGrid, gp('out_topic'), qos)
        self.create_subscription(OccupancyGrid, gp('map_topic'), self.map_cb, qos)
        self.create_subscription(LaserScan, gp('scan_topic'), self.scan_cb, 5)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.create_timer(gp('publish_period'), self.publish)
        self.n_cleared = 0
        self.get_logger().info(f'map cleaner: {gp("map_topic")} + {gp("scan_topic")} -> '
                               f'{gp("out_topic")}')

    def map_cb(self, msg):
        i = msg.info
        frame = Frame(i.origin.position.x, i.origin.position.y, i.resolution, i.width, i.height)
        self.mc.update_map(np.array(msg.data, np.int16).reshape(i.height, i.width), frame)
        self.map_msg = msg
        self.publish()                                   # new SLAM map: pass it on at once

    def scan_cb(self, msg):
        t = self.get_clock().now().nanoseconds / 1e9
        if t - self.t_scan < self.scan_period or self.mc.frame is None:
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, msg.header.frame_id,
                                                 rclpy.time.Time())
        except Exception:
            return
        self.t_scan = t
        r = np.asarray(msg.ranges, dtype=float)
        a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        ok = np.isfinite(r) & (r > msg.range_min) & (r < msg.range_max - 0.05)
        r, a = r[ok], a[ok]
        q = tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        tx, ty = tf.transform.translation.x, tf.transform.translation.y
        pts = np.stack([tx + r * np.cos(a + yaw), ty + r * np.sin(a + yaw)], axis=1)
        self.mc.update_scan((tx, ty), pts, t)
        self.dirty = True

    def publish(self):
        if self.map_msg is None:
            return
        out = OccupancyGrid()
        out.header = self.map_msg.header
        out.header.stamp = self.get_clock().now().to_msg()
        out.info = self.map_msg.info
        grid = self.mc.cleaned()
        out.data = grid.ravel().tolist()
        self.pub.publish(out)
        n = int(self.mc.stale().sum())
        if abs(n - self.n_cleared) >= 20:
            self.n_cleared = n
            self.get_logger().info(f'{n} stale occupied cells removed from the planning map',
                                   throttle_duration_sec=30.0)
        self.dirty = False


def main(args=None):
    rclpy.init(args=args)
    node = MapCleanerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
