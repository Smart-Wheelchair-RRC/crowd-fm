#!/usr/bin/env python3
import rospy
import numpy as np
from sensor_msgs.msg import PointCloud, LaserScan
from geometry_msgs.msg import Point32
import math


def create_fake_wall(num_points=10, x_dist=1.0, wall_length=0.2):
    """Generate a short wall point cloud centered at y=0."""
    y_vals = np.linspace(-wall_length / 2, wall_length / 2, num_points)
    x_vals = np.full_like(y_vals, x_dist)
    z_vals = np.zeros_like(y_vals)
    return np.column_stack((x_vals, y_vals, z_vals))


def publish():
    rospy.init_node("fake_wall_pub")
    pc_pub = rospy.Publisher("/fake_pointcloud1", PointCloud, queue_size=1)
    scan_pub = rospy.Publisher("/fake_scan", LaserScan, queue_size=1)

    rate = rospy.Rate(5)  # publish at 5 Hz
    points = create_fake_wall()

    # Precompute angles and ranges for LaserScan
    ranges = []
    angles = []
    for x, y, _ in points:
        r = math.sqrt(x**2 + y**2)
        theta = math.atan2(y, x)  # angle relative to robot's forward direction
        ranges.append(r)
        angles.append(theta)

    while not rospy.is_shutdown():
        # --- PointCloud1 message ---
        cloud = PointCloud()
        cloud.header.stamp = rospy.Time.now()
        cloud.header.frame_id = "base_link"
        cloud.points = [Point32(float(x), float(y), float(z)) for x, y, z in points]

        # --- LaserScan message ---
        scan = LaserScan()
        scan.header.stamp = cloud.header.stamp
        scan.header.frame_id = "base_link"
        scan.angle_min = min(angles)
        scan.angle_max = max(angles)
        scan.angle_increment = (scan.angle_max - scan.angle_min) / (len(angles) - 1)
        scan.range_min = 0.05
        scan.range_max = 10.0
        scan.ranges = ranges

        pc_pub.publish(cloud)
        scan_pub.publish(scan)
        rospy.loginfo_once("Publishing fake wall as PointCloud1 + LaserScan")

        rate.sleep()


if __name__ == "__main__":
    try:
        publish()
    except rospy.ROSInterruptException:
        pass
