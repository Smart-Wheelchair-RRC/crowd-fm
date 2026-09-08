#!/usr/bin/env python3
import rospy
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
import sensor_msgs.point_cloud2 as pc2


def create_fake_pointcloud():
    # Parameters
    x_dist = 1.0  # 1 meter in front of robot
    wall_length = 0.20  # 20 cm
    num_points = 10  # number of points

    # Generate points along Y-axis (perpendicular wall)
    y_vals = np.linspace(-wall_length / 2, wall_length / 2, num_points)
    x_vals = np.full_like(y_vals, x_dist)
    z_vals = np.zeros_like(y_vals)  # flat on ground

    return np.column_stack((x_vals, y_vals, z_vals))


def publish_pointcloud():
    rospy.init_node("fake_pointcloud_pub")
    pub = rospy.Publisher("/fake_pointcloud", PointCloud2, queue_size=1)

    rate = rospy.Rate(1)  # 1 Hz
    points = create_fake_pointcloud()

    while not rospy.is_shutdown():
        header = rospy.Header()
        header.stamp = rospy.Time.now()
        header.frame_id = "base_link"  # or "map", depending on your setup

        pc2_msg = pc2.create_cloud_xyz32(header, points.tolist())
        pub.publish(pc2_msg)

        rospy.loginfo_once("Publishing fake pointcloud (wall 1m ahead)")
        rate.sleep()


if __name__ == "__main__":
    try:
        publish_pointcloud()
    except rospy.ROSInterruptException:
        pass
