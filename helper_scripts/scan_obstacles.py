#!/usr/bin/env python3

import rospy
from laser_assembler.srv import AssembleScans2  # For PointCloud2
from sensor_msgs.msg import PointCloud2

rospy.init_node("scan_obstacles_pc2")
rospy.wait_for_service("assemble_scans2")

assemble_scans = rospy.ServiceProxy("assemble_scans2", AssembleScans2)
pub = rospy.Publisher("/pointcloud2", PointCloud2, queue_size=1)
r = rospy.Rate(10)

while not rospy.is_shutdown():
    try:
        resp = assemble_scans(rospy.Time(0, 0), rospy.get_rostime())
        pub.publish(resp.cloud)
        r.sleep()
    except Exception as e:
        rospy.logwarn(f"PointCloud2 was not available: {e}")
