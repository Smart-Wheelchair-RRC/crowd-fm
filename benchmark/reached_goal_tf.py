#!/usr/bin/env python3

import rospy
import numpy as np
import tf2_ros
from std_msgs.msg import Empty
from geometry_msgs.msg import PoseStamped

# import tf2_geometry_msgs


class GoalDistanceChecker:
    def __init__(self, goal_threshold=0.5):
        rospy.init_node("GoalDistanceChecker")

        self.goal_threshold = goal_threshold
        self.navigation_active = False
        self.goal = [10.0, 10.0]
        self.goal_reached_once = False

        self.pub_goal_reached = rospy.Publisher("/reached_goal", Empty, queue_size=1)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        rospy.Subscriber("/stop_planning", Empty, self.stop_callback)
        rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.goal_callback)

        rospy.loginfo_once("Checking distance to goal using TF")

        rospy.Timer(rospy.Duration(0.1), self.check_distance)

    def goal_callback(self, msg: PoseStamped):
        self.navigation_active = True
        self.goal_reached_once = False
        self.goal = [msg.pose.position.x, msg.pose.position.y]
        rospy.loginfo(f"New goal received: {self.goal}")

    def stop_callback(self, msg):
        self.navigation_active = False

    def check_distance(self, event):
        if not self.navigation_active:
            return

        try:
            transform = self.tf_buffer.lookup_transform("map", "base_link", rospy.Time(0), rospy.Duration(0.1))

            robot_x = transform.transform.translation.x
            robot_y = transform.transform.translation.y

            dist = np.linalg.norm([robot_x - self.goal[0], robot_y - self.goal[1]])

            if dist <= self.goal_threshold and not self.goal_reached_once:
                rospy.loginfo(f"Goal reached! Distance: {dist:.3f} m")
                self.pub_goal_reached.publish()
                self.goal_reached_once = True
                self.navigation_active = False  # stop checking until new goal
        except (tf2_ros.LookupException, tf2_ros.ExtrapolationException) as e:
            rospy.logwarn_throttle(5.0, f"TF lookup failed: {e}")


def main():
    GoalDistanceChecker(goal_threshold=0.5)
    rospy.spin()


if __name__ == "__main__":
    main()
