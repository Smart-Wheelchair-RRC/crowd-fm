#!/usr/bin/env python3

import rospy
import numpy as np
from std_msgs.msg import Empty
from geometry_msgs.msg import PoseStamped, Point


class GoalDistanceChecker:
    def __init__(self, goal_threshold=0.5):
        rospy.init_node("GoalDistanceChecker")

        self.goal_threshold = goal_threshold
        self.navigation_active = False
        self.goal = [10, 10]
        self.goal_reached_once = False

        self.pub_goal_reached = rospy.Publisher("/reached_goal", Empty, queue_size=1)

        rospy.Subscriber("/stop_planning", Empty, self.stop_callback)
        rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.goal_callback)
        rospy.Subscriber("/final_goal", Point, self.finalgoal_callback)

        rospy.loginfo_once("Checking distance to goal")

    def goal_callback(self, msg: PoseStamped):
        # A new goal has been set -> reset state
        self.navigation_active = True
        self.goal_reached_once = False  # <-- RESET WHEN NEW GOAL RECEIVED

    def stop_callback(self, msg):
        self.navigation_active = False

    def finalgoal_callback(self, msg: Point):
        if self.navigation_active:
            self.goal = [msg.x, msg.y]
            flag = np.linalg.norm(self.goal) <= self.goal_threshold

            # Publish only once when goal is reached
            if flag and not self.goal_reached_once:
                rospy.loginfo("Goal reached! Publishing /reached_goal once.")
                self.pub_goal_reached.publish()
                self.goal_reached_once = True

            # Stop navigation only after publishing once
            self.navigation_active = not flag

        else:
            self.goal = [10, 10]


def main():
    checker = GoalDistanceChecker(goal_threshold=0.5)
    rospy.spin()


if __name__ == "__main__":
    main()
