#!/usr/bin/env python3

import rospy
import pandas as pd
import threading
import sys
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import Empty
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SetModelState


class GoalPublisher:
    def __init__(self, goals_file, translation):
        rospy.init_node("goal_publisher", anonymous=True)

        self.translation = translation

        self.pub_goal = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=10)
        self.pub_initialpose = rospy.Publisher("/initialpose", PoseWithCovarianceStamped, queue_size=10)
        self.pub_stop = rospy.Publisher("/stop_planning", Empty, queue_size=1)

        # Load goals into a dataframe
        self.goals = pd.read_csv(goals_file, header=None)
        self.goals.columns = ["x", "y", "z", "qx", "qy", "qz", "qw"]
        self.index = 0

        rospy.wait_for_service("/gazebo/set_model_state")
        self.set_state_srv = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)

        rospy.loginfo(f"Loaded {len(self.goals)} goals from {goals_file}")

        # Start keyboard listener in a separate thread
        threading.Thread(target=self.keypress_listener, daemon=True).start()

    def publish_goal(self, row):
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = rospy.Time.now()

        pose.pose.position.x = row["x"]
        pose.pose.position.y = row["y"]
        pose.pose.position.z = row["z"]

        pose.pose.orientation.x = row["qx"]
        pose.pose.orientation.y = row["qy"]
        pose.pose.orientation.z = row["qz"]
        pose.pose.orientation.w = row["qw"]

        self.pub_goal.publish(pose)
        rospy.loginfo(f"Published goal {self.index + 1}/{len(self.goals)}: {row.values}")

    def set_gazebo_pose(self, row):
        """Teleports the robot in Gazebo to (x, y, yaw)."""
        state_msg = ModelState()
        state_msg.model_name = "mobile_base"
        state_msg.pose.position.x = row["x"] + self.translation[0]
        state_msg.pose.position.y = row["y"] + self.translation[1]
        state_msg.pose.position.z = 0.0
        # Convert yaw to quaternion
        # import tf.transformations as tft

        # q = tft.quaternion_from_euler(0, 0, yaw)
        state_msg.pose.orientation.x = 0
        state_msg.pose.orientation.y = 0
        state_msg.pose.orientation.z = 0
        state_msg.pose.orientation.w = 1
        state_msg.reference_frame = "world"

        try:
            self.set_state_srv(state_msg)
            rospy.loginfo("Set Gazebo state")
        except rospy.ServiceException as e:
            rospy.logerr(f"Failed to set Gazebo state: {e}")

    def publish_initial_pose(self, row):
        init_pose = PoseWithCovarianceStamped()
        init_pose.header.frame_id = "map"
        init_pose.header.stamp = rospy.Time.now()
        init_pose.pose.pose.position.x = row["x"]
        init_pose.pose.pose.position.y = row["y"]
        init_pose.pose.pose.position.z = 0
        init_pose.pose.pose.orientation.x = 0
        init_pose.pose.pose.orientation.y = 0
        init_pose.pose.pose.orientation.z = 0
        init_pose.pose.pose.orientation.w = 1

        init_pose.pose.covariance = [0.0] * 36
        init_pose.pose.covariance[0] = 0.25
        init_pose.pose.covariance[7] = 0.25
        init_pose.pose.covariance[35] = 0.0685

        self.pub_initialpose.publish(init_pose)
        rospy.loginfo("Published initial pose for map.")

    def keypress_listener(self):
        rospy.loginfo(
            "Press 'n' + Enter to publish next goal, 'p to publish previous again, 's' to skip current goal, 'q' to quit."
        )
        while not rospy.is_shutdown():
            key = sys.stdin.readline().strip()
            if key.lower() == "n":
                if self.index < len(self.goals):
                    self.publish_goal(self.goals.iloc[self.index])
                    self.index += 1
                else:
                    rospy.logwarn("No more goals left!")

            elif key.lower() == "p":
                if self.index > 0:
                    self.index -= 1
                    self.publish_goal(self.goals.iloc[self.index])
                else:
                    rospy.logwarn("At start of the goals list!")

            elif key.lower() == "s":
                if 0 < self.index <= len(self.goals):
                    self.pub_stop.publish()
                    self.set_gazebo_pose(self.goals.iloc[self.index - 1])
                    self.publish_initial_pose(self.goals.iloc[self.index - 1])
                    # self.index = 1
                elif self.index < 1:
                    rospy.logwarn("Can't skip, First goal hasn't been tried yet!")
                else:
                    rospy.logwarn("Can't skip, No more goals left!")

            elif key.lower() == "q":
                rospy.signal_shutdown("User requested shutdown.")

    def run(self):
        rospy.spin()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True, help="Path to goals txt file")
    args = parser.parse_args()

    # gp = GoalPublisher(goals_file=args.file, translation=[3.0, 17.0])  # freiburg
    # gp = GoalPublisher(goals_file=args.file, translation=[4.0, 8.0])  # cumberland
    gp = GoalPublisher(goals_file=args.file, translation=[0.0, 1.0])  # lobby
    gp.run()
