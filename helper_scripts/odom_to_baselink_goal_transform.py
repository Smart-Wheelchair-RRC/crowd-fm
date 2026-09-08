#!/usr/bin/env python3

import rospy
import numpy as np
from geometry_msgs.msg import PoseStamped, TransformStamped
from std_msgs.msg import Header
from tf.transformations import quaternion_matrix, quaternion_from_matrix
import tf2_ros


class SubGoalGenerator:
    def __init__(self, goal_threshold=0.5):
        self.goal_threshold = goal_threshold
        self.goal = None
        self.reached_goal = True

        self.subgoal_pub = rospy.Publisher("/subgoal", PoseStamped, queue_size=10)
        self.goal_sub = rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.goal_callback)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        rospy.loginfo_once("SubGoalGenerator initialized with TF")

    def goal_callback(self, msg: PoseStamped):
        self.latest_goal_msg = msg  # Save full goal message
        self.goal = msg
        self.reached_goal = False
        rospy.loginfo(f"[SubGoalGenerator] Received goal at: ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})")

    def get_tf_matrix(self, target_frame, source_frame):
        try:
            trans: TransformStamped = self.tf_buffer.lookup_transform(
                target_frame, source_frame, rospy.Time(0), rospy.Duration(0.5)
            )

            translation = np.array(
                [trans.transform.translation.x, trans.transform.translation.y, trans.transform.translation.z]
            )
            rotation = np.array(
                [
                    trans.transform.rotation.x,
                    trans.transform.rotation.y,
                    trans.transform.rotation.z,
                    trans.transform.rotation.w,
                ]
            )

            T = quaternion_matrix(rotation)
            T[0:3, 3] = translation
            return T
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"[SubGoalGenerator] TF Lookup failed: {e}")
            return None

    def publish_subgoal(self):
        if self.reached_goal or self.goal is None:
            return

        T_odom_to_base = self.get_tf_matrix("base_link", "odom")  # base_link ← odom
        if T_odom_to_base is None:
            return

        # --- Create 4x1 position vector ---
        pos = self.goal.pose.position
        goal_vec = np.array([pos.x, pos.y, pos.z, 1.0])

        # --- Transform position into base_link frame ---
        pos_transformed = T_odom_to_base @ goal_vec

        x_rel, y_rel, z_rel = pos_transformed[0:3]

        # --- Transform orientation ---
        q_goal = self.goal.pose.orientation
        q_goal_np = [q_goal.x, q_goal.y, q_goal.z, q_goal.w]
        T_goal = quaternion_matrix(q_goal_np)

        # Full goal pose in odom
        T_full_goal = T_goal.copy()
        T_full_goal[0:3, 3] = [pos.x, pos.y, pos.z]

        # Transform full pose: base_link ← odom ← goal
        T_transformed = T_odom_to_base @ T_full_goal
        q_transformed = quaternion_from_matrix(T_transformed)

        # --- Publish Subgoal in base_link frame ---
        msg = PoseStamped()
        msg.header = Header()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "base_link"

        msg.pose.position.x = x_rel
        msg.pose.position.y = y_rel
        msg.pose.position.z = 0.0  # keep on ground

        msg.pose.orientation.x = q_transformed[0]
        msg.pose.orientation.y = q_transformed[1]
        msg.pose.orientation.z = q_transformed[2]
        msg.pose.orientation.w = q_transformed[3]

        self.subgoal_pub.publish(msg)

        dist = np.hypot(x_rel, y_rel)

        if dist < self.goal_threshold:
            self.reached_goal = True
            rospy.loginfo("[SubGoalGenerator] Goal reached")

        return


if __name__ == "__main__":
    rospy.init_node("subgoal_generator")
    node = SubGoalGenerator()
    rate = rospy.Rate(10)

    while not rospy.is_shutdown():
        node.publish_subgoal()
        rate.sleep()
