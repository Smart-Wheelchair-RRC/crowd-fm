#!/usr/bin/env python3

import rospy
import numpy as np
import pandas as pd
from std_msgs.msg import Empty
from pedsim_msgs.msg import TrackedPersons
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped, Twist
from kobuki_msgs.msg import SensorState
import time
import os


class CalculateMetrics:
    def __init__(self, odom_topic="/odom", save_path="metrics.csv", run=1):
        rospy.init_node("calculate_metrics")
        self.run = run
        self.odom_topic = odom_topic
        # self.odom = None
        self.agent_states = None
        self.current_linear_vel = 0.0
        self.goal = [None, None]
        # self.position_array = np.empty((0, 2))
        # self.velocity_array = np.empty((0, 2))

        # self.collision_padding = collision_padding
        # self.num_collisions = 0
        self.save_path = save_path
        self.closest_human = []
        self.navigation_active = False
        self.sensor_collision = False
        self.collision = False

        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback)
        rospy.Subscriber("/track_ped", TrackedPersons, self.humans_callback)
        rospy.Subscriber("/reached_goal", Empty, self.reached_goal_callback)
        rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.goal_callback)
        rospy.Subscriber("/stop_planning", Empty, self.stop_callback)
        self.sub_collision = rospy.Subscriber("/mobile_base/sensors/core", SensorState, self.check_collision)
        self.sub_vel = rospy.Subscriber("/mobile_base/commands/velocity", Twist, self.vel_callback)

        rospy.loginfo_once("Metrics on")

    def reached_goal_callback(self, msg):
        if self.navigation_active:
            self.save_metrics()
            self.navigation_active = False

    def stop_callback(self, msg):
        if self.navigation_active:
            self.collision = True
            self.save_metrics()
            self.navigation_active = False

    def goal_callback(self, msg: PoseStamped):
        self.goal = [msg.pose.position.x, msg.pose.position.y]
        self.navigation_active = True
        self.collision = False
        self.sensor_collision = False
        self.position_array = np.empty((0, 2))
        self.velocity_array = np.empty((0, 1))
        self.time = time.perf_counter()

    def check_collision(self, msg: SensorState):
        if msg.bumper > 0 and self.current_linear_vel > 0.0:
            self.sensor_collision = True

        # if msg.wheel_drop == 3:
        #     self.toppled = True

    def vel_callback(self, msg: Twist):
        self.current_linear_vel = msg.linear.x
        if self.navigation_active:
            vel = np.array([[self.current_linear_vel]])
            self.velocity_array = np.vstack([self.velocity_array, vel])

    def humans_callback(self, msg: TrackedPersons):
        if self.navigation_active:
            humans = []
            for track in msg.tracks:
                humans.append([track.pose.pose.position.x, track.pose.pose.position.y])

            if len(humans) > 0:
                humans = np.array(humans)

                dists = np.linalg.norm(humans, axis=1)
                self.closest_human.append(np.min(dists))

    def odom_callback(self, msg: Odometry):
        if self.navigation_active:
            pos = np.array([[msg.pose.pose.position.x, msg.pose.pose.position.y]])

            self.position_array = np.vstack([self.position_array, pos])

    def get_avg_speed(self) -> float:
        if len(self.velocity_array) == 0:
            return 0.0
        speeds = np.linalg.norm(self.velocity_array, axis=1)
        return np.mean(speeds)

    def get_path_length(self) -> float:
        if len(self.position_array) < 2:
            return 0.0
        diffs = np.diff(self.position_array, axis=0)
        dists = np.linalg.norm(diffs, axis=1)
        return np.sum(dists)

    def save_metrics(self):
        if self.navigation_active:
            metrics_dict = {
                "run": self.run,
                "goal_x": self.goal[0],
                "goal_y": self.goal[1],
                "avg_speed": self.get_avg_speed(),
                "path_length": self.get_path_length(),
                "traj_time": time.perf_counter() - self.time,
                "sensor_collision": self.sensor_collision,
                "success": not self.collision,
            }

            os.makedirs(self.save_path, exist_ok=True)

            np.save(os.path.join(self.save_path, f"closest_humans_{self.run}"), np.array(self.closest_human))

            df_new = pd.DataFrame([metrics_dict])

            metrics_path = os.path.join(self.save_path, "metrics.csv")

            if os.path.exists(metrics_path) and os.path.getsize(metrics_path) > 0:
                try:
                    df = pd.read_csv(metrics_path)
                    df = pd.concat([df, df_new], ignore_index=True)
                except pd.errors.EmptyDataError:
                    rospy.logwarn("metrics.csv exists but is empty/corrupt. Rewriting fresh.")
                    df = df_new
            else:
                df = df_new

            df.to_csv(metrics_path, index=False)
            rospy.loginfo(f"Metrics saved to {metrics_path}")

            self.run += 1

            # Also print for visibility
            print("=====================================")
            print(df_new.to_string(index=False))
            print("=====================================")


def main():
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "statistics", "lobby")
    CalculateMetrics(save_path=save_path)
    # rospy.on_shutdown(metrics.save_metrics)

    # while not rospy.is_shutdown():
    rospy.spin()


if __name__ == "__main__":
    main()
