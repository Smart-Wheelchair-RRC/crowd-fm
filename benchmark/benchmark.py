#!/usr/bin/env python3

import rospy
import numpy as np
import pandas as pd
import roslaunch
from kobuki_msgs.msg import SensorState
from std_msgs.msg import Bool
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
import subprocess
import time
import math
import os
from world_configs.constants import Planners, Worlds, WORLD_params, Launch_Args, Planner_params


class Benchmark:
    def __init__(
        self,
        worlds: list = [Worlds.freiburg],
        planners: list = [Planners.flownav],
        goal_threshold: float = 0.5,
        output_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "statistics"),
        resume=True,
        gui=False,
        run_name="test",
    ):
        # self.benchmark = pd.read_csv(csv_path)
        # print(self.benchmark)
        self.worlds = worlds
        self.planners = planners
        self.goal_threshold = goal_threshold
        self.benchmark_vel_topic = "/benchmark_vel"
        self.output_path = output_path
        self.resume = resume
        self.gui = gui
        self.run_name = run_name

        self.processes = {}

        self.uuid = roslaunch.rlutil.get_or_generate_uuid(None, False)
        roslaunch.configure_logging(self.uuid)

        self.pub_goal = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=10)
        self.pub_vel = rospy.Publisher("/mobile_base/commands/velocity", Twist, queue_size=10)

        self.collision = False
        self.toppled = False
        self.reached_goal = False
        self.new_goal_test = False
        self.position_array = np.array([])
        self.velocity_array = np.array([])
        self.received_vel = False
        self.current_linear_vel = 0.0

        self.error = False

        self.sub_collision = rospy.Subscriber("/mobile_base/sensors/core", SensorState, self.check_collision)
        self.sub_local_goal = rospy.Subscriber("/subgoal", PoseStamped, self.local_goal_callback)
        self.sub_vel = rospy.Subscriber(self.benchmark_vel_topic, Twist, self.publish_planner_vel)
        self.sub_odom = rospy.Subscriber("/odom", Odometry, self.odom_callback)

        self.skip_requested = False

        rospy.Subscriber("/skip_benchmark", Bool, self.skip_callback)

    def skip_callback(self, msg):
        if msg.data:
            rospy.logwarn("Skip requested (via topic).")
            self.skip_requested = True

    def check_distance(self, target_x, target_y):
        """Check if robot is within tol meters of target (x, y) in map frame."""
        x, y = self.get_robot_position()
        if x is None:
            return False

        dist = math.hypot(x - target_x, y - target_y)
        return dist <= self.goal_threshold

    def local_goal_callback(self, msg: PoseStamped):
        x, y = msg.pose.position.x, msg.pose.position.y
        dist = math.hypot(x, y)
        self.reached_goal = dist <= self.goal_threshold

    def odom_callback(self, msg: Odometry):
        if self.new_goal_test:
            self.position_array = np.append(self.position_array, [msg.pose.pose.position.x, msg.pose.pose.position.y])
            self.velocity_array = np.append(self.velocity_array, [msg.twist.twist.linear.x, msg.twist.twist.linear.y])

    def get_avg_velocity(self) -> np.ndarray:
        return float(np.mean(self.velocity_array, axis=0))

    def get_path_length(self) -> float:
        path_length = 0.0

        for i in range(len(self.position_array)):
            if i == 0:
                continue
            path_length += np.linalg.norm(self.position_array[i] - self.position_array[i - 1])
        return path_length

    def start_launch(self, name, launch_file, args=None, retry=2, retry_delay=3.0):
        if args is None:
            args = {}

        arg_list = [f"{k}:={v}" for k, v in args.items()]
        rospy.loginfo(f"Starting launch: {launch_file} with args {args}")

        for attempt in range(retry):
            try:
                parent = roslaunch.parent.ROSLaunchParent(self.uuid, [(launch_file, arg_list)])
                parent.start()
                rospy.loginfo(f"Started launch '{name}' (attempt {attempt + 1})")
                self.processes[name] = parent
                return True
            except Exception as e:
                rospy.logerr(f"Failed to start launch '{name}' (attempt {attempt + 1}): {e}")
                rospy.sleep(retry_delay)
        return False

    def stop_launch(self, name, post_wait=3.0):
        if name in self.processes:
            try:
                rospy.loginfo(f"Stopping launch: {name}")
                parent = self.processes[name]
                parent.shutdown()
                # small pause to ensure processes die and topics are cleaned up
                rospy.sleep(post_wait)

            except Exception as e:
                rospy.logerr(f"Exception while stopping '{name}': {e}")
            finally:
                # defensive removal
                if name in self.processes:
                    try:
                        del self.processes[name]
                    except Exception:
                        pass
            rospy.loginfo(f"Killed launch: {name}")

    def stop_all(self):
        self.kill_gazebo()
        for name in list(self.processes.keys()):
            self.stop_launch(name)

    def kill_gazebo(self):
        gz_pids = subprocess.getoutput("pgrep gzserver")
        if gz_pids:
            rospy.logwarn(f"gzserver still running: {gz_pids}, killing manually")
            subprocess.call(["killall", "-9", "gzserver", "gzclient"])

    def check_collision(self, msg: SensorState):
        if msg.bumper > 0 and self.new_goal_test and self.current_linear_vel > 0.0:
            print("Collision")
            self.collision = True

        if msg.wheel_drop == 3:
            self.toppled = True

    def get_gazebo_start(self, map_x, map_y, translation):
        gaz_x = map_x + translation[0]
        gaz_y = map_y + translation[1]

        return gaz_x, gaz_y

    def attempt_localisation(self, omega=0.4):
        cmd_vel = Twist()
        cmd_vel.angular.z = omega

        start = time.perf_counter()
        while True:
            self.pub_vel.publish(cmd_vel)
            # i += 1
            # if i % 9 < 3:
            #     cmd_vel.linear.x = 0.3
            # elif i % 9 < 6:
            #     cmd_vel.linear.x = -0.3
            # else:
            #     cmd_vel.linear.x = 0

            if (time.perf_counter() - start) * omega >= 2 * np.pi:
                # print(time.perf_counter() - start)
                break

    def test(self):
        for world in self.worlds:
            launch_args = WORLD_params[world]

            translation = launch_args[Launch_Args.translation]

            folder = os.path.join(self.output_path, f"{world.name}")

            os.makedirs(folder, exist_ok=True)

            benchmark_pd = pd.read_csv(launch_args[Launch_Args.goals_file])

            for planner in self.planners:
                output_file = os.path.join(folder, f"{planner.name}_{self.run_name}.csv")

                if self.resume and os.path.isfile(output_file):
                    benchmark_pd = pd.read_csv(output_file)
                else:
                    benchmark_pd["collision"] = None
                    benchmark_pd["reached_goal"] = None
                    benchmark_pd["average_velocity"] = None
                    benchmark_pd["path_length"] = None
                    benchmark_pd["trajectory_time"] = None

                # start interface once per planner
                ok = self.start_launch(
                    name="interface",
                    launch_file=Planner_params[planner][Launch_Args.interface_launch],
                    args={"vel_topic": f"{self.benchmark_vel_topic}"},
                )

                if not ok:
                    rospy.logerr("Failed to start interface, skipping planner")
                    continue

                for i in range(len(benchmark_pd)):
                    try:
                        if self.resume:
                            if benchmark_pd.loc[i, "trajectory_time"] is not None:
                                continue

                        # reset flags before each run
                        self.collision = False
                        self.toppled = False
                        self.position_array = np.array([])
                        self.velocity_array = np.array([])
                        # self.reached_goal = False
                        # self.error = False

                        start_x = float(benchmark_pd["start_x"].iloc[i])
                        start_y = float(benchmark_pd["start_y"].iloc[i])
                        goal_x = float(benchmark_pd["goal_x"].iloc[i])
                        goal_y = float(benchmark_pd["goal_y"].iloc[i])

                        gazebo_x, gazebo_y = self.get_gazebo_start(start_x, start_y, translation)

                        ok = self.start_launch(
                            "pedsim",
                            launch_file=Planner_params[planner][Launch_Args.pedsim_launch],
                            args={
                                "gui": self.gui,
                                f"{Launch_Args.map_file.name}": f"{launch_args[Launch_Args.map_file]}",
                                f"{Launch_Args.world_name.name}": f"{launch_args[Launch_Args.world_name]}",
                                f"{Launch_Args.scene_file.name}": f"{launch_args[Launch_Args.scene_file]}",
                                f"{Launch_Args.pose_initial_x.name}": f"{gazebo_x}",
                                f"{Launch_Args.pose_initial_y.name}": f"{gazebo_y}",
                                f"{Launch_Args.initial_pose_x.name}": f"{start_x}",
                                f"{Launch_Args.initial_pose_y.name}": f"{start_y}",
                                f"{Launch_Args.initial_pose_a.name}": "0.0",
                            },
                        )

                        if not ok:
                            rospy.logerr("pedsim failed to start; attempting to continue to next iteration")
                            # ensure no leftover process
                            self.stop_launch("pedsim")
                            self.kill_gazebo()

                            rospy.sleep(5)

                            continue

                        rospy.sleep(5)

                        self.attempt_localisation()

                        rospy.sleep(10)

                        # publish goal
                        self.publish_goal(goal_x, goal_y)
                        self.new_goal_test = True

                        start_time = time.perf_counter()
                        self.reached_goal = False
                        self.skip_requested = False

                        # wait for collision or goal
                        while not (self.collision or self.reached_goal or self.skip_requested):
                            # reached_goal = self.check_distance(goal_x, goal_y)

                            rospy.sleep(0.1)
                            # print(self.collision, self.reached_goal)

                        trajectory_time = time.perf_counter() - start_time

                        if self.skip_requested:
                            print("Skipped")

                        else:
                            if self.reached_goal:
                                rospy.loginfo(f"Goal reached within tolerance!")

                            self.new_goal_test = False

                            print(self.get_avg_velocity(), self.get_path_length(), trajectory_time)
                            print("Saving results")
                            benchmark_pd.loc[i, "collision"] = self.collision
                            benchmark_pd.loc[i, "reached_goal"] = self.reached_goal
                            benchmark_pd.loc[i, "average_velocity"] = round(self.get_avg_velocity(), 2)
                            benchmark_pd.loc[i, "path_length"] = round(self.get_path_length(), 2)
                            benchmark_pd.loc[i, "trajectory_time"] = round(trajectory_time, 2)

                            benchmark_pd.to_csv(output_file, index=False)

                        rospy.sleep(1.0)  # let things settle

                        # stop pedsim and let topics tear down

                        self.stop_launch(name="pedsim")
                        self.kill_gazebo()

                        # self.publish_goal(start_x, start_y)

                        # allow extra time for Gazebo to release resources
                        rospy.sleep(10.0)

                    except Exception as e:
                        rospy.logerr(f"Error in planner loop {planner}: {e}")
                        self.error = True

                # finally:
                # ensure interface is cleaned up at end of planner
                self.stop_launch(name="interface")

                benchmark_pd.to_csv(output_file, index=False)

    def publish_goal(self, x, y):
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = rospy.Time.now()

        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = 0

        pose.pose.orientation.x = 0
        pose.pose.orientation.y = 0
        pose.pose.orientation.z = 0
        pose.pose.orientation.w = 1

        self.pub_goal.publish(pose)

    def publish_planner_vel(self, msg: Twist):
        self.received_vel = True

        if self.new_goal_test:
            self.current_linear_vel = msg.linear.x
            self.pub_vel.publish(msg)


if __name__ == "__main__":
    rospy.init_node("benchmarking_node", log_level=rospy.ERROR)

    bench = Benchmark()

    bench.test()

    rospy.on_shutdown(bench.stop_all)
    # rospy.sleep(10.0)  # run for 10s
    while not rospy.is_shutdown and bench.error:
        rospy.spin()

    # bench.stop_launch("pedsim")
    rospy.loginfo("Done.")
