#!/usr/bin/env python3

import rospy
import numpy as np
import torch
import time
import os

from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped, Twist, Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Header, ColorRGBA, Empty
import sensor_msgs.point_cloud2 as pc2
from pedsim_msgs.msg import TrackedPersons
# from tf.transformations import quaternion_from_euler

from flownav.models.flow import Flow
from flownav.models.scoring_function import TrajectorySelector
from flownav.helpers.bernstein import bernstein
from flownav.helpers.inference_functions import generate_trajectories_for_timestep, choose_best_trajectory

try:
    from flownav.navigation.priest import PriestPlanner

    PRIEST_AVAILABLE = True
except ImportError:
    PRIEST_AVAILABLE = False

np.float = np.float64
import ros_numpy

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

# Root of this catkin package (repo root); vendored flownav checkpoints live under
# <pkg_root>/flownav/flownav/checkpoints/final/
PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


class RosInterface:
    def __init__(
        self,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.flow_model_path = rospy.get_param(
            "~flow_model_path",
            os.path.join(PKG_ROOT, "flownav", "flownav", "checkpoints", "final", "filtered_dynamic_7.ckpt"),
        )
        self.score_model_path = rospy.get_param(
            "~score_model_path",
            os.path.join(PKG_ROOT, "flownav", "flownav", "checkpoints", "final", "scoring_best.ckpt"),
        )
        self.goal_topic = rospy.get_param("~goal_topic", "/subgoal")
        self.finalgoal_topic = rospy.get_param("~goal_topic", "/final_goal")
        self.pointcloud2_topic = rospy.get_param("~pointcloud2_topic", "/pointcloud2")
        self.filtered_pcd_topic = rospy.get_param("~filtered_pcd", "/filtered_pcd")
        self.cmdvel_topic = rospy.get_param("~vel_topic", "/mobile_base/commands/velocity")
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")

        self.all_traj_topic = rospy.get_param("~all_trajectories", "/all_trajectories")
        self.path_topic = rospy.get_param("~path_topic", "/best_traj")

        self.robot_base_frame = rospy.get_param("~robot_base_frame", "base_link")

        self.dyn_obs_topic = rospy.get_param("~dyn_obs_topic", "/track_ped")
        self.dyn_obs_radius = rospy.get_param("~dyn_obs_radius", 0.5)
        self.num_dynamic_obstacles = rospy.get_param("~num_dynamic_obstacles", 10)

        self.num_trajectories = rospy.get_param("~num_trajectories", 20)
        self.max_scan_points = rospy.get_param("~max_scan_points", 500)
        self.max_distance = rospy.get_param("~max_distance", 30.0)
        self.max_viewing_angle = rospy.get_param("~max_viewing_angle", 150.0)
        self.num_control_samples = rospy.get_param("~num_control_samples", 30)
        self.use_priest_refinement = rospy.get_param("~use_priest_refinement", True)
        self.use_scoring_function = rospy.get_param("~use_scoring_function", True)
        self.use_cost_guidance = rospy.get_param("~use_cost_guidance", True)

        self.goal_threshold = rospy.get_param("~goal_tolerance", 0.5)

        self.cost_weights = {"goal": 1.0, "smoothness": 0.5, "collision": 8.0}

        self.flow_model = self.load_model(Flow, self.flow_model_path, self.device)
        rospy.loginfo_once(f"FlowNav model loaded to device:{self.device}")

        self.score_model = self.load_model(
            TrajectorySelector, self.score_model_path, self.device, flow_model_path=self.flow_model_path, strict=False
        )
        rospy.loginfo_once(f"Scoring model loaded to device:{self.device}")

        # self.time_horizon = rospy.get_param("~time_horizon", 5)
        P_torch, P_dot_torch, P_ddot_torch = bernstein(
            self.flow_model.traj_duration, self.flow_model.bernstein_samples, device="cpu"
        )
        self.P_np = P_torch.numpy()
        self.P_dot_np = P_dot_torch.numpy()
        self.P_ddot_np = P_ddot_torch.numpy()

        self.load_priest()

        # self.vel = torch.zeros(1, 2).to(self.device)
        self.subgoal = torch.zeros(2).to(self.device)
        self.finalgoal = np.array([0, 0])
        self.heading_to_goal = torch.zeros(1, 1, 1).to(self.device)

        self.reached_goal = True
        self.current_velocity = np.zeros(2)
        self.current_acceleration = np.zeros(2)
        self.last_odom_time = None

        # self.cost_weights = {"goal": 0.3, "smoothness": 0.5, "collision": 1.2}

        self.static_obstacles = torch.zeros(self.max_scan_points, 2).to(self.device)

        self.dynamic_obstacles = torch.zeros(1, self.num_dynamic_obstacles, 5).to(device=self.device)
        # self.dynamic_obstacles[0, :, 0] = torch.arange(10)
        # self.dynamic_obstacles[0, :, 1] = 1000
        # self.dynamic_obstacles[0, :, 2] = 1000

        # self.stop_count = 0
        self.navigation_active = False

        self.best_traj_pub = rospy.Publisher(self.path_topic, Marker, queue_size=10)
        self.pub_cmd_vel = rospy.Publisher(self.cmdvel_topic, Twist, queue_size=10)
        self.all_paths_pub = rospy.Publisher(self.all_traj_topic, MarkerArray, queue_size=1)
        self.filtered_pcd_pub = rospy.Publisher(self.filtered_pcd_topic, PointCloud2, queue_size=1)
        self.goal_reached_pub = rospy.Publisher("/reached_goal", Empty, queue_size=10)

        # self.pcd_sub = rospy.Subscriber("/livox/lidar", PointCloud2, self.pcd_callback)
        self.pcd_sub = rospy.Subscriber(self.pointcloud2_topic, PointCloud2, self.pcd_callback)
        self.goal_sub = rospy.Subscriber(self.goal_topic, PoseStamped, self.goal_callback)
        self.finalgoal_sub = rospy.Subscriber(self.finalgoal_topic, PoseStamped, self.finalgoal_callback)
        self.odom_sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback)
        self.stop_sub = rospy.Subscriber("/stop_planning", Empty, self.stop_callback)
        self.plan_sub = rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.start_planning)

        self.dynamic_sub = rospy.Subscriber(
            self.dyn_obs_topic,
            TrackedPersons,
            self.process_dynamic_obstacles_from_tracked_persons,
        )

        self.warm = False

        rospy.loginfo_once("Planner Initialised")

    def load_priest(self):
        self.priest_planner = None
        if self.use_priest_refinement and PRIEST_AVAILABLE:
            rospy.loginfo("PRIEST refinement is ENABLED.")
            self.priest_planner = PriestPlanner(
                num_dynamic_obstacles=self.num_dynamic_obstacles,
                num_static_obstacles=self.max_scan_points,
                time_horizon=self.flow_model.traj_duration,
                trajectory_length=self.flow_model.bernstein_samples,
                tracking_weight=0.1,
                smoothness_weight=1.2,
                static_obstacle_semi_minor_axis=0.5,
                static_obstacle_semi_major_axis=0.5,
                dynamic_obstacle_semi_minor_axis=0.68,
                dynamic_obstacle_semi_major_axis=0.68,
                num_waypoints=50,
                trajectory_batch_size=self.num_trajectories,
                max_outer_iterations=1,
                max_inner_iterations=13,
                max_velocity=1.2,
                desired_velocity=1.0,
            )
        else:
            if self.use_priest_refinement:
                rospy.logwarn(
                    "PRIEST refinement was enabled, but 'flownav.navigation.priest' could not be imported. Falling back to no refinement."
                )
            else:
                rospy.loginfo("PRIEST refinement is DISABLED.")
            self.use_priest_refinement = False

    def stop_callback(self, msg):
        self.navigation_active = False
        # self.stop_count = 5

    def start_planning(self, msg):
        self.navigation_active = True
        # self.stop_count = 5

    def filter_pcd(self, pcd):
        viewing_angle_rad = torch.deg2rad(torch.tensor(self.max_viewing_angle, dtype=pcd.dtype))
        distances = torch.norm(pcd, dim=1)
        pcd_within_distance = pcd[distances <= self.max_distance]
        pcd_in_front = pcd_within_distance[pcd_within_distance[:, 0] > 0]

        if pcd_in_front.shape[0] > 0:
            angles = torch.atan2(pcd_in_front[:, 1], pcd_in_front[:, 0])
            half_angle = viewing_angle_rad / 2.0
            pcd_filtered = pcd_in_front[(angles >= -half_angle) & (angles <= half_angle)]
        else:
            pcd_filtered = torch.empty((0, 2), dtype=pcd.dtype)

        num_points = pcd_filtered.shape[0]
        if num_points > self.max_scan_points:
            indices = torch.randperm(num_points)[: self.max_scan_points]
            pcd_processed = pcd_filtered[indices]
        elif num_points < self.max_scan_points:
            padding = torch.zeros((self.max_scan_points - num_points, 2), dtype=pcd_filtered.dtype)
            pcd_processed = torch.cat([pcd_filtered, padding], dim=0)
        else:
            pcd_processed = pcd_filtered

        return pcd_processed.to(self.device)

    def odom_callback(self, msg: Odometry):
        current_time = msg.header.stamp
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        new_velocity = np.array([vx, vy])

        if self.last_odom_time is not None:
            dt = (current_time - self.last_odom_time).to_sec()
            if dt > 1e-5:
                self.current_acceleration = (new_velocity - self.current_velocity) / dt

        self.current_velocity = new_velocity
        self.last_odom_time = current_time

    def pcd_callback(self, msg: PointCloud2):
        pcd = torch.from_numpy(self.pointcloud2_to_np_array(msg))
        pcd = pcd[0:2]

        self.static_obstacles = self.filter_pcd(pcd.T)
        # print(self.static_obstacles.shape)

    def pointcloud2_to_np_array(self, msg):
        pc = ros_numpy.point_cloud2.pointcloud2_to_array(msg)
        xyz = np.stack([pc["x"], pc["y"], pc["z"]], axis=0)  # Shape [3, N]
        mask = ~np.isnan(xyz).any(axis=0)  # Optional: remove NaNs
        pc = xyz[:, mask]

        # z = pc[2]
        # mask = (z > self.lidar_z[0]) & (z < self.lidar_z[1])  # keep only inside the range
        # pc = pc[:, mask]
        return pc

    def check_dynamic_obstacle_distance_for_stopping(self, threshold_distance: float = 1.0, num_obstacles: int = 1):
        """
        Heuristic for Stopping the robot in a do-or-die situation.
        """
        current_obstacles = self.dynamic_obstacles.permute(0, 2, 1).cpu().numpy()[-1, 1:3, :]

        if current_obstacles.shape[1] == 0:
            return False

        # Filter out obstacles with negative values
        valid_obstacles = current_obstacles[:, (current_obstacles >= 0).all(axis=0)]
        # print(f"Dynamic Obstacle Position x,y:({valid_obstacles[0]},{valid_obstacles[1]})")

        if valid_obstacles.shape[1] == 0:
            return False

        dist = np.linalg.norm(valid_obstacles, axis=0)
        number_of_obstacles_within_threshold = np.sum(dist <= threshold_distance)

        if number_of_obstacles_within_threshold >= num_obstacles:
            rospy.logwarn("Stopping due to clutter.")
            return True

        return False

    def process_dynamic_obstacles_from_tracked_persons(self, msg: TrackedPersons):
        """
        Converts a TrackedPersons message into a padded tensor.
        Filters for the closest obstacles in front of the robot.
        Feature format: [obs_id, x_pos, y_pos, x_vel, y_vel]
        """
        if msg.header.frame_id != self.robot_base_frame:
            rospy.logwarn_throttle(
                5.0,
                f"Dynamic obstacle TF mismatch. Expected '{self.robot_base_frame}', got '{msg.header.frame_id}'. Ignoring message.",
            )

            num_padding = self.num_dynamic_obstacles
            padding_ids = np.arange(0, num_padding).reshape(num_padding, 1)
            padding_pos = np.full((num_padding, 2), 1000.0)
            padding_vel = np.zeros((num_padding, 2))
            obstacles_np = np.hstack([padding_ids, padding_pos, padding_vel])
            return torch.from_numpy(obstacles_np.astype(np.float32)).unsqueeze(0).to(self.device)

        # Gather all obstacles in front of the robot (x > 0)
        obstacles_in_front = []
        for track in msg.tracks:
            pos_x = track.pose.pose.position.x
            pos_y = track.pose.pose.position.y

            # Check if obstacle's x-position is positive (in the robot's forward direction)
            if pos_x > 0:
                distance = np.sqrt(pos_x**2 + pos_y**2)
                vel_x = track.twist.twist.linear.x
                vel_y = track.twist.twist.linear.y
                obstacle_data = [track.track_id, pos_x, pos_y, vel_x, vel_y]
                obstacles_in_front.append((distance, obstacle_data))

        # Sorting based on distance
        obstacles_in_front.sort(key=lambda obs: obs[0])

        # Select the closest obstacles up to the limit
        num_to_keep = self.num_dynamic_obstacles
        closest_obstacles = [obs[1] for obs in obstacles_in_front[:num_to_keep]]

        obstacles_np = np.array(closest_obstacles, dtype=np.float32)
        num_detected = len(closest_obstacles)

        if num_detected < self.num_dynamic_obstacles:
            num_padding = self.num_dynamic_obstacles - num_detected

            last_id = obstacles_np[-1, 0] if num_detected > 0 else 0
            padding_ids = np.arange(last_id + 1, last_id + 1 + num_padding).reshape(num_padding, 1)

            padding_pos = np.full((num_padding, 2), 1000.0)
            padding_vel = np.zeros((num_padding, 2))

            padding = np.hstack([padding_ids, padding_pos, padding_vel])

            if num_detected > 0:
                obstacles_np = np.vstack([obstacles_np, padding.astype(np.float32)])
            else:
                obstacles_np = padding.astype(np.float32)

        self.dynamic_obstacles = torch.from_numpy(obstacles_np).unsqueeze(0).to(self.device)

    def goal_callback(self, msg: PoseStamped):
        # self.subgoal[0] = 3
        # self.subgoal[1] = 0
        self.subgoal[0] = msg.pose.position.x
        self.subgoal[1] = msg.pose.position.y
        self.heading_to_goal = torch.atan2(self.subgoal[1], self.subgoal[0]).reshape(1, 1, 1)

    def finalgoal_callback(self, msg: PoseStamped):
        self.finalgoal[0] = msg.pose.position.x
        self.finalgoal[1] = msg.pose.position.y
        # self.finalgoal[0] = 3
        # self.finalgoal[1] = 0

    def check_distance(self):
        dist = self.finalgoal[0] ** 2 + self.finalgoal[1] ** 2
        # rospy.loginfo(dist)
        flag = dist <= self.goal_threshold**2
        if flag and not self.reached_goal:
            self.goal_reached_pub.publish()
            rospy.loginfo("Reached Goal")

        self.reached_goal = flag

    def load_model(self, model_class, checkpoint_path, device, **kwargs):
        """Generic function to load a model from a checkpoint."""
        print(f"Loading {model_class.__name__} from: {checkpoint_path}")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found at {checkpoint_path}")
        model = model_class.load_from_checkpoint(checkpoint_path, map_location=device, **kwargs)
        model.eval()
        return model.to(device)

    # def publish_path(self, path_points, publisher, frame="base_link"):
    #     path_msg = Path()
    #     path_msg.header.stamp = rospy.Time.now()
    #     path_msg.header.frame_id = frame

    #     for pt in path_points:
    #         pose = PoseStamped()
    #         pose.header.stamp = rospy.Time.now()
    #         pose.header.frame_id = frame
    #         pose.pose.position.x = pt[0]
    #         pose.pose.position.y = pt[1]
    #         pose.pose.position.z = 0.0

    #         if len(pt) == 3:
    #             # Optional: set orientation if yaw (theta) is provided

    #             quat = quaternion_from_euler(0, 0, pt[2])
    #             pose.pose.orientation.x = quat[0]
    #             pose.pose.orientation.y = quat[1]
    #             pose.pose.orientation.z = quat[2]
    #             pose.pose.orientation.w = quat[3]
    #         else:
    #             # Default orientation
    #             pose.pose.orientation.w = 1.0

    #         path_msg.poses.append(pose)

    #     publisher.publish(path_msg)

    def convert_angle(self, angle):
        angle = np.unwrap(np.array([angle]), discont=np.pi, axis=0, period=6.283185307179586).item()
        return angle

    def get_control_command(self, x_best, y_best):  # dt = 0.1
        xdot_best = np.dot(self.P_dot_np, x_best)
        ydot_best = np.dot(self.P_dot_np, y_best)
        # xddot_best = np.dot(self.P_ddot_np, x_best)
        # yddot_best = np.dot(self.P_ddot_np, y_best)
        vx_control = np.mean(xdot_best[: self.num_control_samples])
        vy_control = np.mean(ydot_best[: self.num_control_samples])
        # ax_control = np.mean(xddot_best[: self.num_control_samples])
        # ay_control = np.mean(yddot_best[: self.num_control_samples])
        norm_v_t = np.sqrt(vx_control**2 + vy_control**2)
        angle_v_t = np.arctan2(vy_control, vx_control)

        zeta = self.convert_angle(0) - self.convert_angle(angle_v_t)
        v_t_control = norm_v_t * np.cos(zeta) * 0.8
        # print("zeta", zeta)

        omega_control = -zeta / (self.num_control_samples * self.flow_model.traj_duration * 0.01)
        return v_t_control, omega_control

    def plan(self):
        # print(self.reached_goal)
        t1 = time.perf_counter()

        self.check_distance()

        # if self.stop_count > 0:
        #     self.stop_count -= 1
        #     self.publish_cmd_vel(0, 0, n_times=2)
        #     return

        if (not self.reached_goal and self.navigation_active) or not self.warm:
            if not self.warm:
                rospy.loginfo_once("Warming Planner")

            self.publish_filtered_pcd()

            static_obs_batch = self.static_obstacles.unsqueeze(0)
            # print(static_obs_batch.shape)

            t2 = time.perf_counter()
            all_predicted_coeffs = generate_trajectories_for_timestep(
                self.flow_model,
                static_obs_batch,
                self.heading_to_goal,
                static_obs_batch,
                self.dynamic_obstacles,
                self.subgoal,
                self.device,
                self.num_trajectories,
                use_guidance=self.use_cost_guidance,
                guidance_scale=0.01,
                cost_weights=self.cost_weights,
            )
            flow_time = time.perf_counter() - t2

            _, scores = self.score_model(
                static_obs=static_obs_batch,
                dynamic_obs=self.dynamic_obstacles,
                heading_to_goal=self.heading_to_goal.squeeze(0),
                goal_pos=self.subgoal,
                candidates=all_predicted_coeffs.unsqueeze(0),
            )

            best_score_scoring_func_torch = torch.argmax(scores.squeeze(0))

            if self.use_priest_refinement and self.priest_planner is not None:
                # rospy.loginfo_throttle(1.0, "Running PRIEST refinement...")
                pcd_np = self.static_obstacles.cpu().numpy()
                valid_pcd_points = pcd_np[np.linalg.norm(pcd_np, axis=1) > 0]

                dyn_obs_np = self.dynamic_obstacles.squeeze(0).cpu().numpy()
                valid_dyn_obs = dyn_obs_np[np.linalg.norm(dyn_obs_np[:, 2:4], axis=1) > 1e-3]

                _, _, _, _, c_x_elite, c_y_elite, _, _, priest_idx, _ = self.priest_planner.run_optimization(
                    initial_x_position=0.0,
                    initial_y_position=0.0,
                    initial_x_velocity=self.current_velocity[0],
                    initial_y_velocity=self.current_velocity[1],
                    initial_x_acceleration=self.current_acceleration[0],
                    initial_y_acceleration=self.current_acceleration[1],
                    goal_x_position=self.subgoal[0].cpu().numpy(),
                    goal_y_position=self.subgoal[1].cpu().numpy(),
                    dynamic_obstacle_x_positions=valid_dyn_obs[:, 0] if valid_dyn_obs.size > 0 else None,
                    dynamic_obstacle_y_positions=valid_dyn_obs[:, 1] if valid_dyn_obs.size > 0 else None,
                    dynamic_obstacle_x_velocities=valid_dyn_obs[:, 2] if valid_dyn_obs.size > 0 else None,
                    dynamic_obstacle_y_velocities=valid_dyn_obs[:, 3] if valid_dyn_obs.size > 0 else None,
                    static_obstacle_x_positions=valid_pcd_points[:, 0] if valid_pcd_points.size > 0 else np.array([]),
                    static_obstacle_y_positions=valid_pcd_points[:, 1] if valid_pcd_points.size > 0 else np.array([]),
                    custom_x_coefficients=all_predicted_coeffs[:, 0, :].cpu().numpy(),
                    custom_y_coefficients=all_predicted_coeffs[:, 1, :].cpu().numpy(),
                )

                all_priest_coeffs = torch.stack(
                    (torch.tensor(np.array(c_x_elite)), torch.tensor(np.array(c_y_elite))), dim=1
                )
                if self.use_scoring_function:
                    final_coeffs = all_priest_coeffs[best_score_scoring_func_torch.item()]
                    best_idx_fm = best_score_scoring_func_torch.item()
                else:
                    final_coeffs = all_priest_coeffs[int(priest_idx)]

            else:
                if self.use_scoring_function:
                    best_idx_fm = best_score_scoring_func_torch
                else:
                    _, best_idx = choose_best_trajectory(
                        self.flow_model, all_predicted_coeffs, self.subgoal, self.static_obstacles, self.cost_weights
                    )
                    best_idx_fm = best_idx

                final_coeffs = all_predicted_coeffs[best_idx_fm]

            best_coeffs_np = final_coeffs.cpu().numpy()
            x_best, y_best = best_coeffs_np[0, :], best_coeffs_np[1, :]

            # self.publish_planned_path(best_coeffs_np)
            self.publish_all_trajectories(
                all_priest_coeffs if self.use_priest_refinement else all_predicted_coeffs.cpu().numpy(),
                int(priest_idx) if self.use_priest_refinement and not self.use_scoring_function else best_idx_fm,
            )

            v, w = self.get_control_command(x_best, y_best)
            # w = np.sign(w) * 0.3 if abs(w) > 0.3 else w
            # print(v, w)
            if self.check_dynamic_obstacle_distance_for_stopping():
                self.publish_cmd_vel(0, 0, n_times=1)
            else:
                self.publish_cmd_vel(v, w, n_times=1)

            if self.warm:
                rospy.loginfo(
                    f"Plan step: {(time.perf_counter() - t1) * 1000:.2f} ms and Flow Step {flow_time * 1000:.2f} ms. Control: v={v:.2f}, w={w:.2f}"
                )

            if not self.warm:
                rospy.loginfo_once("Planner Warmed and Ready")
                self.warm = True

    def publish_cmd_vel(self, v: float = 0, w: float = 0, n_times: int = 3):
        if not self.warm:
            return

        cmd_vel = Twist()
        cmd_vel.linear.x = v
        cmd_vel.angular.z = w

        for i in range(n_times):
            self.pub_cmd_vel.publish(cmd_vel)

    def publish_all_trajectories(self, all_coeffs_np, best_idx):
        if not self.warm:
            return

        """Publishes all generated trajectories as a MarkerArray"""
        marker_array = MarkerArray()

        delete_marker = Marker()
        delete_marker.action = Marker.DELETEALL
        marker_array.markers.append(delete_marker)

        for i, coeffs in enumerate(all_coeffs_np):
            waypoints = np.matmul(self.P_np, coeffs.T)

            marker = Marker()
            marker.header.frame_id = self.robot_base_frame
            marker.header.stamp = rospy.Time.now()
            marker.ns = "trajectories"
            marker.id = i
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.points = [Point(x=p[0], y=p[1], z=0.0) for p in waypoints]

            if i == best_idx:
                marker.color = ColorRGBA(1.0, 0.0, 0.0, 1.0)  # Best RED
                marker.scale.x = 0.04
                self.best_traj_pub.publish(marker)

            marker.scale.x = 0.02
            marker.color = ColorRGBA(0.5, 0.5, 0.5, 0.6)  # Other GREY

            marker_array.markers.append(marker)

        self.all_paths_pub.publish(marker_array)

    def publish_filtered_pcd(self):
        """Publishes the filtered PointCloud2."""

        # Remove zero-padded points before publishing
        if not self.warm:
            return
        pcd_np = self.static_obstacles.cpu().numpy()
        valid_points = pcd_np[np.linalg.norm(pcd_np, axis=1) > 1e-5]

        if valid_points.shape[0] == 0:
            return

        pcd_3d = np.hstack([valid_points, np.zeros((valid_points.shape[0], 1), dtype=np.float32)])

        header = Header(stamp=rospy.Time.now(), frame_id=self.robot_base_frame)
        cloud_msg = pc2.create_cloud_xyz32(header, pcd_3d)
        self.filtered_pcd_pub.publish(cloud_msg)


if __name__ == "__main__":
    rospy.init_node("FlowNav_RosInterface")

    interface = RosInterface()

    rospy.on_shutdown(interface.publish_cmd_vel)

    rate = rospy.Rate(10)
    while not rospy.is_shutdown():
        interface.plan()

        rate.sleep()
