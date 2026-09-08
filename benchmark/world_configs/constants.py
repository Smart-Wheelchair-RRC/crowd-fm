import os
from enum import Enum, auto


class Planners(Enum):
    flownav = auto()
    crowdsurfer = auto()


class Worlds(Enum):
    cumberland = auto()
    freiburg = auto()


class Launch_Args(Enum):
    pedsim_launch = auto()
    interface_launch = auto()
    translation = auto()
    goals_file = auto()
    scene_file = auto()
    world_name = auto()
    map_file = auto()
    pose_initial_x = auto()
    pose_initial_y = auto()
    initial_pose_x = auto()
    initial_pose_y = auto()
    initial_pose_a = auto()


# Root of this repository (the crowd_fm catkin package)
PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BENCHMARK_DIR = os.path.join(PKG_ROOT, "benchmark")

# Sibling packages in the catkin workspace (pedsim_ros_with_gazebo, robot_gazebo,
# CrowdSurfer) are resolved relative to the workspace src/ directory.
# Override with the CROWD_FM_WS_SRC environment variable if your layout differs.
WS_SRC = os.environ.get("CROWD_FM_WS_SRC", os.path.abspath(os.path.join(PKG_ROOT, "..")))

WORLD_params = {
    Worlds.cumberland: {
        Launch_Args.translation: [4.0, 8.0],
        Launch_Args.goals_file: os.path.join(BENCHMARK_DIR, "goal_points", "cumberland.csv"),
        Launch_Args.scene_file: os.path.join(
            WS_SRC, "pedsim_ros_with_gazebo", "pedsim_simulator", "scenarios", "cumberland.xml"
        ),
        Launch_Args.world_name: os.path.join(
            WS_SRC, "pedsim_ros_with_gazebo", "pedsim_gazebo_plugin", "worlds", "cumberland.world"
        ),
        Launch_Args.map_file: os.path.join(
            WS_SRC, "robot_gazebo", "maps", "gazebo_cumberland", "gazebo_cumberland.yaml"
        ),
    },
    Worlds.freiburg: {
        Launch_Args.translation: [3.0, 17.0],
        Launch_Args.goals_file: os.path.join(BENCHMARK_DIR, "goal_points", "freiburg.csv"),
        Launch_Args.scene_file: os.path.join(
            WS_SRC, "pedsim_ros_with_gazebo", "pedsim_simulator", "scenarios", "freiburg", "freiburg_25.xml"
        ),
        Launch_Args.world_name: os.path.join(
            WS_SRC, "pedsim_ros_with_gazebo", "pedsim_gazebo_plugin", "worlds", "freiburg.world"
        ),
        Launch_Args.map_file: os.path.join(
            WS_SRC, "robot_gazebo", "maps", "gazebo_freiburg", "gazebo_freiburg.yaml"
        ),
    },
}

Planner_params = {
    Planners.flownav: {
        Launch_Args.pedsim_launch: os.path.join(PKG_ROOT, "launch", "pedsim_nav.launch"),
        Launch_Args.interface_launch: os.path.join(PKG_ROOT, "launch", "ros_interface.launch"),
    },
    Planners.crowdsurfer: {
        Launch_Args.pedsim_launch: os.path.join(WS_SRC, "CrowdSurfer", "launch", "global_nav.launch"),
        Launch_Args.interface_launch: os.path.join(WS_SRC, "CrowdSurfer", "launch", "ros_interface.launch"),
    },
}
