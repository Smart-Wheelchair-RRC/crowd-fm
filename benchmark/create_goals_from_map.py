#!/usr/bin/env python3
import rospy
import random
import numpy as np
import csv
import os
from nav_msgs.msg import OccupancyGrid
from scipy.ndimage import grey_dilation


def inflate_map(occ_grid, resolution, radius):
    """Inflate obstacles by robot radius."""
    cells = int(radius / resolution)
    structure = np.ones((2 * cells + 1, 2 * cells + 1))
    occ_binary = (occ_grid == 100).astype(np.uint8)
    inflated = grey_dilation(occ_binary, footprint=structure)
    inflated_map = occ_grid.copy()
    inflated_map[inflated > 0] = 100
    return inflated_map


def cell_to_world(cell, origin, resolution):
    """Convert grid cell (row,col) to world coordinates (x,y) in meters."""
    y, x = cell
    wx = origin[0] + (x + 0.5) * resolution  # center of cell
    wy = origin[1] + (y + 0.5) * resolution
    return (wx, wy)


def sample_points(occ_grid, origin, resolution, n, min_dist=10.0):
    """
    Sample N start–goal pairs from free cells (real-world coordinates),
    ensuring each pair is at least min_dist meters apart.
    """
    free_cells = np.argwhere(occ_grid == 0)
    if len(free_cells) < 2:
        rospy.logwarn("Not enough free space for sampling")
        return []

    sampled_pairs = []
    attempts = 0
    max_attempts = n * 50  # safeguard against infinite loop

    while len(sampled_pairs) < n and attempts < max_attempts:
        attempts += 1
        start_idx, goal_idx = random.sample(range(len(free_cells)), 2)
        start = cell_to_world(free_cells[start_idx], origin, resolution)
        goal = cell_to_world(free_cells[goal_idx], origin, resolution)

        dist = np.hypot(goal[0] - start[0], goal[1] - start[1])
        if dist >= min_dist:
            sampled_pairs.append((start, goal))

    if len(sampled_pairs) < n:
        rospy.logwarn(f"Only generated {len(sampled_pairs)} pairs (requested {n}) with min_dist={min_dist}")

    return sampled_pairs


if __name__ == "__main__":
    rospy.init_node("map_sampler")

    robot_radius = rospy.get_param("~robot_radius", 1.2)  # meters
    num_pairs = rospy.get_param("~num_pairs", 25)
    csv_file = rospy.get_param(
        "~csv_file",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "goal_points", "freiburg.csv"),
    )
    min_dist = rospy.get_param("~min_dist", 10.0)

    rospy.loginfo("Waiting for /map ...")
    msg = rospy.wait_for_message("/map", OccupancyGrid)

    occ_map = np.array(msg.data).reshape((msg.info.height, msg.info.width))
    resolution = msg.info.resolution
    origin = (msg.info.origin.position.x, msg.info.origin.position.y)

    rospy.loginfo(f"Received map: {msg.info.width}x{msg.info.height}, resolution={resolution}")

    inflated = inflate_map(occ_map, resolution, robot_radius)
    start_goals = sample_points(inflated, origin, resolution, num_pairs, min_dist)

    rospy.loginfo(f"Generated {len(start_goals)} start-goal pairs")

    # Save to CSV in real-world coordinates
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start_x", "start_y", "goal_x", "goal_y"])
        for s, g in start_goals:
            writer.writerow([s[0], s[1], g[0], g[1]])

    rospy.loginfo(f"Saved start-goal pairs to {csv_file}")
