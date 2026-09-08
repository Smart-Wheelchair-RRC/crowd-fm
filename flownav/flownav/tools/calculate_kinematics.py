import os
import numpy as np
import argparse
from tqdm import tqdm

def calculate_kinematics(odom_data: np.ndarray):

    if odom_data.shape[0] < 3:
        print(f"  - Warning: Skipping file with only {odom_data.shape[0]} data points. Need at least 3.")
        return None, None

    num_timesteps = odom_data.shape[0]
    timestamps = odom_data[:, 0]
    positions = odom_data[:, 1:3]  

    
    velocities = np.zeros_like(positions)
    accelerations = np.zeros_like(positions)

    for i in range(1, num_timesteps):
        dt = timestamps[i] - timestamps[i-1]
        
        if dt > 1e-6:
            velocities[i, :] = (positions[i, :] - positions[i-1, :]) / dt

    for i in range(2, num_timesteps):
        dt = timestamps[i] - timestamps[i-1]
        
        if dt > 1e-6:
            accelerations[i, :] = (velocities[i, :] - velocities[i-1, :]) / dt
            
    return velocities, accelerations


def main():

    parser = argparse.ArgumentParser(
        description="""
        A script to post-process odometry data.
        It recursively finds 'odometry.npy' files in a given directory,
        calculates velocity and acceleration, and saves them as
        'velocity.npy' and 'acceleration.npy' in the same subdirectories.
        """,
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        "root_dir",
        type=str,
        default="data/dataset_50_5/train",
        help="The path to the root directory containing the dataset subdirectories."
    )
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.root_dir):
        print(f"Error: The provided path '{args.root_dir}' is not a valid directory.")
        return

    print(f"Starting processing in root directory: {args.root_dir}")
    
    odom_files_to_process = []
    for dirpath, _, filenames in os.walk(args.root_dir):
        if "odometry.npy" in filenames:
            odom_files_to_process.append(os.path.join(dirpath, "odometry.npy"))

    if not odom_files_to_process:
        print("No 'odometry.npy' files found to process.")
        return

    for odom_path in tqdm(odom_files_to_process, desc="Processing odometry files"):
        dir_path = os.path.dirname(odom_path)
        
        try:
            odometry_data = np.load(odom_path)
        except Exception as e:
            print(f"Could not load {odom_path}. Error: {e}")
            continue

        velocities, accelerations = calculate_kinematics(odometry_data)

        if velocities is not None and accelerations is not None:
            velocity_path = os.path.join(dir_path, "velocity.npy")
            acceleration_path = os.path.join(dir_path, "acceleration.npy")
            
            np.save(velocity_path, velocities)
            np.save(acceleration_path, accelerations)
            
    print("\nProcessing complete!")
    print(f"Processed {len(odom_files_to_process)} 'odometry.npy' files.")
    print("Generated 'velocity.npy' and 'acceleration.npy' in the respective subdirectories.")


if __name__ == "__main__":
    main()
