import os

import torch
from torch.utils.data import DataLoader

from flownav.helpers.dataset import CustomFlowDataset

torch.multiprocessing.set_sharing_strategy('file_system')


def compute_normalization_stats(data_dir: str, output_path: str):
    """
    Computes and saves the mean, std, min, and max for the dataset.
    """
    print("Loading dataset to compute normalization stats...")

    dataset = CustomFlowDataset(root_dir=data_dir)
    loader = DataLoader(dataset, batch_size=256, num_workers=4, shuffle=False)

    all_pcd = []
    all_goal_pos = []
    all_primals = []
    all_dynamic_obstacles = []
    all_elite_primals = []

    for batch in loader:
        all_pcd.append(batch['pcd'])
        all_goal_pos.append(batch['goal_pos'])
        all_primals.append(batch['primals'])
        all_dynamic_obstacles.append(batch['dynamic_obstacles'])
        all_elite_primals.append(batch["elite_primals"])
        print(f"Processed {len(all_pcd) * 256}/{len(dataset)} samples...", end='\r')

    pcd_tensor = torch.cat(all_pcd, dim=0)
    goal_pos_tensor = torch.cat(all_goal_pos, dim=0)
    primals_tensor = torch.cat(all_primals, dim=0)
    elite_primals_tensor = torch.cat(all_elite_primals, dim =0)
    dynamic_obs_tensor = torch.cat(all_dynamic_obstacles, dim=0)

    print("Calculating statistics...")

    pcd_tensor_for_min = torch.nan_to_num(pcd_tensor, nan=float('inf'))
    pcd_tensor_for_max = torch.nan_to_num(pcd_tensor, nan=float('-inf'))
    pcd_min_global = torch.min(pcd_tensor_for_min.flatten(0, 1), dim=0)[0]
    pcd_max_global = torch.max(pcd_tensor_for_max.flatten(0, 1), dim=0)[0]


    primals_mean_per_coeff = torch.mean(primals_tensor, dim=0)
    primals_std_per_coeff = torch.std(primals_tensor, dim=0)

    elite_primals_mean_per_coeff = torch.mean(elite_primals_tensor, dim =0)
    elite_primals_std_per_coeff = torch.mean(elite_primals_tensor, dim=0)


    valid_obs_mask = ~torch.isnan(dynamic_obs_tensor).any(dim=-1)
    if valid_obs_mask.any():
        valid_obs_data = dynamic_obs_tensor.flatten(0, 1)[valid_obs_mask.flatten(0, 1)]
        dynamic_obs_mean = torch.mean(valid_obs_data, dim=0)
        dynamic_obs_std = torch.std(valid_obs_data, dim=0)
    else:
        print("Warning: No valid dynamic obstacle data found. Stats will be zero.")
        dynamic_obs_mean = torch.zeros(5)
        dynamic_obs_std = torch.zeros(5)


    stats = {
        'pcd_min': pcd_min_global,
        'pcd_max': pcd_max_global,
        'goal_pos_min': torch.min(goal_pos_tensor, dim=0)[0],
        'goal_pos_max': torch.max(goal_pos_tensor, dim=0)[0],
        'primals_mean': primals_mean_per_coeff,
        'primals_std': primals_std_per_coeff,
        'elite_primals_mean':elite_primals_mean_per_coeff,
        'elite_primals_std' : elite_primals_std_per_coeff,
        'dynamic_obs_mean': dynamic_obs_mean,
        'dynamic_obs_std': dynamic_obs_std,
    }

    torch.save(stats, output_path)
    print(f"\nNormalization statistics saved to {output_path}")
    print("--- Final Statistics ---")
    for key, value in stats.items():
        print(f"'{key}' shape: {value.shape}")
    print(stats) 


if __name__ == "__main__":
    DATASET_DIR = "data/curated/"
    STATS_FILE = os.path.join(DATASET_DIR, "normalization_stats.pt")
    compute_normalization_stats(DATASET_DIR, STATS_FILE)