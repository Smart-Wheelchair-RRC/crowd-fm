import argparse
import os

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split


def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = batch[0].keys()
    collated_batch = {}
    for key in keys:
        collated_batch[key] = torch.stack([item[key] for item in batch])
    return collated_batch

class CustomFlowDataset(Dataset):
    """
    This dataset is designed to work with a structure where a root directory contains
    multiple "bag" subdirectories...
    """

    def __init__(self, root_dir: str, stats: dict = None, viewing_angle_deg: float = 120.0, max_viewing_distance: float = 30.0, max_pcd_points:int = 500):
        """
        Args:
            root_dir (str): The root directory containing the bag subdirectories.
            stats (dict, optional): A dictionary with pre-computed normalization stats.
        """
        super().__init__()
        self.root_dir = root_dir
        self.samples = []
        self.stats = stats  
        print(f"Scanning for data bags in {self.root_dir}...")
        bag_dirs = sorted([d.path for d in os.scandir(root_dir) if d.is_dir()])
        if not bag_dirs:
            raise FileNotFoundError(f"No subdirectories (bags) found in: {root_dir}")

        self.viewing_angle_rad = np.deg2rad(viewing_angle_deg)
        self.max_distance = max_viewing_distance
        self.max_pcd_points = max_pcd_points

        for bag_path in bag_dirs:
            ref_file_path = os.path.join(bag_path, "goal_position.npy")
            if os.path.exists(ref_file_path):
                try:
                    num_timesteps = len(np.load(ref_file_path))
                    for timestep_idx in range(num_timesteps):
                        self.samples.append((bag_path, timestep_idx))
                except Exception as e:
                    print(f"Warning: Could not process {ref_file_path}. Skipping bag. Error: {e}")
            else:
                print(f"Warning: Reference file 'goal_position.npy' not found in {bag_path}. Skipping bag.")

        if not self.samples:
            raise RuntimeError("Failed to load any valid samples from the dataset directory.")

        print(f"Found {len(self.samples)} total samples across {len(bag_dirs)} bags.")

    def __len__(self) -> int:
        return len(self.samples)

    # Filter Point Clouds to create an FOV
    def _filter_pcd(self, pcd_raw):
        distances = np.linalg.norm(pcd_raw[:, :2], axis=1)
        distance_mask = distances <= self.max_distance
        pcd_within_distance = pcd_raw[distance_mask]
        pcd_in_front = pcd_within_distance[pcd_within_distance[:, 0] > 0]
        
        if pcd_in_front.shape[0] > 0:
            angles = np.arctan2(pcd_in_front[:, 1], pcd_in_front[:, 0])
            half_angle = self.viewing_angle_rad / 2.0
            angle_mask = (angles >= -half_angle) & (angles <= half_angle)
            pcd = pcd_in_front[angle_mask]
        else:
            pcd = np.empty((0, pcd_raw.shape[1]), dtype=pcd_raw.dtype)

        num_points = pcd.shape[0]
        num_features = pcd_raw.shape[1]

        if num_points > self.max_pcd_points:
            # Too many points, randomly sample to truncate
            indices = np.random.choice(num_points, self.max_pcd_points, replace=False)
            pcd_processed = pcd[indices]
        elif num_points < self.max_pcd_points:
            # Not enough points, pad with zeros
            padding_needed = self.max_pcd_points - num_points
            padding = np.zeros((padding_needed, num_features), dtype=pcd.dtype)
            pcd_processed = np.concatenate([pcd, padding], axis=0)
        else: # num_points == self.max_pcd_points
            pcd_processed = pcd
        
        return pcd_processed
    
    # Normalize Input Data
    def _normalize(self, sample: dict) -> dict:
        
        """Applies normalization using the pre-computed stats. 
        Normalization Stats must be computed beforehand for the entire dataset."""
        
        if not self.stats:
            return sample

        # Min-Max scale coordinates to [-1, 1]
        pcd_min = self.stats['pcd_min']
        pcd_max = self.stats['pcd_max']
        sample['pcd'] = 2 * (sample['pcd'] - pcd_min) / (pcd_max - pcd_min + 1e-8) - 1

        goal_min = self.stats['goal_pos_min']
        goal_max = self.stats['goal_pos_max']
        sample['goal_pos'] = 2 * (sample['goal_pos'] - goal_min) / (goal_max - goal_min + 1e-8) - 1

        # Standardize Bernstein coefficients
        primals_mean = self.stats['primals_mean']
        primals_std = self.stats['primals_std']
        sample['primals'] = (sample['primals'] - primals_mean) / (primals_std + 1e-8)
        
       # Standardize Elite Bernstein Coefficients
        if 'elite_primals_mean' in self.stats and 'elite_primals_std' in self.stats:
            elite_primals_mean = self.stats['elite_primals_mean']
            elite_primals_std = self.stats['elite_primals_std']
            sample['elite_primals'] = (sample['elite_primals'] - elite_primals_mean) / (elite_primals_std + 1e-8)
        
        # Standardize dynamic obstacles
        dyn_obs_mean = self.stats['dynamic_obs_mean']
        dyn_obs_std = self.stats['dynamic_obs_std']
        sample['dynamic_obstacles'] = (sample['dynamic_obstacles'] - dyn_obs_mean) / (dyn_obs_std + 1e-8)

        # Normalize heading to goal to [-1, 1] by dividing by pi
        sample['heading_to_goal'] = sample['heading_to_goal'] / np.pi
        
        return sample

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:

        bag_path, timestep_idx = self.samples[idx]

        # Data Loaded from Dataset Folder
        occupancy_map = np.load(os.path.join(bag_path, "occupancy_map.npy"))[timestep_idx] # [1, map_w, map_h]
        goal_pos = np.load(os.path.join(bag_path, "goal_position.npy"))[timestep_idx] # [2,]
        primals= np.load(os.path.join(bag_path, "best_priest_coefficients.npy"))[timestep_idx] # [order+1, 2]
        elite_primals = np.load(os.path.join(bag_path, "elite_priest_coefficients.npy"))[timestep_idx] # [num_traj, order+1, 2]
        pcd_raw = np.load(os.path.join(bag_path, "point_cloud.npy"))[timestep_idx] # [max_points, 2]
        dynamic_obs_metadata = np.load(os.path.join(bag_path, "dynamic_obstacle_metadata.npy"))[timestep_idx] # [max_dyn_obs, 5(id,x,y,vx,vy)]
        # expert_primals = np.load(os.path.join(bag_path, "expert_bernstein_coefficients.npy"))[timestep_idx]

        pcd_processed = self._filter_pcd(pcd_raw) #[max_filtered_points, 2]

        heading_to_goal = np.arctan2(goal_pos[1], goal_pos[0]) # [1,]

        sample = {
            "bev": torch.from_numpy(occupancy_map).float(),
            "pcd": torch.from_numpy(pcd_processed).float(),
            "goal_pos": torch.from_numpy(goal_pos).float(),
            "dynamic_obstacles": torch.from_numpy(dynamic_obs_metadata).float(),
            "heading_to_goal": torch.tensor([heading_to_goal], dtype=torch.float32),
            "primals": torch.from_numpy(primals.T).float(),
            "elite_primals": torch.from_numpy(elite_primals.T).float(),
            # "expert_primals": torch.from_numpy(expert_primals).T.float(),
        }
        
        # return self._normalize(sample)
        return sample

class FlowDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        stats_path: str, 
        batch_size: int = 32,
        num_workers: int = 4,
        val_split: float = 0.1,
        seed: int = 42,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.stats_path = stats_path  
        self.batch_size = batch_size
        self.num_workers = num_workers if torch.cuda.is_available() else 0
        self.val_split = val_split
        self.seed = seed
        self.train_set = None
        self.val_set = None
        self.stats = None  

    def setup(self, stage: str | None = None):
        if self.stats is None:
            if not os.path.exists(self.stats_path):
                raise FileNotFoundError(f"Statistics file not found at: {self.stats_path}")
            print(f"Loading normalization stats from {self.stats_path}")
            self.stats = torch.load(self.stats_path)

        full_dataset = CustomFlowDataset(root_dir=self.data_dir, stats=self.stats)

        val_size = int(len(full_dataset) * self.val_split)
        train_size = len(full_dataset) - val_size
        
        self.train_set, self.val_set = random_split(
            full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(self.seed),
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sanity check for the FlowDataModule.")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/processed",
        help="Path to the root directory of your processed dataset.",
    )

    parser.add_argument(
        "--stats_path",
        type=str,
        default=None,
        help="Path to the pre-computed normalization statistics file (defaults to <data_dir>/normalization_stats.pt).",
    )
    args = parser.parse_args()

    if args.stats_path is None:
        args.stats_path = os.path.join(args.data_dir, "normalization_stats.pt")

    print("--- Running DataModule Sanity Check ---")
    print(f"Using dataset from: {args.data_dir}")
    print(f"Using stats from: {args.stats_path}")
    
    try:
        data_module = FlowDataModule(
            data_dir=args.data_dir,
            stats_path=args.stats_path, 
            batch_size=16,
            num_workers=0,
        )
        data_module.setup("fit")
        print("\nSuccessfully initialized DataModule. Run the full check to verify shapes.")

    except Exception as e:
        print(f"\n An unexpected error occurred: {e}")