import argparse
import os
from dataclasses import dataclass

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback

import wandb
from flownav.helpers.bernstein import bernstein
from flownav.helpers.dataset import FlowDataModule
from flownav.helpers.integration import rk2_step, rk4_step
from flownav.helpers.viz import visualize
from flownav.models.flow import Flow


@dataclass
class InferArgs:
   
    checkpoint_path: str = "checkpoints/model.ckpt"
    data_dir: str = "data/processed"
    save_path: str = "results/inference.png"
    device: str = "cuda"
    n_environments_to_viz: int = 4 
    n_samples_per_env: int = 5
    n_steps: int = 16
    use_rk4: bool = False


def load_model(checkpoint_path, device):

    model = Flow.load_from_checkpoint(checkpoint_path, map_location=device)
    model.eval()
    return model.to(device)


def generate_trajectories(model, bev, heading_to_goal, dynamic_obstacles, n_samples, n_steps, step_fn, device):

    batch_size = bev.shape[0]
    time_steps = torch.linspace(0, 1, n_steps + 1, device=device)
    
    # Shape: [n_samples, B, 2, 11]
    predictions = []

    for _ in range(n_samples):
       
        x = torch.randn(batch_size, 2, 11, device=device)

        with torch.inference_mode():
            for t in range(n_steps):
                
                t_start = time_steps[t].reshape(1, 1, 1).expand(batch_size, -1, -1)
                t_end = time_steps[t + 1].reshape(1, 1, 1).expand(batch_size, -1, -1)
                
                x = step_fn(model, bev, heading_to_goal, dynamic_obstacles, x, t_start, t_end)

        pred_coeffs = x.clone().detach()
        predictions.append(pred_coeffs)

    return predictions


def run_inference_logic(model, batch, args: InferArgs):
    """
    Core logic for running inference on a SINGLE BATCH and visualizing the results.
    """
    device = args.device if torch.cuda.is_available() else "cpu"
    model.to(device)
    step_fn = rk4_step if args.use_rk4 else rk2_step

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    for key, val in batch.items():
        batch[key] = val.to(device)

    bev = batch["bev"]
    goal_pos = batch["goal_pos"]
    heading_to_goal = batch["heading_to_goal"]
    traj_gt = batch["traj"]
    dynamic_obstacles = batch["dynamic_obstacles"]
    
    # vel = torch.zeros_like(goal_pos) # Dummy velocity

    # Shape: [n_samples, B, 2, 11]
    pred_coeffs_list_of_batches = generate_trajectories(
        model,
        bev,
        heading_to_goal,
        dynamic_obstacles,
        n_samples=args.n_samples_per_env,
        n_steps=args.n_steps,
        step_fn=step_fn,
        device=device,
    )

    results = []
    P, _, _ = bernstein(model.bernstein_degree, model.bernstein_samples, device="cpu")
    
    num_to_viz = min(args.n_environments_to_viz, bev.shape[0])

    for i in range(num_to_viz):
        traj_pred_waypoints = []
        for sample_batch in pred_coeffs_list_of_batches:
            coeffs = sample_batch[i].unsqueeze(0) # Shape [1, 2, 11]
            traj_coords = torch.matmul(P, coeffs.squeeze(0).cpu().T).T.numpy()
            traj_pred_waypoints.append(traj_coords)

        results.append({
            "bev": bev[i].cpu(),
            "sample_idx": i,
            "traj_gt_waypoints": traj_gt[i].cpu().numpy(),
            "traj_pred_waypoints": traj_pred_waypoints,
            "start": np.array([0.0, 0.0]),
            "goal": goal_pos[i].cpu().numpy(),
        })

    visualize(results, save_path=args.save_path)
    print(f"Inference visualization saved to {args.save_path}")
    return args.save_path


class InferenceCallback(Callback):

    def __init__(self, inference_freq: int = 100):
        super().__init__()
        self.inference_freq = inference_freq

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        epoch = trainer.current_epoch
        if (epoch + 1) % self.inference_freq == 0 or (epoch + 1) == trainer.max_epochs:
            print(f"\nRunning inference for epoch {epoch + 1}...")
            
            val_loader = trainer.datamodule.val_dataloader()

            try:
                batch = next(iter(val_loader))
            except StopIteration:
                print("Validation loader is empty, skipping inference.")
                return

            args = InferArgs(
                n_environments_to_viz=4,
                device=pl_module.device,
                save_path=os.path.join(trainer.log_dir, f"inference_epoch_{epoch+1}.png")
            )

            img_path = run_inference_logic(pl_module, batch, args)

            if trainer.logger and hasattr(trainer.logger.experiment, "log"):
                trainer.logger.experiment.log({
                    f"inference_visualizations/epoch_{epoch+1}": wandb.Image(img_path)
                })
                print(f"Inference image for epoch {epoch + 1} logged to WandB.")


def main():

    parser = argparse.ArgumentParser(description="Run inference on a trained Flow model.")
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/model.ckpt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--save_path", type=str, default="results/inference.png")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n_environments_to_viz", type=int, default=4)
    parser.add_argument("--n_samples_per_env", type=int, default=5)
    parser.add_argument("--n_steps", type=int, default=16)
    parser.add_argument("--use_rk4", action="store_true")
    
    args_namespace, _ = parser.parse_known_args()
    args = InferArgs(**vars(args_namespace))

    dm = FlowDataModule(data_dir=args.data_dir, batch_size=args.n_environments_to_viz, num_workers=0)
    dm.setup()
    loader = dm.val_dataloader()
    
    batch = next(iter(loader))

    model = load_model(args.checkpoint_path, args.device)
    run_inference_logic(model, batch, args)


if __name__ == "__main__":
    main()
