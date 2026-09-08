import argparse
import os

import lightning as L
import torch
from dotenv import load_dotenv
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    TQDMProgressBar,
)
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.tuner import Tuner

import wandb
from flownav.helpers.dataset import FlowDataModule
from flownav.models.scoring_function import TrajectorySelector


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Trajectory Selector Model")
    
    parser.add_argument("--data_dir", type=str,
                        default="data/processed",
                        help="Root directory of the processed dataset.")
    parser.add_argument("--stats_path", type=str,
                        default=None,
                        help="Path to the normalization_stats.pt file (defaults to <data_dir>/normalization_stats.pt).")
    parser.add_argument("--flow_model_path", type=str,
                        default=None,
                        help="Path to the pre-trained Flow generator checkpoint.")

    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for training.")
    parser.add_argument("--max_epochs", type=int, default=200, help="Maximum number of training epochs.")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of workers for the dataloader.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate.")
    parser.add_argument("--num_coeffs", type=int, default=11, help="Number of coefficients per trajectory.")
    parser.add_argument("--goal_in_dim", type=int, default=1,
                        help="Input dimension of goal heading (1 for scalar, 2 for vector).")
    
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs to use.")
    parser.add_argument("--overfit", action="store_true", help="Overfit on a single batch for debugging.")
    parser.add_argument("--project", type=str, default="flownav-selector", help="WandB project name.")
    parser.add_argument("--name", type=str, default=None, help="Custom name for the WandB run.")
    parser.add_argument("--resume", type=str, default=None, help="Path to a checkpoint to resume training from.")
    
    return parser.parse_args()


def main():
    load_dotenv()
    args = parse_args()

    if args.stats_path is None:
        args.stats_path = os.path.join(args.data_dir, "normalization_stats.pt")

    if args.flow_model_path is None:
        raise SystemExit(
            "--flow_model_path is required: pass the pre-trained Flow generator checkpoint "
            "(e.g. flownav/checkpoints/final/filtered_dynamic_7.ckpt)"
        )

    if os.getenv("WANDB_API_KEY"):
        wandb.login(key=os.getenv("WANDB_API_KEY"))
    else:
        print("[Warning] WANDB_API_KEY not found. Using anonymous WandB mode.")
        wandb.login(anonymous="must")

    dm = FlowDataModule(
        data_dir=args.data_dir,
        stats_path=args.stats_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    
    model = TrajectorySelector(
        flow_model_path=args.flow_model_path,
        lr=args.lr,
        num_coeffs=args.num_coeffs,
        num_traj=20
    )

    num_params = sum(p.numel() for p in model.scorer.parameters() if p.requires_grad)
    print(f"Trainable Scorer Parameters: {num_params / 1e6:.2f}M")

    run_name = args.name or f"selector-run-{len(os.listdir('wandb')) if os.path.exists('wandb') else 0}"
    wandb_logger = WandbLogger(project=args.project, name=run_name, log_model="all")

    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        dirpath=f"checkpoints/{run_name}",
        filename="best-selector-{epoch:02d}-{val_loss:.2f}",
        save_top_k=1,
        mode="min",
    )
    
    callbacks = [
        checkpoint_callback,
        LearningRateMonitor(logging_interval="epoch"),
        TQDMProgressBar(),
    ]

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        devices=args.gpus,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        callbacks=callbacks,
        logger=wandb_logger,
        overfit_batches=1 if args.overfit else 0,
    )

    print("Finding optimal learning rate...")
    tuner = Tuner(trainer)
    # lr_finder = tuner.lr_find(model, datamodule=dm, num_training=100)
    suggested_lr = 3e-4
    print(f"Suggested LR: {suggested_lr}")
    model.hparams.lr = suggested_lr 

    # fig = lr_finder.plot(suggest=True)
    # fig_path = f"lr_finder_{run_name}.png"
    # fig.savefig(fig_path)
    # wandb_logger.experiment.log({"LR Finder Plot": wandb.Image(fig_path)})

    print(f"Starting training with LR: {model.hparams.lr:.6f}")
    trainer.fit(model, datamodule=dm, ckpt_path=args.resume)

    wandb.finish()


if __name__ == "__main__":
    main()
