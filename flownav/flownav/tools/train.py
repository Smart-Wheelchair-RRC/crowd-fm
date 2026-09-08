import argparse
import os

import lightning as L
import torch
import wandb
from dotenv import load_dotenv
from lightning.pytorch.callbacks import (
    Callback,
    LearningRateMonitor,
    ModelCheckpoint,
    TQDMProgressBar,
)
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.tuner import Tuner

from flownav.helpers.dataset import FlowDataModule
from flownav.models.flow import Flow


def parse_args():
    """Parses command-line arguments for the training script."""
    parser = argparse.ArgumentParser(description="Train the Flow Navigation Model")
    
    parser.add_argument(
        "--data_dir", 
        type=str, 
        default="data/processed", 
        help="Root directory of the processed dataset."
    )
    
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training.")
    parser.add_argument("--max_epochs", type=int, default=200, help="Maximum number of training epochs.")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of workers for the dataloader.")
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs to use.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate.")
    parser.add_argument("--overfit", action="store_true", help="Overfit on a single batch for debugging.")
    parser.add_argument("--project", type=str, default="flownav", help="WandB project name.")
    parser.add_argument("--name", type=str, default=None, help="Custom name for the WandB run.")
    parser.add_argument("--resume", type=str, default=None, help="Path to a checkpoint to resume training from.")
    
    return parser.parse_args()


def get_wandb_run_name(log_dir: str = "wandb"):
    """Generates a sequential run name (run0, run1, ...) for WandB."""
    os.makedirs(log_dir, exist_ok=True)
    existing_runs = [f for f in os.listdir(log_dir) if f.startswith("run-")]
    next_run_index = len(existing_runs)
    return f"run-{next_run_index}"

# Clear CUDA cache after every epoch
class ClearCacheCallback(Callback): 
    def on_train_epoch_end(self, trainer, pl_module):
        torch.cuda.empty_cache()  


def main():

    load_dotenv() 

    USE_PCD: bool = True

    if os.getenv("WANDB_API_KEY"):
        wandb.login(key=os.getenv("WANDB_API_KEY"))
    else:
        print("[Warning] WANDB_API_KEY not found. Using anonymous WandB mode.")
        wandb.login(anonymous="must")

    args = parse_args()

    dm = FlowDataModule(
        data_dir=args.data_dir,
        stats_path=os.path.join(args.data_dir, "normalization_stats.pt"),
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    model = Flow(lr=args.lr, use_pcd= USE_PCD, gen_KL_div=False, use_ot=False)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {num_params / 1e6:.2f}M")

    run_name = args.name or get_wandb_run_name()
    wandb_logger = WandbLogger(
        project=args.project,
        name=run_name,
        log_model="all", 
    )

    checkpoint_callback = ModelCheckpoint(
        monitor="val/loss",
        dirpath=f"checkpoints/{run_name}",
        filename="best-model-{epoch:02d}-{val/loss:.2f}",
        save_top_k=1,
        mode="min",
    )
    
    callbacks = [
        checkpoint_callback,
        LearningRateMonitor(logging_interval="epoch"),
        TQDMProgressBar(),
        ClearCacheCallback(),
    ]

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        devices=args.gpus,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        precision="16-mixed", # 16 Mixed Precision for training speed up. Uncomment for default FP-32.
        callbacks=callbacks,
        logger=wandb_logger,
        overfit_batches=1 if args.overfit else 0,
    )

    print("Finding optimal learning rate...")
    tuner = Tuner(trainer)

    # Overriding KL step to enable LR Finder
    use_KL_div = model.use_KL_div
    model.use_KL_div = False
    # lr_finder = tuner.lr_find(model, datamodule=dm, num_training=100)
    if use_KL_div:
        model.use_KL_div = True
    
    # fig = lr_finder.plot(suggest=True)
    suggested_lr = 3e-5
    print(f"Suggested LR: {suggested_lr}")
    model.hparams.lr = suggested_lr 
    
    # wandb_logger.log_image(key="LR Finder Plot", images=[fig])

    print(f"Starting training with LR: {model.hparams.lr:.6f}")
    trainer.fit(model, datamodule=dm, ckpt_path=args.resume)

    wandb.finish()


if __name__ == "__main__":
    main()
