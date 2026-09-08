import matplotlib.pyplot as plt
import torch
import numpy as np


def visualize(results, save_path="inference.png"):
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    axes = axes.flatten()

    for env_idx, result in enumerate(results):
        ax = axes[env_idx]
        ax.set_aspect("equal")
        ax.grid(visible=True, linewidth=0.3, alpha=0.7)

        # ax.scatter(
        #     result["pcd_viz"][:, 0], result["pcd_viz"][:, 1], s=20, c="gray", alpha=0.6
        # )

        bev = result["bev"].cpu().squeeze()
        # bev = np.rot90(bev, k=2)
        ax.imshow(
            bev,
            cmap="gray",
            origin="lower",
            extent=[-5, 5, -5, 5],  # align with real-world coordinates
            alpha=0.5,
        )

        ax.plot(
            result["traj_gt_waypoints"][0] + result["start"][0],
            result["traj_gt_waypoints"][1] + result["start"][1],
            "k-",
            lw=5,
            label="GT",
        )

        for i, traj_coords in enumerate(result["traj_pred_waypoints"]):
            ax.plot(
                traj_coords[0] + result["start"][0],
                traj_coords[1] + result["start"][1],
                f"C{i}",
                lw=1.5,
                alpha=0.8,
            )

        ax.scatter([result["start"][0]], [result["start"][1]], s=200, c="red")
        ax.scatter([result["goal"][0]], [result["goal"][1]], s=200, c="green", marker="X")

        ax.set_title(f"Sample Idx {result['sample_idx']}")
        ax.legend()
        # print(f"traj: {result['traj_gt_waypoints']}")
        # print(f"traj: {result['traj_pred_waypoints']}")
        # print(f"start: {result['start']}")
        # print(f"goal: {result['goal']}")

    plt.tight_layout()
    plt.savefig(save_path)


def plot_loss_curve(losses, save_path="loss_curve.png"):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    plt.plot(losses, lw=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
