import os
import time
import yaml
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import wandb
except ImportError:
    wandb = None

from dataset.hf_dataset import DINOv2LeRobotDataset
from dataset.ecm2027_hdf5_dataset import ECM2027HDF5Dataset
from models.policy import DINOv2RoboMambaACTPolicy


def compute_kl_divergence(mu, logvar):
    """Compute KL Divergence for CVAE: KL(N(mu, sigma) || N(0, 1))."""
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
    return kl.mean()


def create_action_trajectory_plot(gt_action, pred_action, max_dims=6):
    chunk_size, action_dim = gt_action.shape
    dims_to_plot = min(max_dims, action_dim)
    rows = (dims_to_plot + 2) // 3
    cols = min(dims_to_plot, 3)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.2), dpi=120)
    axes = np.atleast_1d(axes).flatten()

    timesteps = np.arange(chunk_size)
    for i in range(dims_to_plot):
        ax = axes[i]
        ax.plot(timesteps, gt_action[:, i], label="Ground Truth", color="#1f77b4", linewidth=2.0)
        ax.plot(timesteps, pred_action[:, i], label="Predicted", color="#d62728", linestyle="--", linewidth=2.0)
        ax.set_title(f"Action Dim {i}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Chunk Step", fontsize=8)
        ax.set_ylabel("Normalized Action", fontsize=8)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, linestyle=":", alpha=0.6)

    for j in range(dims_to_plot, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    return fig


def create_dimension_error_bar_plot(per_dim_l1):
    action_dim = len(per_dim_l1)
    fig, ax = plt.subplots(figsize=(max(8, action_dim * 0.4), 4.0), dpi=120)
    indices = np.arange(action_dim)

    ax.bar(indices, per_dim_l1, color="#2ca02c", edgecolor="#1b611b", alpha=0.85)
    ax.set_title("Per-Dimension Action L1 Reconstruction Error", fontsize=11, fontweight="bold")
    ax.set_xlabel("Action Dimension Index", fontsize=9)
    ax.set_ylabel("Mean L1 Error", fontsize=9)
    ax.set_xticks(indices)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    max_idx = int(np.argmax(per_dim_l1))
    ax.annotate(
        f"Peak: Dim {max_idx} ({per_dim_l1[max_idx]:.3f})",
        xy=(max_idx, per_dim_l1[max_idx]),
        xytext=(max_idx, per_dim_l1[max_idx] * 1.15),
        arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=4),
        fontsize=8,
        ha="center",
    )

    plt.tight_layout()
    return fig


def train():
    parser = argparse.ArgumentParser(description="Portable Modality-Split Dual-Planner RoboMamba-DINO-ACT Training")
    default_cfg = "config_rtx5090.yaml" if os.path.exists(os.path.join(os.path.dirname(__file__), "config_rtx5090.yaml")) else "config.yaml"
    parser.add_argument("--config", type=str, default=default_cfg, help="Path to YAML config file")
    parser.add_argument("--data_dir", type=str, default=None, help="Directory of unpacked galbot_success.hdf5 episodes (overrides config)")
    parser.add_argument("--dataset_type", type=str, default=None, choices=["hdf5", "lerobot"], help="Override dataset loader type")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size for target GPU VRAM")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override base learning rate")
    parser.add_argument("--num_workers", type=int, default=None, help="Override DataLoader worker count")
    parser.add_argument("--max_episodes", type=int, default=None, help="Limit number of HDF5 episodes loaded")
    parser.add_argument("--save_dir", type=str, default=None, help="Override checkpoint output directory")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt) to resume training from")
    parser.add_argument("--no_wandb", action="store_true", help="Disable Weights & Biases logging (recommended on fresh offline PCs)")
    args, _ = parser.parse_known_args()

    cfg_path = args.config
    if not os.path.isabs(cfg_path):
        cfg_path = os.path.join(os.path.dirname(__file__), cfg_path)

    print(f"Loading configuration from: {cfg_path}")
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Apply CLI overrides cleanly
    if args.data_dir is not None:
        cfg["dataset"]["data_dir"] = args.data_dir
        cfg["dataset"]["type"] = "hdf5"
    if args.dataset_type is not None:
        cfg["dataset"]["type"] = args.dataset_type
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.epochs is not None:
        cfg["training"]["num_epochs"] = args.epochs
    if args.lr is not None:
        cfg["training"]["learning_rate"] = args.lr
    if args.num_workers is not None:
        cfg["training"]["num_workers"] = args.num_workers
    if args.max_episodes is not None:
        cfg["dataset"]["max_episodes"] = args.max_episodes
    if args.save_dir is not None:
        cfg["training"]["save_dir"] = args.save_dir

    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    if use_amp:
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"=== GPU Detected: {gpu_name} ({gpu_vram_gb:.1f} GB VRAM) | AMP: {use_amp} ===")
    else:
        print("=== Running on CPU (No CUDA GPU detected) ===")

    # Optional W&B logging (gracefully disabled if --no_wandb or wandb unavailable)
    use_wandb = (not args.no_wandb) and cfg.get("wandb", {}).get("enabled", True) and (wandb is not None)
    if use_wandb:
        try:
            wandb.init(
                project=cfg.get("wandb", {}).get("project", "RoboMamba_DualPlanner_ECM2027"),
                config=cfg,
                name=f"dual_{cfg['model']['dino_backbone']}_mamba{cfg['model']['n_mamba_layers']}_c{cfg['model']['chunk_size']}",
            )
            wandb.define_metric("step")
            wandb.define_metric("epoch")
            wandb.define_metric("train/*", step_metric="step")
            wandb.define_metric("epoch/*", step_metric="epoch")
            wandb.define_metric("plots/*", step_metric="epoch")
        except Exception as e:
            print(f"[Notice] W&B init failed ({e}); continuing with local logging only.")
            use_wandb = False

    # 1. Dataset & DataLoader (Supports native ECM 2027 HDF5 OR LeRobot HF format)
    use_dual_planner = cfg["model"].get("use_dual_planner", True)
    force_dim_cfg = cfg["model"].get("force_dim", None)
    force_indices = cfg["model"].get("force_indices", None)
    kinematic_indices = cfg["model"].get("kinematic_indices", None)
    subgoal_dim = cfg["model"].get("subgoal_dim", 64)
    num_stages = cfg["model"].get("num_stages", 6)
    n_planner_layers = cfg["model"].get("n_planner_layers", 2)
    planner_history_window = cfg["model"].get("planner_history_window", 16)
    keyframe_horizon = cfg["model"].get("keyframe_horizon", 64)
    gripper_indices = cfg.get("gripper", {}).get("indices", [14, 15])

    dataset_type = cfg["dataset"].get("type", "hdf5").lower()
    if dataset_type == "hdf5":
        data_dir = cfg["dataset"].get("data_dir", "./data/ecm2027")
        dataset = ECM2027HDF5Dataset(
            data_dir=data_dir,
            chunk_size=cfg["model"]["chunk_size"],
            use_dual_planner=use_dual_planner,
            include_joint_vel=cfg["dataset"].get("include_joint_vel", True),
            include_eef_pose=cfg["dataset"].get("include_eef_pose", True),
            force_dim=None,  # Auto-detect exact effort dimension (e.g., 308) from HDF5
            gripper_indices=gripper_indices,
            num_stages=num_stages,
            keyframe_horizon=keyframe_horizon,
            max_episodes=cfg["dataset"].get("max_episodes", None),
            frame_stride=cfg["dataset"].get("frame_stride", 1),
        )
        # Auto-sync config dimensions from actual HDF5 tensors
        cfg["model"]["state_dim"] = dataset.state_dim
        cfg["model"]["force_dim"] = dataset.force_dim
        cfg["model"]["action_dim"] = dataset.action_dim
    else:
        dataset = DINOv2LeRobotDataset(
            repo_id=cfg["dataset"]["repo_id"],
            camera_keys=cfg["dataset"]["cameras"],
            chunk_size=cfg["model"]["chunk_size"],
            revision=cfg["dataset"].get("revision", "main"),
            use_dual_planner=use_dual_planner,
            force_key=cfg["dataset"].get("force_key", None),
            force_indices=force_indices,
            force_dim=force_dim_cfg or 20,
            gripper_indices=gripper_indices,
            num_stages=num_stages,
            keyframe_horizon=keyframe_horizon,
        )

    state_dim = cfg["model"]["state_dim"]
    force_dim = cfg["model"]["force_dim"]
    action_dim = cfg["model"]["action_dim"]

    num_workers = cfg["training"]["num_workers"] if device.type == "cuda" else 0
    dataloader = DataLoader(
        dataset,
        batch_size=min(cfg["training"]["batch_size"], max(len(dataset), 1)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    # Checkpoint directory setup
    keep_local = cfg.get("hub", {}).get("keep_local_checkpoints", True)
    if keep_local:
        save_dir = cfg["training"]["save_dir"]
        os.makedirs(save_dir, exist_ok=True)
        temp_dir_obj = None
    else:
        import tempfile
        temp_dir_obj = tempfile.TemporaryDirectory()
        save_dir = temp_dir_obj.name

    stats_path = os.path.join(save_dir, "dataset_stats.pth")
    torch.save(dataset.stats, stats_path)
    # Save resolved config alongside checkpoints for 1-click portable inference
    resolved_cfg_path = os.path.join(save_dir, "resolved_config.yaml")
    with open(resolved_cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # 2. Model Instantiation (Modality-Split Force-Visual Planner 1 + Kinematic Planner 2)
    model = DINOv2RoboMambaACTPolicy(
        dino_model=cfg["model"]["dino_backbone"],
        freeze_dino=cfg["model"]["freeze_dino"],
        d_model=cfg["model"]["d_model"],
        n_mamba_layers=cfg["model"]["n_mamba_layers"],
        state_dim=state_dim,
        action_dim=action_dim,
        chunk_size=cfg["model"]["chunk_size"],
        latent_dim=cfg["model"].get("latent_dim", 32),
        use_dual_planner=use_dual_planner,
        force_dim=force_dim,
        force_indices=force_indices,
        kinematic_indices=kinematic_indices,
        subgoal_dim=subgoal_dim,
        num_stages=num_stages,
        n_planner_layers=n_planner_layers,
        planner_history_window=planner_history_window,
    ).to(device)

    model.state_mean.copy_(dataset.stats["state_mean"])
    model.state_std.copy_(dataset.stats["state_std"])
    if "force_mean" in dataset.stats:
        model.force_mean.copy_(dataset.stats["force_mean"])
        model.force_std.copy_(dataset.stats["force_std"])
    model.action_mean.copy_(dataset.stats["action_mean"])
    model.action_std.copy_(dataset.stats["action_std"])

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model Ready | Dual-Planner={use_dual_planner} | state_dim={state_dim} | force_dim={force_dim} | "
        f"action_dim={action_dim} | Trainable={trainable_params/1e6:.2f}M / Total={total_params/1e6:.2f}M"
    )

    # 3. Optimizer & Cosine Scheduler with Linear Warmup
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    total_epochs = int(cfg["training"]["num_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_epochs, 1), eta_min=1e-6
    )

    start_epoch = 1
    best_loss = float("inf")
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception as e:
                print(f"[Notice] Skipping optimizer resume ({e}).")
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_loss = float(ckpt.get("best_loss", float("inf")))

    l1_loss_fn = nn.L1Loss()
    l1_per_dim_fn = nn.L1Loss(reduction="none")
    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()
    bce_loss_fn = nn.BCELoss()

    kl_weight = float(cfg["model"]["kl_weight"])
    phase_weight = float(cfg["model"].get("phase_loss_weight", 0.25))
    prog_weight = float(cfg["model"].get("progress_loss_weight", 0.25))
    keyframe_weight = float(cfg["model"].get("keyframe_loss_weight", 0.50))
    contact_weight = float(cfg["model"].get("contact_loss_weight", 0.20))
    plot_freq = int(cfg.get("training", {}).get("plot_freq_epochs", 20))
    save_every = int(cfg.get("training", {}).get("save_every_epochs", 25))

    precision_type = cfg.get("training", {}).get("precision", "bfloat16")
    amp_dtype = torch.bfloat16 if (use_amp and precision_type == "bfloat16" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    # 4. Training Loop
    global_step = 0
    try:
        for epoch in range(start_epoch, total_epochs + 1):
            model.train()
            total_epoch_loss = 0.0
            total_l1_loss = 0.0
            total_kl_loss = 0.0
            total_planner1_loss = 0.0
            epoch_dim_l1 = torch.zeros(action_dim, device=device)
            num_batches = len(dataloader)

            sample_gt_action = None
            sample_pred_action = None

            pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{total_epochs}")
            for batch in pbar:
                step_start_time = time.time()
                imgs = batch["images"].to(device, non_blocking=True)
                state = batch["state"].to(device, non_blocking=True)
                actions = batch["action"].to(device, non_blocking=True)
                joint_force = batch["joint_force"].to(device, non_blocking=True) if "joint_force" in batch else None
                prev_joint_force = batch["prev_joint_force"].to(device, non_blocking=True) if "prev_joint_force" in batch else None

                stage_id = batch["stage_id"].to(device, non_blocking=True) if "stage_id" in batch else None
                progress_gt = batch["progress"].to(device, non_blocking=True) if "progress" in batch else None
                keyframe_gt = batch["target_keyframe"].to(device, non_blocking=True) if "target_keyframe" in batch else None
                contact_gt = batch["contact_flag"].to(device, non_blocking=True) if "contact_flag" in batch else None

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    if use_dual_planner:
                        pred_actions_norm, mu, logvar, planner_out = model(
                            imgs,
                            state,
                            actions,
                            joint_force=joint_force,
                            prev_joint_force=prev_joint_force,
                            active_stage_idx=stage_id,
                            return_planner_info=True,
                        )
                    else:
                        pred_actions_norm, mu, logvar = model(imgs, state, actions)
                        planner_out = None

                    actions_norm = (actions - model.action_mean) / torch.clamp(model.action_std, min=1e-5)

                    # Planner 2 (Kinematic Visuomotor ACT) Losses
                    l1_loss = l1_loss_fn(pred_actions_norm, actions_norm)
                    kl_loss = compute_kl_divergence(mu, logvar)
                    weighted_kl = kl_weight * kl_loss

                    # Planner 1 (Force-Visual High-Level Brain) Losses
                    planner1_loss = torch.tensor(0.0, device=device)
                    if use_dual_planner and planner_out is not None:
                        if stage_id is not None:
                            planner1_loss = planner1_loss + phase_weight * ce_loss_fn(
                                planner_out["phase_logits"], stage_id
                            )
                        if progress_gt is not None:
                            planner1_loss = planner1_loss + prog_weight * mse_loss_fn(
                                planner_out["progress_prob"].squeeze(-1).float(), progress_gt.float()
                            )
                        if keyframe_gt is not None and "target_keyframe" in planner_out:
                            keyframe_norm = (keyframe_gt - model.action_mean) / torch.clamp(model.action_std, min=1e-5)
                            planner1_loss = planner1_loss + keyframe_weight * l1_loss_fn(
                                planner_out["target_keyframe"], keyframe_norm
                            )
                        if contact_gt is not None and "contact_prob" in planner_out:
                            with torch.amp.autocast("cuda", enabled=False):
                                planner1_loss = planner1_loss + contact_weight * bce_loss_fn(
                                    planner_out["contact_prob"].squeeze(-1).float().clamp(1e-6, 1.0 - 1e-6),
                                    contact_gt.float(),
                                )

                    loss = l1_loss + weighted_kl + planner1_loss

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                    optimizer.step()

                step_duration = max(time.time() - step_start_time, 1e-5)
                throughput_fps = imgs.shape[0] / step_duration

                with torch.no_grad():
                    per_dim_batch = l1_per_dim_fn(pred_actions_norm, actions_norm).mean(dim=[0, 1])
                    epoch_dim_l1 += per_dim_batch
                    if sample_gt_action is None:
                        sample_gt_action = actions_norm[0].detach().cpu().numpy()
                        sample_pred_action = pred_actions_norm[0].detach().cpu().numpy()

                total_epoch_loss += loss.item()
                total_l1_loss += l1_loss.item()
                total_kl_loss += kl_loss.item()
                total_planner1_loss += planner1_loss.item()

                if use_wandb:
                    wandb.log({
                        "train/step_loss": loss.item(),
                        "train/step_l1_loss": l1_loss.item(),
                        "train/step_kl_loss": kl_loss.item(),
                        "train/step_planner1_loss": planner1_loss.item(),
                        "train/grad_norm": grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm,
                        "train/learning_rate": optimizer.param_groups[0]["lr"],
                        "train/throughput_fps": throughput_fps,
                        "step": global_step,
                    })

                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "l1": f"{l1_loss.item():.4f}",
                    "p1": f"{planner1_loss.item():.4f}",
                    "kl": f"{kl_loss.item():.4f}",
                    "fps": f"{throughput_fps:.1f}",
                })
                global_step += 1

            scheduler.step()

            avg_loss = total_epoch_loss / max(num_batches, 1)
            avg_l1 = total_l1_loss / max(num_batches, 1)
            avg_kl = total_kl_loss / max(num_batches, 1)
            avg_p1 = total_planner1_loss / max(num_batches, 1)
            avg_dim_l1 = (epoch_dim_l1 / max(num_batches, 1)).detach().cpu().numpy()

            if use_wandb:
                epoch_logs = {
                    "epoch/loss": avg_loss,
                    "epoch/l1_loss": avg_l1,
                    "epoch/planner1_loss": avg_p1,
                    "epoch/kl_loss": avg_kl,
                    "epoch/learning_rate": optimizer.param_groups[0]["lr"],
                    "epoch": epoch,
                }
                if epoch == 1 or epoch % plot_freq == 0 or epoch == total_epochs:
                    if sample_gt_action is not None and sample_pred_action is not None:
                        fig_traj = create_action_trajectory_plot(sample_gt_action, sample_pred_action, max_dims=6)
                        epoch_logs["plots/action_trajectories"] = wandb.Image(fig_traj)
                        plt.close(fig_traj)
                    fig_bar = create_dimension_error_bar_plot(avg_dim_l1)
                    epoch_logs["plots/per_dimension_l1_error"] = wandb.Image(fig_bar)
                    plt.close(fig_bar)
                wandb.log(epoch_logs)

            print(
                f"Epoch {epoch}/{total_epochs} | Total: {avg_loss:.4f} | L1: {avg_l1:.4f} | "
                f"P1(Force): {avg_p1:.4f} | KL: {avg_kl:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}"
            )

            if avg_loss < best_loss:
                best_loss = avg_loss
                best_path = os.path.join(save_dir, "best_model.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_loss": best_loss,
                    "config": cfg,
                }, best_path)
                print(f"★ Saved new best checkpoint -> {best_path} (Loss: {best_loss:.4f})")

            latest_path = os.path.join(save_dir, "latest_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_loss": best_loss,
                "config": cfg,
            }, latest_path)

            if save_every > 0 and epoch % save_every == 0:
                snap_path = os.path.join(save_dir, f"epoch_{epoch:04d}.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                }, snap_path)

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Checkpoints preserved.")

    push_checkpoints_to_hub(cfg, save_dir)
    if temp_dir_obj is not None:
        temp_dir_obj.cleanup()
    if use_wandb:
        wandb.finish()
    print("=== Training Complete ===")


def push_checkpoints_to_hub(cfg, save_dir):
    hub_cfg = cfg.get("hub", {})
    if not hub_cfg.get("push_to_hub", False):
        return

    repo_id = hub_cfg.get("repo_id")
    if not repo_id:
        return

    try:
        from huggingface_hub import HfApi
        api = HfApi()
        print(f"\nUploading checkpoints to Hugging Face Hub ('{repo_id}')...")
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=hub_cfg.get("private", False))
        for fname in ("best_model.pt", "latest_model.pt", "dataset_stats.pth", "resolved_config.yaml"):
            local_path = os.path.join(save_dir, fname)
            if os.path.exists(local_path):
                api.upload_file(path_or_fileobj=local_path, path_in_repo=fname, repo_id=repo_id, repo_type="model")
        print(f"Checkpoints uploaded: https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"Warning: Failed to upload checkpoints: {e}")


if __name__ == "__main__":
    train()
