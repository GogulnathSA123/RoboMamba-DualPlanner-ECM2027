"""
Quick Sanity Inference Test for DINOv2 + RoboMamba + ACT Policy
Tests model loading, forward inference speed, and action output shapes for the Singapore ECM 2027 setup.
"""

import os
import time
import yaml
import argparse
import torch
from models.policy import DINOv2RoboMambaACTPolicy

def test_inference(config_path="config_rtx5090.yaml", checkpoint_path="checkpoints/ecm2027_rtx5090/best_model.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Testing RoboMamba-DINO-ACT Inference on {device} ===")

    # 1. Load config
    if not os.path.exists(config_path):
        config_path = "config.yaml"
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    print(f"Dataset Target: {cfg['dataset']['repo_id']}")
    print(f"Cameras ({len(cfg['dataset']['cameras'])}): {cfg['dataset']['cameras']}")
    print(f"State Dim: {cfg['model']['state_dim']}, Action Dim: {cfg['model']['action_dim']}, Chunk Size: {cfg['model']['chunk_size']}")

    # 2. Build model (Modality-Split Force-Visual Planner 1 + Kinematic Planner 2)
    use_dual_planner = cfg["model"].get("use_dual_planner", True)
    force_dim = cfg["model"].get("force_dim", 20)
    force_indices = cfg["model"].get("force_indices", None)
    kinematic_indices = cfg["model"].get("kinematic_indices", None)
    subgoal_dim = cfg["model"].get("subgoal_dim", 64)
    num_stages = cfg["model"].get("num_stages", 6)
    n_planner_layers = cfg["model"].get("n_planner_layers", 2)
    planner_history_window = cfg["model"].get("planner_history_window", 16)

    model = DINOv2RoboMambaACTPolicy(
        dino_model=cfg["model"]["dino_backbone"],
        freeze_dino=cfg["model"]["freeze_dino"],
        d_model=cfg["model"]["d_model"],
        n_mamba_layers=cfg["model"]["n_mamba_layers"],
        state_dim=cfg["model"]["state_dim"],
        action_dim=cfg["model"]["action_dim"],
        chunk_size=cfg["model"]["chunk_size"],
        latent_dim=cfg["model"]["latent_dim"],
        use_dual_planner=use_dual_planner,
        force_dim=force_dim,
        force_indices=force_indices,
        kinematic_indices=kinematic_indices,
        subgoal_dim=subgoal_dim,
        num_stages=num_stages,
        n_planner_layers=n_planner_layers,
        planner_history_window=planner_history_window,
    ).to(device)

    # 3. Load checkpoint if available
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint weights from: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=False)
        print("✓ Checkpoint successfully loaded!")
    else:
        print(f"Notice: Checkpoint '{checkpoint_path}' not found yet. Running test with initialized weights.")

    model.eval()

    # 4. Create dummy input batch matching ECM 2027 GalBot specs (3 cameras + 77-D kinematic state + 20-D joint forces)
    num_cams = len(cfg["dataset"]["cameras"])
    dummy_images = torch.randn(1, num_cams, 3, 224, 224, device=device)
    dummy_state = torch.randn(1, cfg["model"]["state_dim"], device=device)
    dummy_force = torch.randn(1, force_dim, device=device)
    dummy_prev_force = torch.randn(1, force_dim, device=device)

    # 5. Benchmark inference latency
    print("\nWarmup forward pass...")
    with torch.no_grad():
        for _ in range(2 if device.type == "cpu" else 5):
            _ = model(
                dummy_images,
                dummy_state,
                joint_force=dummy_force,
                prev_joint_force=dummy_prev_force,
                return_planner_info=use_dual_planner,
            )

    num_passes = 3 if device.type == "cpu" else 50
    print(f"Timing {num_passes} forward passes (Dual-Planner={use_dual_planner}, Force-Dim={force_dim})...")
    start_time = time.time()
    macro_history = None
    with torch.no_grad():
        for step_i in range(num_passes):
            stage_idx = torch.tensor([min(step_i, num_stages - 1)], dtype=torch.long, device=device)
            out = model(
                dummy_images,
                dummy_state,
                joint_force=dummy_force,
                prev_joint_force=dummy_prev_force,
                active_stage_idx=stage_idx,
                macro_history=macro_history,
                return_planner_info=use_dual_planner,
            )
            if use_dual_planner and len(out) == 4 and out[3] is not None:
                macro_history = out[3]["updated_history"]
    elapsed = (time.time() - start_time) / num_passes

    action_chunk = out[0] if isinstance(out, tuple) else out
    print(f"\n✓ Forward pass successful!")
    print(f"  Planner 2 Action chunk output shape: {action_chunk.shape} (Expected: [1, {cfg['model']['chunk_size']}, {cfg['model']['action_dim']}])")
    if use_dual_planner and len(out) == 4 and out[3] is not None:
        planner_out = out[3]
        print(f"  Planner 1 Subgoal Latent shape:      {planner_out['subgoal_latent'].shape} (Expected: [1, {subgoal_dim}])")
        print(f"  Planner 1 Target Keyframe shape:     {planner_out['target_keyframe'].shape} (Expected: [1, {cfg['model']['action_dim']}])")
        print(f"  Planner 1 Phase Logits shape:        {planner_out['phase_logits'].shape} (Expected: [1, {num_stages}])")
        print(f"  Planner 1 Progress/Contact/Value:    prog={planner_out['progress_prob'].item():.3f}, contact={planner_out['contact_prob'].item():.3f}, val={planner_out['value_est'].item():.3f}")
        print(f"  Planner 1 Macro-History buffer:      {planner_out['updated_history'].shape}")
    print(f"  Average inference latency: {elapsed * 1000.0:.2f} ms ({1.0 / elapsed:.1f} FPS)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test RoboMamba-DINO-ACT Policy Inference")
    parser.add_argument("--config", type=str, default="config_rtx5090.yaml", help="Path to YAML configuration")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/ecm2027_rtx5090/best_model.pt", help="Path to checkpoint weights (.pt)")
    args = parser.parse_args()

    test_inference(config_path=args.config, checkpoint_path=args.checkpoint)
