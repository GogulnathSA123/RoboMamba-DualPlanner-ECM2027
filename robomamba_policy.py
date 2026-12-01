"""
RoboMamba-DINO-ACT Competition Policy Adapter for Singapore ECM 2027 & Evaluation Platforms
Integrates DINOv2RoboMambaACTPolicy with decoupled gripper temporal ensembling,
sticky gripper grasp-holding, and polarity inversion for SimplerEnv / Isaac Lab.
"""

import sys
import os
import yaml
import numpy as np
import torch
import torchvision.transforms as T
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    from policy.base import BasePolicy
except ImportError:
    class BasePolicy:
        def __init__(self, usr_args: Dict[str, Any]):
            self.usr_args = usr_args

# Ensure current directory is in sys.path for local models import
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from models.policy import DINOv2RoboMambaACTPolicy
from models.subgoal_planner import LongHorizonTaskCoordinator, DEFAULT_LONG_HORIZON_STAGES


class StickyGripperHandler:
    """
    Maintains firm gripper grasp latching and handles polarity remapping.
    Prevents physical slippage during lift & pull phases by holding the closed state
    for a configurable number of timesteps (stickiness_steps) once triggered.
    """

    def __init__(
        self,
        stickiness_steps: int = 8,
        threshold: float = 0.5,
        convention: str = "simpler",
    ):
        """
        Args:
            stickiness_steps: Number of steps to hold gripper closed after a close command.
            threshold: Activation threshold for raw policy output to trigger a close.
            convention: Target environment gripper convention:
                - 'simpler' or 'isaaclab': -1.0 for closed, +1.0 for open (action < 0 is close).
                - 'droid': 1.0 for closed, 0.0 for open.
                - 'binary_zero_one': 0.0 for closed, 1.0 for open.
        """
        self.stickiness_steps = stickiness_steps
        self.threshold = threshold
        self.convention = convention.lower()
        self.sticky_counters: Dict[int, int] = {}
        self.last_states: Dict[int, float] = {}

    def reset(self) -> None:
        """Reset sticky counters and gripper states for a new episode."""
        self.sticky_counters.clear()
        self.last_states.clear()

    def process(self, gripper_idx: int, raw_val: float) -> float:
        """
        Process a raw policy gripper output through thresholding and stickiness logic.
        
        In DROID dataset convention: raw_val > threshold indicates intent to CLOSE.
        """
        if gripper_idx not in self.sticky_counters:
            self.sticky_counters[gripper_idx] = 0
            self.last_states[gripper_idx] = 1.0  # Open by default

        wants_close = float(raw_val) > self.threshold

        if wants_close:
            self.sticky_counters[gripper_idx] = self.stickiness_steps
            self.last_states[gripper_idx] = -1.0  # Internal representation: -1 is closed
        else:
            if self.sticky_counters[gripper_idx] > 0:
                self.sticky_counters[gripper_idx] -= 1
                self.last_states[gripper_idx] = -1.0  # Held sticky closed
            else:
                self.last_states[gripper_idx] = 1.0   # Open

        # Map internal representation to target simulator/hardware convention
        if self.convention in ["simpler", "isaaclab"]:
            return self.last_states[gripper_idx]
        elif self.convention == "droid":
            return 1.0 if self.last_states[gripper_idx] < 0 else 0.0
        elif self.convention in ["binary_zero_one", "unit_zero_one"]:
            return 0.0 if self.last_states[gripper_idx] < 0 else 1.0
        else:
            return self.last_states[gripper_idx]


class TemporalEnsembleBuffer:
    """
    Decoupled Temporal Ensembling Buffer:
    - Applies smooth exponential decay ensembling to continuous arm pose / joint deltas.
    - Decouples gripper channels to avoid exponential smoothing / boundary blurring,
      preserving sharp, distinct open/close transitions.
    """

    def __init__(
        self,
        action_dim: int = 20,
        chunk_size: int = 32,
        k: float = 0.01,
        gripper_indices: Optional[List[int]] = None,
    ):
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.k = k
        self.predictions: Dict[int, List[Any]] = {}
        self.latest_chunk: Optional[torch.Tensor] = None

        if gripper_indices is not None:
            self.gripper_indices = set(gripper_indices)
        else:
            # Automatic heuristic based on action dimension
            if action_dim in [7, 8]:
                self.gripper_indices = {action_dim - 1}
            elif action_dim == 20:
                self.gripper_indices = {14, 15}
            else:
                self.gripper_indices = {action_dim - 1}

    def reset(self) -> None:
        self.predictions.clear()
        self.latest_chunk = None

    def flush_stale_history(self, current_t: int) -> None:
        """
        Phase-Boundary Ensemble Flush (called when System 2 transitions to a new subtask stage):
        Removes predictions generated prior to `current_t` so that action chunks from an earlier
        task phase (e.g., transport) do not blur sharp contact transitions in the new phase (e.g., insert/release).
        """
        for t in list(self.predictions.keys()):
            if t < current_t:
                del self.predictions[t]
            else:
                self.predictions[t] = [
                    (start_t, act) for (start_t, act) in self.predictions[t] if start_t >= current_t
                ]
                if not self.predictions[t]:
                    del self.predictions[t]

    def update(self, current_t: int, pred_chunk: torch.Tensor) -> None:
        self.latest_chunk = pred_chunk
        for offset in range(self.chunk_size):
            t = current_t + offset
            if t not in self.predictions:
                self.predictions[t] = []
            self.predictions[t].append((current_t, pred_chunk[offset]))

    def get_action(self, current_t: int) -> np.ndarray:
        if current_t not in self.predictions or len(self.predictions[current_t]) == 0:
            return np.zeros(self.action_dim, dtype=np.float32)

        actions_at_t = self.predictions[current_t]
        weights = []
        actions = []

        for start_t, act in actions_at_t:
            age = current_t - start_t
            w = np.exp(-self.k * age)
            weights.append(w)
            actions.append(act)

        weights = np.array(weights, dtype=np.float32)
        weights /= weights.sum()

        actions_tensor = torch.stack(actions)
        weighted_action = (
            actions_tensor * torch.tensor(weights, device=actions_tensor.device).unsqueeze(1)
        ).sum(dim=0)

        # Keep gripper channels unblurred by taking immediate prediction from latest chunk
        if self.latest_chunk is not None:
            for g_idx in self.gripper_indices:
                weighted_action[g_idx] = self.latest_chunk[0, g_idx]

        return weighted_action.detach().cpu().numpy().astype(np.float32)


class RoboMambaPolicy(BasePolicy):
    """Competition policy adapter for RoboMamba + DINOv2 + ACT."""

    def __init__(self, usr_args: Dict[str, Any]):
        super().__init__(usr_args)
        if not hasattr(self, "model") or self.model is None:
            self.get_model(usr_args)

    def get_model(self, usr_args: Dict[str, Any]) -> Any:
        """Instantiate model and load checkpoint."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Dynamically find candidate roots
        robomamba_dir = os.environ.get("ROBOMAMBA_DIR")
        if not robomamba_dir:
            candidates = [
                str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parent.parent / "RoboMamba_DINO_ACT_Policy"),
                str(Path.home() / "RoboMamba_DINO_ACT_Policy"),
                str(Path.cwd() / "RoboMamba_DINO_ACT_Policy"),
                "/home/gogulnath-sa/RoboMamba_DINO_ACT_Policy",
                "/home/zozo/RoboMamba_DINO_ACT_Policy",
            ]
            for c in candidates:
                if c and os.path.exists(c):
                    robomamba_dir = c
                    break

        if robomamba_dir and robomamba_dir not in sys.path:
            sys.path.append(robomamba_dir)

        # Resolve paths dynamically
        checkpoint_path = usr_args.get("checkpoint")
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            chk_candidates = [
                os.path.join(robomamba_dir, "checkpoints/ecm2027_rtx5090/best_model.pt") if robomamba_dir else "",
                os.path.join(robomamba_dir, "checkpoints/best_model.pt") if robomamba_dir else "",
                "checkpoints/ecm2027_rtx5090/best_model.pt",
                "best_model.pt",
            ]
            for c in chk_candidates:
                if c and os.path.exists(c):
                    checkpoint_path = c
                    break

        config_path = usr_args.get("config")
        if not config_path or not os.path.exists(config_path):
            cfg_candidates = [
                os.path.join(robomamba_dir, "config_rtx5090.yaml") if robomamba_dir else "",
                os.path.join(robomamba_dir, "config.yaml") if robomamba_dir else "",
                "config_rtx5090.yaml",
                "config.yaml",
            ]
            for c in cfg_candidates:
                if c and os.path.exists(c):
                    config_path = c
                    break

        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                self.cfg = yaml.safe_load(f)
        else:
            self.cfg = {"model": {}}

        self.action_dim = self.cfg.get("model", {}).get("action_dim", 20)
        self.state_dim = self.cfg.get("model", {}).get("state_dim", 77)
        self.chunk_size = self.cfg.get("model", {}).get("chunk_size", 32)
        d_model = self.cfg.get("model", {}).get("d_model", 768)
        n_mamba_layers = self.cfg.get("model", {}).get("n_mamba_layers", 6)
        latent_dim = self.cfg.get("model", {}).get("latent_dim", 32)
        dino_backbone = self.cfg.get("model", {}).get("dino_backbone", "dinov2_vitb14")
        freeze_dino = self.cfg.get("model", {}).get("freeze_dino", True)

        # Modality-Split Dual-Planner (Force-Visual Planner 1 + Kinematic RoboMamba-ACT Planner 2)
        self.use_dual_planner = usr_args.get(
            "use_dual_planner",
            self.cfg.get("model", {}).get("use_dual_planner", True),
        )
        self.force_dim = self.cfg.get("model", {}).get("force_dim", 20)
        self.force_indices = self.cfg.get("model", {}).get("force_indices", None)
        self.kinematic_indices = self.cfg.get("model", {}).get("kinematic_indices", None)
        self.subgoal_dim = self.cfg.get("model", {}).get("subgoal_dim", 64)
        self.num_stages = self.cfg.get("model", {}).get("num_stages", 6)
        n_planner_layers = self.cfg.get("model", {}).get("n_planner_layers", 2)
        planner_history_window = self.cfg.get("model", {}).get("planner_history_window", 16)
        replan_stride = self.cfg.get("model", {}).get("replan_stride", 8)
        force_spike_threshold = self.cfg.get("model", {}).get("force_spike_threshold", 2.5)
        completion_threshold = self.cfg.get("model", {}).get("completion_threshold", 0.75)
        flush_on_transition = self.cfg.get("model", {}).get("flush_ensemble_on_transition", True)

        # Build policy network
        self.model = DINOv2RoboMambaACTPolicy(
            dino_model=dino_backbone,
            freeze_dino=freeze_dino,
            d_model=d_model,
            n_mamba_layers=n_mamba_layers,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            chunk_size=self.chunk_size,
            latent_dim=latent_dim,
            use_dual_planner=self.use_dual_planner,
            force_dim=self.force_dim,
            force_indices=self.force_indices,
            kinematic_indices=self.kinematic_indices,
            subgoal_dim=self.subgoal_dim,
            num_stages=self.num_stages,
            n_planner_layers=n_planner_layers,
            planner_history_window=planner_history_window,
        ).to(self.device)

        # Load weights (supports both single-planner and dual-planner checkpoints seamlessly)
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"[RoboMambaPolicy] Loading weights from: {checkpoint_path}")
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            print(f"[RoboMambaPolicy] Weights loaded (missing={len(missing)}, unexpected={len(unexpected)})!")
        else:
            print(f"[RoboMambaPolicy] Notice: Checkpoint '{checkpoint_path}' not found. Using initialized weights.")

        self.model.eval()

        # Image transform (640x480 -> 224x224 with ImageNet z-scoring)
        self.img_transform = T.Compose([
            T.Resize((224, 224), antialias=True),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Gripper handling configuration
        gripper_cfg = self.cfg.get("gripper", {})
        stickiness_steps = gripper_cfg.get("stickiness_steps", 8)
        threshold = gripper_cfg.get("threshold", 0.5)
        convention = gripper_cfg.get("convention", "simpler")  # simpler / isaaclab

        if "indices" in gripper_cfg:
            self.gripper_indices = gripper_cfg["indices"]
        else:
            if self.action_dim in [7, 8]:
                self.gripper_indices = [self.action_dim - 1]
            elif self.action_dim == 20:
                self.gripper_indices = [14, 15]
            else:
                self.gripper_indices = [self.action_dim - 1]

        self.gripper_handler = StickyGripperHandler(
            stickiness_steps=stickiness_steps,
            threshold=threshold,
            convention=convention,
        )

        self.temporal_buffer = TemporalEnsembleBuffer(
            action_dim=self.action_dim,
            chunk_size=self.chunk_size,
            k=0.01,
            gripper_indices=self.gripper_indices,
        )
        self.task_coordinator = LongHorizonTaskCoordinator(
            num_stages=self.num_stages,
            stage_names=DEFAULT_LONG_HORIZON_STAGES[:self.num_stages],
            replan_stride=replan_stride,
            force_spike_threshold=force_spike_threshold,
            completion_threshold=completion_threshold,
            flush_ensemble_on_transition=flush_on_transition,
        )
        self.last_planner_info: Dict[str, Any] = {}
        self.step_idx = 0
        return self.model

    def reset_model(self) -> None:
        """Reset temporal buffer, sticky gripper handler, task coordinator, and timestep tracking."""
        if hasattr(self, "temporal_buffer"):
            self.temporal_buffer.reset()
        if hasattr(self, "gripper_handler"):
            self.gripper_handler.reset()
        if hasattr(self, "task_coordinator"):
            self.task_coordinator.reset()
        self.last_planner_info = {}
        self.step_idx = 0

    def get_action(self, obs: Dict[str, Any] = None) -> np.ndarray:
        """
        Predict the next action with decoupled temporal ensembling and sticky grasping.
        """
        if obs is None:
            return np.zeros(self.action_dim, dtype=np.float32)

        policy_obs = obs.get("policy", obs)

        # 1. Extract 3 camera RGB views: Head, Left Wrist, Right Wrist
        head_cam = None
        left_wrist = None
        right_wrist = None

        for k, v in policy_obs.items():
            if "first_person" in k and head_cam is None:
                head_cam = v
            elif "left_hand" in k and left_wrist is None:
                left_wrist = v
            elif "right_hand" in k and right_wrist is None:
                right_wrist = v

        # Convert images to [3, 224, 224] tensors
        cam_tensors = []
        for cam in [head_cam, left_wrist, right_wrist]:
            if cam is not None:
                t = cam if torch.is_tensor(cam) else torch.from_numpy(cam)
                if t.dim() == 4:
                    t = t.squeeze(0)
                if t.shape[-1] == 3:  # H, W, C -> C, H, W
                    t = t.permute(2, 0, 1)
                t = t.float()
                if t.max() > 1.0:
                    t = t / 255.0
                t = self.img_transform(t)
            else:
                t = torch.zeros(3, 224, 224)
            cam_tensors.append(t)

        images = torch.stack(cam_tensors).unsqueeze(0).to(self.device)  # [1, 3, 3, 224, 224]

        # 2. Extract proprioception state
        raw_state = policy_obs.get("state", policy_obs.get("joint_pos", None))
        if raw_state is not None:
            st = raw_state if torch.is_tensor(raw_state) else torch.from_numpy(raw_state)
            if st.dim() == 2:
                st = st.squeeze(0)
            st = st.float().to(self.device)
            if st.shape[0] < self.state_dim:
                st = torch.nn.functional.pad(st, (0, self.state_dim - st.shape[0]))
            elif st.shape[0] > self.state_dim:
                st = st[:self.state_dim]
            state = st.unsqueeze(0)
        else:
            state = torch.zeros(1, self.state_dim, device=self.device)

        # 2b. Extract dedicated Joint Force / Torque stream for Planner 1 (if present in obs)
        raw_force = None
        for f_key in ("joint_force", "joint_effort", "joint_torque", "effort", "force"):
            if f_key in policy_obs and policy_obs[f_key] is not None:
                raw_force = policy_obs[f_key]
                break
        if raw_force is not None:
            ft = raw_force if torch.is_tensor(raw_force) else torch.from_numpy(np.asarray(raw_force))
            if ft.dim() == 2:
                ft = ft.squeeze(0)
            ft = ft.float().to(self.device)
            if ft.shape[0] < self.force_dim:
                ft = torch.nn.functional.pad(ft, (0, self.force_dim - ft.shape[0]))
            elif ft.shape[0] > self.force_dim:
                ft = ft[:self.force_dim]
            joint_force = ft.unsqueeze(0)
        else:
            joint_force = None

        # 3. Modality-Split Dual-Planner Inference (Force-Visual Planner 1 + Kinematic Planner 2)
        with torch.no_grad():
            if self.use_dual_planner and hasattr(self, "task_coordinator"):
                run_high_level = self.task_coordinator.should_update_high_level(joint_force)
                stage_tensor = torch.tensor(
                    [self.task_coordinator.current_stage_idx],
                    dtype=torch.long,
                    device=self.device,
                )

                if run_high_level:
                    out = self.model(
                        images,
                        state,
                        joint_force=joint_force,
                        prev_joint_force=self.task_coordinator.prev_joint_force,
                        active_stage_idx=stage_tensor,
                        macro_history=self.task_coordinator.macro_history,
                        return_planner_info=True,
                    )
                    pred_chunk = out[0].squeeze(0)
                    planner_out = out[3]
                    if planner_out is not None:
                        _, phase_changed, planner_info = self.task_coordinator.step(
                            planner_out, current_joint_force=joint_force
                        )
                        self.last_planner_info = planner_info
                        if phase_changed and self.task_coordinator.flush_ensemble_on_transition:
                            self.temporal_buffer.flush_stale_history(self.step_idx)
                else:
                    # Fast Planner 2 step conditioned on cached Planner 1 subgoal latent
                    out = self.model(
                        images,
                        state,
                        joint_force=joint_force,
                        active_stage_idx=stage_tensor,
                        subgoal_override=self.task_coordinator.cached_subgoal_latent,
                        return_planner_info=False,
                    )
                    pred_chunk = out[0].squeeze(0)
                    if joint_force is not None:
                        self.task_coordinator.prev_joint_force = joint_force.detach().clone()
                    self.task_coordinator.total_steps += 1
                    self.task_coordinator.steps_in_current_stage += 1
            else:
                out = self.model(images, state)
                pred_chunk = (out[0] if isinstance(out, tuple) else out).squeeze(0)  # [chunk_size, action_dim]

        # 4. Decoupled temporal ensembling
        self.temporal_buffer.update(self.step_idx, pred_chunk)
        action = self.temporal_buffer.get_action(self.step_idx)

        # 5. Process gripper channels with sticky grasping & polarity remapping
        for g_idx in self.gripper_indices:
            raw_gripper = action[g_idx]
            mapped_gripper = self.gripper_handler.process(g_idx, raw_gripper)
            action[g_idx] = mapped_gripper

        self.step_idx += 1
        return action.astype(np.float32)

    def eval(self, task_env: Any, observation: Dict[str, Any],
             usr_args: Dict[str, Any], video_writer: Any) -> bool:
        """Execute full evaluation episode rollout."""
        time_out_limit = usr_args.get("time_out_limit", 300)
        camera_keys = ["first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb"]
        obs = observation
        success = False

        for t in range(time_out_limit):
            action = self.get_action(obs)
            obs, terminated, extras = self.step_environment(task_env, action, usr_args)
            self.add_video_frame(video_writer, obs, camera_keys)

            if isinstance(extras, dict) and extras.get("success", False):
                success = True

            if terminated:
                break

        return success
