import torch
import torch.nn as nn
from typing import Optional, Dict, List
from .dino_backbone import DINOv2VisionBackbone
from .mamba_block import RoboMambaSequenceEncoder
from .act_decoder import CVAEEncoder, ACTActionDecoder
from .subgoal_planner import HighLevelSubgoalPlanner


class DINOv2RoboMambaACTPolicy(nn.Module):
    """
    Modality-Split Dual-Planner Policy Architecture for Long-Horizon Manipulation:
      - Shared Vision Frontend:
          Frozen Meta DINOv2 ViT with 4x4 spatial pooling (runs once per frame)
      - Planner 1 (Force-Visual High-Level Brain):
          Takes DINOv2 visual tokens + Joint Force/Torque stream (tau_t, delta_tau_t)
          through a 2-Layer Temporal Mamba SSM to detect contact events (lid lift,
          removal, scrubber wipes, seating/lock) and emit a Subgoal Latent (g_t)
          + 20-D Target Keyframe + Stage/Progress/Contact/Value predictions.
      - Planner 2 (Kinematic Visuomotor Action Controller):
          Takes DINOv2 spatial tokens + Kinematic Joint State (pos, vel, EEF)
          + Planner 1's Subgoal Token (g_t) through a 6-Layer Spatial Mamba SSM
          + CVAE + ACT Decoder to generate smooth [chunk_size x action_dim] trajectories.
    """

    def __init__(
        self,
        dino_model="dinov2_vits14",
        freeze_dino=True,
        d_model=512,
        n_mamba_layers=4,
        state_dim=6,
        action_dim=6,
        chunk_size=16,
        latent_dim=32,
        pool_grid=4,
        use_dual_planner=False,
        force_dim=20,
        force_indices: Optional[List[int]] = None,
        kinematic_indices: Optional[List[int]] = None,
        subgoal_dim=64,
        num_stages=6,
        n_planner_layers=2,
        planner_history_window=16,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.pool_grid = pool_grid
        self.use_dual_planner = use_dual_planner
        self.force_dim = force_dim
        self.force_indices = force_indices
        self.kinematic_indices = kinematic_indices
        self.kinematic_dim = len(kinematic_indices) if kinematic_indices is not None else state_dim
        self.subgoal_dim = subgoal_dim if use_dual_planner else 0
        self.num_stages = num_stages

        # Normalization buffers (filled before training, restored automatically from checkpoint)
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.register_buffer("force_mean", torch.zeros(force_dim))
        self.register_buffer("force_std", torch.ones(force_dim))
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))

        # 1. Shared Vision Backbone (DINOv2 — runs once for both planners)
        self.vision = DINOv2VisionBackbone(
            model_name=dino_model,
            d_model=d_model,
            freeze=freeze_dino,
            pool_spatial=True,
            pool_grid=pool_grid,
        )

        # 2. Planner 2 Kinematic State Embedding (joint pos, vel, EEF pose)
        self.state_encoder = nn.Linear(self.kinematic_dim, d_model)

        # 2b. Planner 1: Force-Visual High-Level Subgoal Planner
        if self.use_dual_planner:
            self.high_level_planner = HighLevelSubgoalPlanner(
                d_model=d_model,
                force_dim=force_dim,
                action_dim=action_dim,
                subgoal_dim=subgoal_dim,
                num_stages=num_stages,
                n_planner_layers=n_planner_layers,
                history_window=planner_history_window,
            )
            self.subgoal_to_mamba = nn.Linear(subgoal_dim, d_model)
        else:
            self.high_level_planner = None
            self.subgoal_to_mamba = None

        # 3. Planner 2 Spatiotemporal Sequence Encoder (6-Layer Mamba SSM)
        self.mamba = RoboMambaSequenceEncoder(d_model=d_model, n_layers=n_mamba_layers)

        # 4. Planner 2 CVAE Encoder (training only — discarded at inference)
        self.cvae = CVAEEncoder(
            action_dim=action_dim,
            state_dim=self.kinematic_dim,
            latent_dim=latent_dim,
            d_model=d_model,
            chunk_size=chunk_size,
        )

        # 5. Planner 2 ACT Action Decoder (with latent + kinematic proprio + Planner 1 subgoal)
        self.decoder = ACTActionDecoder(
            action_dim=action_dim,
            chunk_size=chunk_size,
            d_model=d_model,
            latent_dim=latent_dim,
            state_dim=self.kinematic_dim,
            subgoal_dim=self.subgoal_dim,
        )

    def _extract_kinematic_state(self, state_norm: torch.Tensor) -> torch.Tensor:
        """Select kinematic-only channels for Planner 2 if kinematic_indices are configured."""
        if self.kinematic_indices is not None:
            return state_norm[:, self.kinematic_indices]
        return state_norm

    def _extract_force_stream(
        self,
        state: torch.Tensor,
        joint_force: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Obtain the normalized joint-force tensor [B, force_dim] for Planner 1:
          1. If explicit `joint_force` tensor is provided, normalize with (force_mean, force_std).
          2. Else if `force_indices` are configured inside `state`, slice and normalize.
          3. Else gracefully derive a force-dimension slice from normalized state so legacy
             datasets without a dedicated force column remain runnable.
        """
        if joint_force is not None:
            f = joint_force.float()
            if f.shape[-1] < self.force_dim:
                f = nn.functional.pad(f, (0, self.force_dim - f.shape[-1]))
            elif f.shape[-1] > self.force_dim:
                f = f[:, : self.force_dim]
            return (f - self.force_mean) / torch.clamp(self.force_std, min=1e-5)

        if self.force_indices is not None:
            f = state[:, self.force_indices].float()
            if f.shape[-1] < self.force_dim:
                f = nn.functional.pad(f, (0, self.force_dim - f.shape[-1]))
            elif f.shape[-1] > self.force_dim:
                f = f[:, : self.force_dim]
            return (f - self.force_mean) / torch.clamp(self.force_std, min=1e-5)

        # Fallback: slice/pad normalized state to force_dim
        state_norm = (state - self.state_mean) / torch.clamp(self.state_std, min=1e-5)
        if state_norm.shape[-1] >= self.force_dim:
            return state_norm[:, : self.force_dim]
        return nn.functional.pad(state_norm, (0, self.force_dim - state_norm.shape[-1]))

    def forward(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        joint_force: Optional[torch.Tensor] = None,
        prev_joint_force: Optional[torch.Tensor] = None,
        active_stage_idx: Optional[torch.Tensor] = None,
        macro_history: Optional[torch.Tensor] = None,
        subgoal_override: Optional[torch.Tensor] = None,
        return_planner_info: bool = False,
    ):
        """
        Input:
            images:           Multi-camera RGB tensor [B, Num_Cams, 3, 224, 224]
            state:            Raw robot kinematic state [B, state_dim] (for Planner 2)
            actions:          (Training only) Raw ground-truth action chunk [B, chunk_size, action_dim]
            joint_force:      Raw joint force/torque readings [B, force_dim] (for Planner 1)
            prev_joint_force: Previous step joint force [B, force_dim] for delta-force impulse
            active_stage_idx: Current discrete subtask stage index [B] for Planner 1
            macro_history:    Optional rolling macro-token history [B, H_past, d_model]
            subgoal_override: Optional cached subgoal latent [B, subgoal_dim] on fast Planner 2 steps
            return_planner_info: If True, returns Planner 1 telemetry dict as 4th element
        """
        B = images.shape[0]

        # Normalize full state and select Planner 2 kinematic channels
        state_norm_full = (state - self.state_mean) / torch.clamp(self.state_std, min=1e-5)
        kinematic_state_norm = self._extract_kinematic_state(state_norm_full)

        # --- Shared Visual Perception (DINOv2 runs ONCE) ---
        vis_tokens = self.vision(images)  # [B, Num_Visual_Tokens, d_model]

        # Encode Planner 2 kinematic state token: [B, 1, d_model]
        state_token = self.state_encoder(kinematic_state_norm).unsqueeze(1)

        # --- Planner 1 (Force-Visual High-Level Brain) ---
        planner_out: Optional[Dict[str, torch.Tensor]] = None
        subgoal_latent: Optional[torch.Tensor] = None

        if self.use_dual_planner and self.high_level_planner is not None:
            if subgoal_override is not None and not return_planner_info:
                subgoal_latent = subgoal_override
            else:
                force_norm = self._extract_force_stream(state, joint_force)
                prev_force_norm = (
                    self._extract_force_stream(state, prev_joint_force)
                    if prev_joint_force is not None
                    else None
                )
                planner_out = self.high_level_planner(
                    vis_tokens=vis_tokens,
                    joint_force=force_norm,
                    prev_joint_force=prev_force_norm,
                    active_stage_idx=active_stage_idx,
                    macro_history=macro_history,
                )
                subgoal_latent = (
                    subgoal_override
                    if subgoal_override is not None
                    else planner_out["subgoal_latent"]
                )

            # Inject Planner 1 subgoal token into Planner 2 Mamba sequence
            subgoal_mamba_token = self.subgoal_to_mamba(subgoal_latent).unsqueeze(1)
            seq_tokens = torch.cat([vis_tokens, state_token, subgoal_mamba_token], dim=1)
        else:
            seq_tokens = torch.cat([vis_tokens, state_token], dim=1)

        # --- Planner 2 (Kinematic Visuomotor Mamba + ACT Action Chunk Decoder) ---
        memory = self.mamba(seq_tokens)  # [B, Seq_Len, d_model]

        if actions is not None:
            actions_norm = (actions - self.action_mean) / torch.clamp(self.action_std, min=1e-5)
            z, mu, logvar = self.cvae(actions_norm, kinematic_state_norm)
            pred_actions_norm = self.decoder(
                memory, z, kinematic_state_norm, subgoal_latent=subgoal_latent
            )
            if return_planner_info:
                return pred_actions_norm, mu, logvar, planner_out
            return pred_actions_norm, mu, logvar
        else:
            z = torch.zeros(B, self.latent_dim, device=images.device)
            pred_actions_norm = self.decoder(
                memory, z, kinematic_state_norm, subgoal_latent=subgoal_latent
            )
            pred_actions = pred_actions_norm * self.action_std + self.action_mean
            if return_planner_info:
                return pred_actions, None, None, planner_out
            return pred_actions, None, None
