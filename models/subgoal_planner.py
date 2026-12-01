"""
Planner 1 (System 2): Force-Visual High-Level Temporal Subgoal Planner
for Long-Horizon Robotic Manipulation (Singapore ECM 2027 / GalBot & SO-101).

Modality-Split Design:
  - Planner 1 (Force-Visual Task Brain):
      * Inputs: Multi-camera DINOv2 visual tokens + Joint Force/Torque stream (tau_t, delta_tau_t)
                + Active Stage Embedding + Rolling Episode Macro-History.
      * Role:   Detects physical contact events (lid lift load, part extraction force,
                3x scrubber wipe contact pulses, box release drop, replacement seating/locking),
                tracks active sub-stage progress, detects grasp slippage, and outputs
                a continuous Subgoal Latent (g_t) + 20-D Target Keyframe Pose for Planner 2.
  - Planner 2 (Kinematic Visuomotor Controller — in policy.py):
      * Inputs: Multi-camera DINOv2 spatial tokens + Kinematic Joint State (pos, vel, EEF)
                + Planner 1 Subgoal Token (g_t).
      * Role:   Predicts smooth 32-step [32 x 20] motor trajectories without high-frequency
                force-sensor jitter.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional, Tuple
from .mamba_block import RoboMambaSequenceEncoder


ECM2027_CHAMBER_STAGES = [
    "00_lift_chamber_lid",
    "01_extract_used_component",
    "02_pack_part_into_box",
    "03_wipe_chamber_interior",
    "04_unbox_install_replacement",
    "05_close_lock_chamber_lid",
]

# Backward-compatible alias
DEFAULT_LONG_HORIZON_STAGES = ECM2027_CHAMBER_STAGES


class HighLevelSubgoalPlanner(nn.Module):
    """
    Planner 1: Force-Visual Temporal Mamba Subgoal Planner.

    Processes:
      1. Attention-pooled DINOv2 multi-camera visual summary [B, d_model]
      2. Joint Force / Torque stream [B, force_dim] concatenated with
         temporal force derivative / impulse (tau_t - tau_{t-1}) [B, force_dim]
      3. Active discrete stage embedding [B, d_model]

    Outputs:
      - subgoal_latent:  [B, subgoal_dim] continuous goal token injected into Planner 2
      - target_keyframe: [B, action_dim] interpretable next physical keyframe pose
      - phase_logits:    [B, num_stages] subtask stage classification logits
      - pred_phase:      [B] argmax predicted stage index
      - progress_prob:   [B, 1] in [0, 1] intra-stage completion progress
      - contact_prob:    [B, 1] in [0, 1] active contact / payload-held probability
      - value_est:       [B, 1] in [0, 1] episode progress / slip-detection critic
    """

    def __init__(
        self,
        d_model: int = 768,
        force_dim: int = 20,
        action_dim: int = 20,
        subgoal_dim: int = 64,
        num_stages: int = 6,
        n_planner_layers: int = 2,
        d_state: int = 16,
        history_window: int = 16,
        state_dim: Optional[int] = None,  # Legacy alias if force_dim not specified
    ):
        super().__init__()
        self.d_model = d_model
        self.force_dim = force_dim if force_dim is not None else (state_dim or 20)
        self.action_dim = action_dim
        self.subgoal_dim = subgoal_dim
        self.num_stages = num_stages
        self.history_window = history_window

        # 1. Cross-camera visual token pooling (attention pooling over N_cams * pool_grid^2 tokens)
        self.vis_attn_pool = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

        # 2. Dedicated Joint Force + Force-Impulse (Delta-Force) Encoder
        # Input is [force_norm (force_dim), delta_force (force_dim), ||force||_2 (1), ||delta_force||_2 (1)]
        force_in_dim = self.force_dim * 2 + 2
        self.force_encoder = nn.Sequential(
            nn.Linear(force_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # 3. Active stage embedding (pure numeric stage ID 0..num_stages-1, zero language needed)
        self.stage_embed = nn.Embedding(num_stages, d_model)

        # Fusion projection into a single macro-observation token
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        # 4. Temporal Mamba SSM scanning across episode macro-history (O(L) across time)
        self.temporal_mamba = RoboMambaSequenceEncoder(
            d_model=d_model,
            d_state=d_state,
            n_layers=n_planner_layers,
        )

        # 5. Planner 1 Output Heads
        # (a) Continuous subgoal latent g_t injected into Planner 2 (Mamba + ACT Decoder)
        self.subgoal_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.LayerNorm(d_model // 2),
            nn.Linear(d_model // 2, subgoal_dim),
        )

        # (b) Physical next-keyframe target pose prediction [B, action_dim] (no language needed)
        self.keyframe_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, action_dim),
        )

        # (c) Discrete sub-stage classifier logits [B, num_stages]
        self.phase_head = nn.Linear(d_model, num_stages)

        # (d) Intra-stage completion progress c_t in [0, 1]
        self.progress_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.SiLU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid(),
        )

        # (e) Contact / Payload-Loaded detector p(contact_t) in [0, 1]
        self.contact_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.SiLU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid(),
        )

        # (f) Episode value / slip-detection critic V(o_t, tau_t) in [0, 1]
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.SiLU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid(),
        )

    def pool_visual_tokens(self, vis_tokens: torch.Tensor) -> torch.Tensor:
        """
        Attention-weighted global scene summary from spatial DINOv2 patch tokens.
        Input:  vis_tokens [B, N_vis_tokens, d_model]
        Output: vis_summary [B, d_model]
        """
        attn_weights = torch.softmax(self.vis_attn_pool(vis_tokens), dim=1)  # [B, N_vis, 1]
        return (vis_tokens * attn_weights).sum(dim=1)                        # [B, d_model]

    def encode_force_stream(
        self,
        joint_force: torch.Tensor,
        prev_joint_force: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode raw/normalized joint force vector together with its temporal change (force impulse)
        and L2 force magnitudes to highlight contact events (lid lift, grasp, wipe pulse, release).
        """
        if prev_joint_force is None:
            delta_force = torch.zeros_like(joint_force)
        else:
            delta_force = joint_force - prev_joint_force

        force_mag = torch.norm(joint_force, p=2, dim=-1, keepdim=True)
        delta_mag = torch.norm(delta_force, p=2, dim=-1, keepdim=True)

        force_features = torch.cat([joint_force, delta_force, force_mag, delta_mag], dim=-1)
        return self.force_encoder(force_features)

    def forward(
        self,
        vis_tokens: torch.Tensor,
        joint_force: torch.Tensor,
        prev_joint_force: Optional[torch.Tensor] = None,
        active_stage_idx: Optional[torch.Tensor] = None,
        macro_history: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of Planner 1 (Force-Visual High-Level Subgoal Planner).

        Args:
            vis_tokens:       Projected DINOv2 visual tokens [B, N_vis, d_model]
            joint_force:      Normalized joint force / torque vector [B, force_dim]
            prev_joint_force: Previous step joint force [B, force_dim] for impulse delta_tau
            active_stage_idx: Current discrete subtask stage indices [B] (defaults to 0)
            macro_history:    Optional rolling buffer of past macro-tokens [B, H_past, d_model]

        Returns:
            Dictionary with subgoal_latent, target_keyframe, phase_logits, pred_phase,
            progress_prob, contact_prob, value_est, macro_token, updated_history.
        """
        B = vis_tokens.shape[0]
        device = vis_tokens.device

        if active_stage_idx is None:
            active_stage_idx = torch.zeros(B, dtype=torch.long, device=device)

        # Ensure joint_force matches expected force_dim safely (pad/truncate if needed)
        if joint_force.shape[-1] < self.force_dim:
            joint_force = nn.functional.pad(joint_force, (0, self.force_dim - joint_force.shape[-1]))
        elif joint_force.shape[-1] > self.force_dim:
            joint_force = joint_force[:, : self.force_dim]

        if prev_joint_force is not None:
            if prev_joint_force.shape[-1] < self.force_dim:
                prev_joint_force = nn.functional.pad(
                    prev_joint_force, (0, self.force_dim - prev_joint_force.shape[-1])
                )
            elif prev_joint_force.shape[-1] > self.force_dim:
                prev_joint_force = prev_joint_force[:, : self.force_dim]

        # 1. Encode visual scene + joint force/impulse + active stage context
        vis_summary = self.pool_visual_tokens(vis_tokens)                      # [B, d_model]
        force_emb = self.encode_force_stream(joint_force, prev_joint_force)    # [B, d_model]
        stage_emb = self.stage_embed(active_stage_idx.clamp(0, self.num_stages - 1))  # [B, d_model]

        # Fuse into current macro-observation token: [B, 1, d_model]
        fused = torch.cat([vis_summary, force_emb, stage_emb], dim=-1)
        macro_token = self.fusion_proj(fused).unsqueeze(1)                     # [B, 1, d_model]

        # 2. Append to rolling macro-history window for O(L) temporal Mamba scan
        if macro_history is not None and macro_history.shape[1] > 0:
            seq = torch.cat([macro_history, macro_token], dim=1)
            if seq.shape[1] > self.history_window:
                seq = seq[:, -self.history_window :, :]
        else:
            seq = macro_token

        # 3. Run Temporal Mamba SSM across episode history
        encoded_seq = self.temporal_mamba(seq)                                 # [B, H_len, d_model]
        current_context = encoded_seq[:, -1, :]                                # [B, d_model]

        # 4. Predict Planner 1 outputs
        subgoal_latent = self.subgoal_head(current_context)                    # [B, subgoal_dim]
        target_keyframe = self.keyframe_head(current_context)                  # [B, action_dim]
        phase_logits = self.phase_head(current_context)                        # [B, num_stages]
        pred_phase = torch.argmax(phase_logits, dim=-1)                        # [B]
        progress_prob = self.progress_head(current_context)                    # [B, 1]
        contact_prob = self.contact_head(current_context)                      # [B, 1]
        value_est = self.value_head(current_context)                           # [B, 1]

        return {
            "subgoal_latent": subgoal_latent,
            "target_keyframe": target_keyframe,
            "phase_logits": phase_logits,
            "pred_phase": pred_phase,
            "progress_prob": progress_prob,
            "contact_prob": contact_prob,
            "value_est": value_est,
            "macro_token": macro_token,
            "updated_history": seq.detach(),
        }


# Clear alias emphasizing the Force-Visual modality role
ForceVisualSubgoalPlanner = HighLevelSubgoalPlanner


class LongHorizonTaskCoordinator:
    """
    Stateful Runtime Coordinator connecting Planner 1 (Force-Visual High-Level Brain)
    and Planner 2 (Kinematic RoboMamba-DINO-ACT Action Controller).

    Features:
      - Tracks the 6 sequential Chamber Service subtasks (or custom stage list).
      - Maintains Planner 1's rolling macro-history and previous joint-force buffer
        for temporal force-impulse (delta_tau) detection.
      - Triggers high-level updates on macro-stride OR immediately on significant
        joint force spikes (contact events such as grasping lid, scrubber contact, release).
      - Supports non-monotonic slip/failure rewind when value_est collapses unexpectedly.
    """

    def __init__(
        self,
        num_stages: int = 6,
        stage_names: Optional[List[str]] = None,
        replan_stride: int = 8,
        completion_threshold: float = 0.75,
        force_spike_threshold: float = 2.5,
        slip_value_drop_threshold: float = 0.35,
        min_steps_per_stage: int = 6,
        max_steps_per_stage: int = 180,
        flush_ensemble_on_transition: bool = True,
    ):
        self.num_stages = num_stages
        self.stage_names = stage_names or ECM2027_CHAMBER_STAGES[:num_stages]
        self.replan_stride = replan_stride
        self.completion_threshold = completion_threshold
        self.force_spike_threshold = force_spike_threshold
        self.slip_value_drop_threshold = slip_value_drop_threshold
        self.min_steps_per_stage = min_steps_per_stage
        self.max_steps_per_stage = max_steps_per_stage
        self.flush_ensemble_on_transition = flush_ensemble_on_transition

        self.reset()

    def reset(self) -> None:
        """Reset long-horizon coordinator state for a new episode."""
        self.current_stage_idx: int = 0
        self.steps_in_current_stage: int = 0
        self.total_steps: int = 0
        self.macro_history: Optional[torch.Tensor] = None
        self.prev_joint_force: Optional[torch.Tensor] = None
        self.cached_subgoal_latent: Optional[torch.Tensor] = None
        self.cached_target_keyframe: Optional[torch.Tensor] = None
        self.last_progress: float = 0.0
        self.last_contact: float = 0.0
        self.last_value: float = 0.5
        self.transition_log: List[Dict[str, Any]] = []

    @property
    def current_stage_name(self) -> str:
        idx = min(max(self.current_stage_idx, 0), len(self.stage_names) - 1)
        return self.stage_names[idx]

    def should_update_high_level(self, current_joint_force: Optional[torch.Tensor] = None) -> bool:
        """
        Determine whether Planner 1 should run on this step:
          1. Always on first step (no cached subgoal yet)
          2. On macro-replanning stride (every `replan_stride` steps)
          3. Immediately if a sharp joint force impulse (contact/release event) is detected!
        """
        if self.cached_subgoal_latent is None:
            return True
        if self.total_steps % self.replan_stride == 0:
            return True
        if current_joint_force is not None and self.prev_joint_force is not None:
            try:
                f_cur = current_joint_force.detach().float()
                f_prev = self.prev_joint_force.detach().float()
                if f_cur.shape == f_prev.shape:
                    delta_norm = float(torch.norm(f_cur - f_prev, p=2).item())
                    if delta_norm >= self.force_spike_threshold:
                        return True
            except Exception:
                pass
        return False

    def step(
        self,
        planner_out: Dict[str, torch.Tensor],
        current_joint_force: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, bool, Dict[str, Any]]:
        """
        Update task phase state from Planner 1 outputs and check for forward transitions
        or slip-triggered recovery rewinds.
        """
        self.macro_history = planner_out["updated_history"]
        self.cached_subgoal_latent = planner_out["subgoal_latent"]
        if "target_keyframe" in planner_out:
            self.cached_target_keyframe = planner_out["target_keyframe"]
        if current_joint_force is not None:
            self.prev_joint_force = current_joint_force.detach().clone()

        progress_val = float(planner_out["progress_prob"][0, 0].item())
        contact_val = float(planner_out.get("contact_prob", torch.zeros(1, 1))[0, 0].item())
        value_val = float(planner_out["value_est"][0, 0].item())
        pred_stage = int(planner_out["pred_phase"][0].item())

        value_drop = self.last_value - value_val
        self.last_progress = progress_val
        self.last_contact = contact_val
        self.last_value = value_val
        self.steps_in_current_stage += 1
        self.total_steps += 1

        phase_changed = False
        prev_stage = self.current_stage_idx

        # Rule 0: Slip / Failure Rewind (non-monotonic recovery if value collapses & contact lost)
        if (
            self.steps_in_current_stage >= self.min_steps_per_stage
            and self.current_stage_idx > 0
            and value_drop >= self.slip_value_drop_threshold
            and contact_val < 0.25
            and pred_stage < self.current_stage_idx
        ):
            self.current_stage_idx = pred_stage
            phase_changed = True
            reason = f"slip_rewind(val_drop={value_drop:.2f}, contact={contact_val:.2f})"

        # Rule 1: High subgoal completion confidence after minimum dwell steps
        elif (
            self.steps_in_current_stage >= self.min_steps_per_stage
            and progress_val >= self.completion_threshold
            and self.current_stage_idx < self.num_stages - 1
        ):
            self.current_stage_idx += 1
            phase_changed = True
            reason = f"completion_prob={progress_val:.2f}>={self.completion_threshold}"

        # Rule 2: Planner classifier strongly predicts next sequential stage
        elif (
            self.steps_in_current_stage >= self.min_steps_per_stage
            and pred_stage == self.current_stage_idx + 1
            and progress_val >= 0.5
        ):
            self.current_stage_idx = pred_stage
            phase_changed = True
            reason = f"predicted_next_stage={pred_stage}"

        # Rule 3: Stage timeout safeguard
        elif (
            self.steps_in_current_stage >= self.max_steps_per_stage
            and self.current_stage_idx < self.num_stages - 1
        ):
            self.current_stage_idx += 1
            phase_changed = True
            reason = f"stage_timeout={self.max_steps_per_stage}"
        else:
            reason = "in_progress"

        if phase_changed:
            self.transition_log.append({
                "step": self.total_steps,
                "from_stage": prev_stage,
                "to_stage": self.current_stage_idx,
                "stage_name": self.current_stage_name,
                "progress_prob": progress_val,
                "contact_prob": contact_val,
                "value_est": value_val,
                "reason": reason,
            })
            self.steps_in_current_stage = 0

        info = {
            "stage_idx": self.current_stage_idx,
            "stage_name": self.current_stage_name,
            "phase_changed": phase_changed,
            "progress_prob": progress_val,
            "contact_prob": contact_val,
            "value_est": value_val,
            "steps_in_stage": self.steps_in_current_stage,
            "total_steps": self.total_steps,
            "transition_reason": reason,
        }
        return self.cached_subgoal_latent, phase_changed, info
