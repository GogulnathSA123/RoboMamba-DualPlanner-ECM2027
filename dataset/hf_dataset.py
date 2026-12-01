import torch
import torchvision.transforms as T
import numpy as np
from typing import Optional, List, Dict, Tuple
from torch.utils.data import Dataset

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    LeRobotDataset = None


def segment_episode_by_force_and_gripper(
    forces: np.ndarray,
    actions: np.ndarray,
    gripper_indices: List[int],
    num_stages: int = 6,
    keyframe_horizon: int = 64,
    force_z_thresh: float = 1.75,
    min_segment_gap: int = 15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Unsupervised Physical Sub-Stage & Keyframe Segmentation (Zero Language, Zero Process Score):
    Extracts sub-stage boundaries and next-keyframe targets purely from:
      1. Joint force/torque impulses ||tau_t - tau_{t-1}||_2 (lid lift, part pull, scrubber contacts, seating)
      2. Gripper state flips (open <-> close on left/right gripper channels)

    Args:
        forces:          [T, force_dim] joint force sequence for one episode
        actions:         [T, action_dim] action sequence for one episode
        gripper_indices: indices of gripper channels in actions (e.g., [14, 15] for GalBot)
        num_stages:      number of discrete sub-stages (e.g., 6 for ECM 2027 Chamber Service)
        keyframe_horizon: maximum lookahead steps for next keyframe target
        force_z_thresh:  z-score threshold on force impulse magnitude for contact events
        min_segment_gap: minimum steps between consecutive detected keyframes

    Returns:
        stage_ids:        [T] int64 in [0, num_stages - 1]
        progress:         [T] float32 in [0.0, 1.0] intra-stage completion ramp
        target_keyframes: [T, action_dim] float32 next physical keyframe action pose
        contact_flags:    [T] float32 in {0.0, 1.0} active contact / payload load indicator
    """
    T, action_dim = actions.shape
    if T <= 1:
        return (
            np.zeros(T, dtype=np.int64),
            np.ones(T, dtype=np.float32),
            actions.astype(np.float32).copy(),
            np.zeros(T, dtype=np.float32),
        )

    # 1. Force magnitude & force impulse ||tau_t - tau_{t-1}||_2
    force_mag = np.linalg.norm(forces, axis=-1)
    delta_force = np.diff(forces, axis=0, prepend=forces[:1])
    impulse_mag = np.linalg.norm(delta_force, axis=-1)

    imp_mean, imp_std = impulse_mag.mean(), max(impulse_mag.std(), 1e-6)
    f_mean, f_std = force_mag.mean(), max(force_mag.std(), 1e-6)

    force_events = np.where(impulse_mag > imp_mean + force_z_thresh * imp_std)[0]
    contact_flags = (force_mag > f_mean + 0.5 * f_std).astype(np.float32)

    # 2. Gripper flip events (open <-> close)
    gripper_events = []
    valid_g = [g for g in gripper_indices if 0 <= g < action_dim]
    for g in valid_g:
        g_diff = np.abs(np.diff(actions[:, g], prepend=actions[0, g]))
        flips = np.where(g_diff > 0.5)[0]
        gripper_events.extend(flips.tolist())

    # 3. Merge and deduplicate candidate keyframes with min_segment_gap
    raw_events = sorted(set(force_events.tolist() + gripper_events))
    keyframes = [0]
    for idx in raw_events:
        if idx - keyframes[-1] >= min_segment_gap and idx < T - 1:
            keyframes.append(idx)
    if keyframes[-1] != T - 1:
        keyframes.append(T - 1)

    # 4. Build per-frame target_keyframes (next detected keyframe OR t + keyframe_horizon)
    target_keyframes = np.zeros((T, action_dim), dtype=np.float32)
    progress = np.zeros(T, dtype=np.float32)
    stage_ids = np.zeros(T, dtype=np.int64)

    num_kf_segments = max(len(keyframes) - 1, 1)
    for seg_i in range(num_kf_segments):
        start_t = keyframes[seg_i]
        end_t = keyframes[seg_i + 1]
        seg_len = max(end_t - start_t, 1)
        # Map detected contact segments monotonically into [0, num_stages - 1]
        mapped_stage = min(int((seg_i * num_stages) / num_kf_segments), num_stages - 1)

        end_inclusive = end_t + 1 if seg_i == num_kf_segments - 1 else end_t
        for t in range(start_t, min(end_inclusive, T)):
            stage_ids[t] = mapped_stage
            progress[t] = float(np.clip((t - start_t) / seg_len, 0.0, 1.0))
            next_kf_idx = min(end_t, t + keyframe_horizon, T - 1)
            target_keyframes[t] = actions[next_kf_idx]

    return stage_ids, progress, target_keyframes, contact_flags


class DINOv2LeRobotDataset(Dataset):
    """
    Dataset wrapper for LeRobot datasets formatted for Modality-Split Dual-Planner
    RoboMamba-DINO-ACT training:
      - Multi-camera RGB streams (224x224 ImageNet z-scored)
      - Kinematic proprioceptive state stream (for Planner 2)
      - Dedicated Joint Force / Torque stream + previous-step force (for Planner 1)
      - Automatic unsupervised force + gripper keyframe/sub-stage labels (stage_id, progress,
        target_keyframe, contact_flag) without requiring process_score or language prompts.
    """

    def __init__(
        self,
        repo_id: str = "rocochallenge2025/ecm2027_sim_data",
        camera_keys: Optional[List[str]] = None,
        chunk_size: int = 32,
        revision: str = "main",
        use_dual_planner: bool = True,
        force_key: Optional[str] = None,
        force_indices: Optional[List[int]] = None,
        force_dim: int = 20,
        gripper_indices: Optional[List[int]] = None,
        num_stages: int = 6,
        keyframe_horizon: int = 64,
    ):
        super().__init__()
        self.repo_id = repo_id
        self.chunk_size = chunk_size
        self.revision = revision
        self.use_dual_planner = use_dual_planner
        self.force_key = force_key
        self.force_indices = force_indices
        self.force_dim = force_dim
        self.gripper_indices = gripper_indices if gripper_indices is not None else [14, 15]
        self.num_stages = num_stages
        self.keyframe_horizon = keyframe_horizon

        if camera_keys is None:
            self.camera_keys = [
                "observation.images.first_person_camera_rgb",
                "observation.images.left_hand_camera_rgb",
                "observation.images.right_hand_camera_rgb",
            ]
        else:
            self.camera_keys = camera_keys

        if LeRobotDataset is None:
            raise ImportError(
                "LeRobotDataset is required to load HuggingFace LeRobot datasets. "
                "Activate your lerobot/ecm2027 conda environment or install `lerobot`."
            )
        print(f"Loading LeRobot dataset '{repo_id}' (revision='{revision}') from HuggingFace...")
        self.dataset = LeRobotDataset(repo_id, revision=revision)

        # Build episode start/end boundary maps for safe chunking and per-episode segmentation
        self.episode_starts, self.episode_ends, self.episode_ranges = self._build_episode_index()

        # Image transforms: resize -> 224x224, then ImageNet z-scoring
        self.image_transform = T.Compose([
            T.Resize((224, 224), antialias=True),
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Pre-load trajectories into RAM to eliminate disk I/O stalls during chunk & force slicing
        print("Pre-loading state, action, and joint-force trajectories into memory...")
        self.all_actions = torch.tensor(np.array(self.dataset.hf_dataset["action"]), dtype=torch.float32)
        self.all_states = torch.tensor(np.array(self.dataset.hf_dataset["observation.state"]), dtype=torch.float32)
        self.all_forces = self._load_or_derive_force_stream()

        # Precompute unsupervised force + gripper sub-stage targets for Planner 1
        if self.use_dual_planner:
            self._build_planner1_targets()

        self.stats = self._compute_stats()

    def _build_episode_index(self) -> Tuple[Dict[int, int], Dict[int, int], List[Tuple[int, int]]]:
        """Build mappings from each frame index to its episode start/end indices."""
        episode_starts: Dict[int, int] = {}
        episode_ends: Dict[int, int] = {}
        episode_ranges: List[Tuple[int, int]] = []
        try:
            episodes = [x.item() if hasattr(x, "item") else int(x) for x in self.dataset.hf_dataset["episode_index"]]
            current_ep = episodes[0]
            ep_start = 0
            for i in range(len(episodes)):
                if i == len(episodes) - 1 or episodes[i + 1] != current_ep:
                    episode_ranges.append((ep_start, i))
                    for j in range(ep_start, i + 1):
                        episode_starts[j] = ep_start
                        episode_ends[j] = i
                    if i < len(episodes) - 1:
                        current_ep = episodes[i + 1]
                        ep_start = i + 1
        except (AttributeError, KeyError):
            last_idx = len(self.dataset) - 1
            episode_ranges.append((0, last_idx))
            for i in range(len(self.dataset)):
                episode_starts[i] = 0
                episode_ends[i] = last_idx

        print(f"Built episode index: {len(episode_ranges)} episodes detected.")
        return episode_starts, episode_ends, episode_ranges

    def _load_or_derive_force_stream(self) -> torch.Tensor:
        """
        Load dedicated joint force/torque stream for Planner 1:
          1. Explicit `force_key` column in HF dataset (e.g., observation.joint_force / observation.effort)
          2. Auto-detect any force/effort/torque column in HF dataset
          3. Slice `force_indices` from `observation.state` if forces are packed into state
          4. Fallback: compute dynamic effort proxy (action/state finite-difference acceleration)
             so training works immediately even before raw force columns are added to the parquet.
        """
        hf_cols = list(self.dataset.hf_dataset.column_names)
        candidate_keys = []
        if self.force_key:
            candidate_keys.append(self.force_key)
        candidate_keys.extend([
            "observation.joint_force",
            "observation.joint_effort",
            "observation.joint_torque",
            "observation.effort",
            "observation.force",
            "joint_force",
            "joint_effort",
        ])

        for key in candidate_keys:
            if key in hf_cols:
                print(f"[Planner 1 Force Stream] Loaded dedicated column '{key}' from dataset!")
                f = torch.tensor(np.array(self.dataset.hf_dataset[key]), dtype=torch.float32)
                return self._fit_force_dim(f)

        if self.force_indices is not None and len(self.force_indices) > 0:
            print(f"[Planner 1 Force Stream] Slicing {len(self.force_indices)} force channels from observation.state.")
            f = self.all_states[:, self.force_indices]
            return self._fit_force_dim(f)

        # Fallback dynamic effort proxy: per-episode action velocity/acceleration dynamics [N, action_dim]
        print(
            "[Planner 1 Force Stream] No dedicated force column found in dataset yet. "
            "Using episode-safe dynamic effort proxy (delta-action impulse) until force column is recorded."
        )
        acts_np = self.all_actions.numpy()
        proxy = np.zeros_like(acts_np, dtype=np.float32)
        for ep_start, ep_end in self.episode_ranges:
            ep_act = acts_np[ep_start : ep_end + 1]
            vel = np.diff(ep_act, axis=0, prepend=ep_act[:1])
            acc = np.diff(vel, axis=0, prepend=vel[:1])
            proxy[ep_start : ep_end + 1] = vel + acc
        return self._fit_force_dim(torch.from_numpy(proxy))

    def _fit_force_dim(self, f: torch.Tensor) -> torch.Tensor:
        if f.ndim == 1:
            f = f.unsqueeze(-1)
        if f.shape[-1] < self.force_dim:
            f = torch.nn.functional.pad(f, (0, self.force_dim - f.shape[-1]))
        elif f.shape[-1] > self.force_dim:
            f = f[:, : self.force_dim]
        return f

    def _build_planner1_targets(self) -> None:
        """Run unsupervised force + gripper keyframe segmentation on every episode."""
        N = len(self.all_actions)
        action_dim = self.all_actions.shape[-1]
        self.all_stage_ids = torch.zeros(N, dtype=torch.long)
        self.all_progress = torch.zeros(N, dtype=torch.float32)
        self.all_target_keyframes = torch.zeros(N, action_dim, dtype=torch.float32)
        self.all_contact_flags = torch.zeros(N, dtype=torch.float32)

        forces_np = self.all_forces.numpy()
        actions_np = self.all_actions.numpy()

        for ep_start, ep_end in self.episode_ranges:
            s_ids, prog, kf, contact = segment_episode_by_force_and_gripper(
                forces=forces_np[ep_start : ep_end + 1],
                actions=actions_np[ep_start : ep_end + 1],
                gripper_indices=self.gripper_indices,
                num_stages=self.num_stages,
                keyframe_horizon=self.keyframe_horizon,
            )
            sl = slice(ep_start, ep_end + 1)
            self.all_stage_ids[sl] = torch.from_numpy(s_ids)
            self.all_progress[sl] = torch.from_numpy(prog)
            self.all_target_keyframes[sl] = torch.from_numpy(kf)
            self.all_contact_flags[sl] = torch.from_numpy(contact)

        print(
            f"[Planner 1 Auto-Segmentation] Built force+gripper targets across {len(self.episode_ranges)} episodes "
            f"(stages=0..{self.num_stages - 1}, contact_ratio={self.all_contact_flags.mean().item():.2%})."
        )

    def _compute_stats(self) -> Dict[str, torch.Tensor]:
        """Extract state, action, and force mean/std statistics for policy normalization buffers."""
        print("Extracting state/action/force normalization statistics...")
        meta_stats = self.dataset.meta.stats

        state_mean = torch.tensor(meta_stats["observation.state"]["mean"], dtype=torch.float32)
        state_std = torch.clamp(torch.tensor(meta_stats["observation.state"]["std"], dtype=torch.float32), min=1e-5)

        action_mean = torch.tensor(meta_stats["action"]["mean"], dtype=torch.float32)
        action_std = torch.clamp(torch.tensor(meta_stats["action"]["std"], dtype=torch.float32), min=1e-5)

        force_mean = self.all_forces.mean(dim=0)
        force_std = torch.clamp(self.all_forces.std(dim=0), min=1e-5)

        return {
            "state_mean": state_mean,
            "state_std": state_std,
            "force_mean": force_mean,
            "force_std": force_std,
            "action_mean": action_mean,
            "action_std": action_std,
        }

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.dataset[idx]

        # --- Process Multi-Camera RGB [Num_Cameras, 3, 224, 224] ---
        processed_imgs = []
        for key in self.camera_keys:
            img = item.get(key)
            if img is None:
                for k in item.keys():
                    if k.endswith(key.split(".")[-1]):
                        img = item[k]
                        break
            if img is None:
                raise KeyError(f"Camera key '{key}' not found in dataset item. Available keys: {list(item.keys())}")

            if isinstance(img, np.ndarray):
                img = torch.from_numpy(img)
            if img.ndim == 3 and img.shape[-1] in [3, 4]:
                img = img[..., :3].permute(2, 0, 1)

            processed_imgs.append(self.image_transform(img))

        imgs_tensor = torch.stack(processed_imgs, dim=0)

        # --- Extract Kinematic State & Joint Force ---
        state = self.all_states[idx]
        joint_force = self.all_forces[idx]
        ep_start = self.episode_starts.get(idx, 0)
        prev_joint_force = self.all_forces[max(idx - 1, ep_start)]

        # --- Extract Episode-Safe Action Chunk [chunk_size, action_dim] ---
        episode_end = self.episode_ends.get(idx, len(self.dataset) - 1)
        indices = [min(idx + offset, episode_end) for offset in range(self.chunk_size)]
        action_chunk_tensor = self.all_actions[indices]

        sample = {
            "images": imgs_tensor,
            "state": state,
            "joint_force": joint_force,
            "prev_joint_force": prev_joint_force,
            "action": action_chunk_tensor,
        }

        if self.use_dual_planner:
            sample["stage_id"] = self.all_stage_ids[idx]
            sample["progress"] = self.all_progress[idx]
            sample["target_keyframe"] = self.all_target_keyframes[idx]
            sample["contact_flag"] = self.all_contact_flags[idx]

        return sample
