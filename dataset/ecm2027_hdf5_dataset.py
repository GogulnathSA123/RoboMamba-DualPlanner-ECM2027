"""
Native Multi-Episode HDF5 Dataset Loader for Singapore ECM 2027 (sgeaichallenge/ecm2027_sim_data).

Designed for multi-GPU / remote training PCs with PyTorch DataLoader(num_workers > 0):
  - Reads unpacked `galbot_success.hdf5` files directly under `data/demo_0/`:
      * actions:                            (T, 20)   [7 L-Arm, 7 R-Arm, 1 L-Grip (14), 1 R-Grip (15), 4 Wheels]
      * obs/joint_pos:                      (T, 77)   (Planner 2 kinematics)
      * obs/joint_vel:                      (T, 77)   (Planner 2 kinematics)
      * obs/eef_pos:                        (T, 2, 3) (Planner 2 kinematics)
      * obs/eef_quat:                       (T, 2, 4) (Planner 2 kinematics)
      * obs/gripper_pos:                    (T, 2)    (Planner 2 kinematics)
      * joint_targets/joint_effort_target:  (T, 308)  (Planner 1 dedicated Joint Force/Effort stream!)
      * Camera RGB streams: auto-discovered inside `obs/` HDF5 datasets OR paired MP4 video files.
  - Lazy per-worker HDF5 file handles so multi-worker PyTorch DataLoader works cleanly on Linux/Windows.
  - Automatic unsupervised Force + Gripper keyframe segmentation for Planner 1 (zero language, zero process_score).
"""

import os
import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import Dataset

try:
    import h5py
except ImportError:
    h5py = None

from .hf_dataset import segment_episode_by_force_and_gripper


CAMERA_ALIAS_GROUPS = [
    (
        "first_person_camera_rgb",
        "observation.images.first_person_camera_rgb",
        "first_person_camera",
        "head_camera_rgb",
        "head_rgb",
    ),
    (
        "left_hand_camera_rgb",
        "observation.images.left_hand_camera_rgb",
        "left_hand_camera",
        "left_wrist_rgb",
    ),
    (
        "right_hand_camera_rgb",
        "observation.images.right_hand_camera_rgb",
        "right_hand_camera",
        "right_wrist_rgb",
    ),
]


def _find_hdf5_files(data_dir: str) -> List[str]:
    """Recursively locate all `galbot_success.hdf5` (or `*.hdf5` / `*.h5`) episode files."""
    root = Path(data_dir)
    if root.is_file() and root.suffix in {".hdf5", ".h5"}:
        return [str(root)]

    preferred = sorted(str(p) for p in root.rglob("galbot_success.hdf5"))
    if preferred:
        return preferred

    fallback = sorted(
        str(p) for p in list(root.rglob("*.hdf5")) + list(root.rglob("*.h5"))
    )
    return fallback


def _resolve_demo_group(h5_file) -> "h5py.Group":
    """Return `data/demo_0` (or the first demo group under `data/`, or root)."""
    if "data" in h5_file:
        data_grp = h5_file["data"]
        if "demo_0" in data_grp:
            return data_grp["demo_0"]
        keys = sorted(data_grp.keys())
        if keys:
            return data_grp[keys[0]]
    return h5_file


def _find_camera_keys_in_obs(obs_grp) -> List[Optional[str]]:
    """Match the 3 GalBot camera RGB keys inside HDF5 `obs/` group."""
    obs_keys = list(obs_grp.keys())
    matched: List[Optional[str]] = []
    for aliases in CAMERA_ALIAS_GROUPS:
        found = None
        for alias in aliases:
            if alias in obs_grp:
                found = alias
                break
        if found is None:
            # Substring fallback
            token = aliases[0].split("_")[0]  # first, left, right
            for k in obs_keys:
                kl = k.lower()
                if token in kl and ("rgb" in kl or "cam" in kl or "image" in kl):
                    if k not in matched:
                        found = k
                        break
        matched.append(found)
    return matched


class ECM2027HDF5Dataset(Dataset):
    """
    Portable multi-episode HDF5 dataset for the Singapore ECM 2027 ChamberService benchmark.

    Modality split:
      - Planner 1 receives `joint_force` (`joint_targets/joint_effort_target` or `obs/joint_effort`)
        plus `prev_joint_force` and DINOv2 camera tokens.
      - Planner 2 receives `state` (concatenated kinematic vector: `obs/joint_pos`, `obs/joint_vel`,
        `obs/eef_pos`, `obs/eef_quat`, `obs/gripper_pos`) and DINOv2 camera tokens.
    """

    def __init__(
        self,
        data_dir: str,
        chunk_size: int = 32,
        use_dual_planner: bool = True,
        include_joint_vel: bool = True,
        include_eef_pose: bool = True,
        force_dim: Optional[int] = None,
        gripper_indices: Optional[List[int]] = None,
        num_stages: int = 6,
        keyframe_horizon: int = 64,
        max_episodes: Optional[int] = None,
        frame_stride: int = 1,
    ):
        super().__init__()
        if h5py is None:
            raise ImportError("`h5py` is required for ECM2027HDF5Dataset. Install via `pip install h5py`.")

        self.data_dir = data_dir
        self.chunk_size = chunk_size
        self.use_dual_planner = use_dual_planner
        self.include_joint_vel = include_joint_vel
        self.include_eef_pose = include_eef_pose
        self.gripper_indices = gripper_indices if gripper_indices is not None else [14, 15]
        self.num_stages = num_stages
        self.keyframe_horizon = keyframe_horizon
        self.frame_stride = max(1, int(frame_stride))

        self.hdf5_paths = _find_hdf5_files(data_dir)
        if not self.hdf5_paths:
            raise FileNotFoundError(
                f"No HDF5 episode files found under '{data_dir}'. "
                f"Run `python scripts/download_ecm2027_data.py --out_dir {data_dir}` first."
            )
        if max_episodes is not None and max_episodes > 0:
            self.hdf5_paths = self.hdf5_paths[:max_episodes]

        # Image transforms for DINOv2 (224x224, ImageNet z-scoring)
        self.image_transform = T.Compose([
            T.Resize((224, 224), antialias=True),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Lazy per-worker HDF5 file handle cache (safe for num_workers > 0)
        self._worker_handles: Dict[int, "h5py.File"] = {}

        # Per-episode RAM arrays for low-dimensional kinematics, forces, actions, and Planner 1 labels
        self.ep_states: List[torch.Tensor] = []
        self.ep_forces: List[torch.Tensor] = []
        self.ep_actions: List[torch.Tensor] = []
        self.ep_cam_keys: List[List[Optional[str]]] = []
        self.ep_stage_ids: List[torch.Tensor] = []
        self.ep_progress: List[torch.Tensor] = []
        self.ep_target_keyframes: List[torch.Tensor] = []
        self.ep_contact_flags: List[torch.Tensor] = []

        # Flat index mapping: global_idx -> (ep_idx, local_t)
        self.index_map: List[Tuple[int, int]] = []

        print(f"[ECM2027HDF5Dataset] Scanning {len(self.hdf5_paths)} HDF5 episodes from '{data_dir}'...")
        detected_force_dim = None
        valid_paths = []

        for ep_idx_raw, path in enumerate(self.hdf5_paths):
            try:
                with h5py.File(path, "r") as f:
                    demo = _resolve_demo_group(f)
                    if "actions" not in demo or "obs" not in demo:
                        print(f"  [Skip] Missing 'actions' or 'obs' in {path}")
                        continue

                    actions_np = np.asarray(demo["actions"][:], dtype=np.float32)
                    T_ep = actions_np.shape[0]
                    if T_ep < 2:
                        continue

                    obs_grp = demo["obs"]

                    # --- Build Planner 2 Kinematic State Vector ---
                    kin_parts = []
                    if "joint_pos" in obs_grp:
                        kin_parts.append(np.asarray(obs_grp["joint_pos"][:], dtype=np.float32).reshape(T_ep, -1))
                    if self.include_joint_vel and "joint_vel" in obs_grp:
                        kin_parts.append(np.asarray(obs_grp["joint_vel"][:], dtype=np.float32).reshape(T_ep, -1))
                    if self.include_eef_pose:
                        if "eef_pos" in obs_grp:
                            kin_parts.append(np.asarray(obs_grp["eef_pos"][:], dtype=np.float32).reshape(T_ep, -1))
                        if "eef_quat" in obs_grp:
                            kin_parts.append(np.asarray(obs_grp["eef_quat"][:], dtype=np.float32).reshape(T_ep, -1))
                    if "gripper_pos" in obs_grp:
                        kin_parts.append(np.asarray(obs_grp["gripper_pos"][:], dtype=np.float32).reshape(T_ep, -1))

                    if not kin_parts:
                        raise KeyError(f"No kinematic obs fields found in {path} (obs keys: {list(obs_grp.keys())})")
                    state_np = np.concatenate(kin_parts, axis=-1)

                    # --- Extract Planner 1 Dedicated Joint Force / Effort Stream ---
                    force_np = None
                    if "joint_targets" in demo and "joint_effort_target" in demo["joint_targets"]:
                        force_np = np.asarray(demo["joint_targets"]["joint_effort_target"][:], dtype=np.float32).reshape(T_ep, -1)
                    else:
                        for f_key in ("joint_effort", "joint_force", "joint_torque", "effort", "force"):
                            if f_key in obs_grp:
                                force_np = np.asarray(obs_grp[f_key][:], dtype=np.float32).reshape(T_ep, -1)
                                break

                    if force_np is None:
                        # Fallback dynamic effort proxy if an older HDF5 lacks joint_effort_target
                        vel = np.diff(actions_np, axis=0, prepend=actions_np[:1])
                        acc = np.diff(vel, axis=0, prepend=vel[:1])
                        force_np = vel + acc

                    if force_dim is not None:
                        if force_np.shape[-1] < force_dim:
                            pad = np.zeros((T_ep, force_dim - force_np.shape[-1]), dtype=np.float32)
                            force_np = np.concatenate([force_np, pad], axis=-1)
                        elif force_np.shape[-1] > force_dim:
                            force_np = force_np[:, :force_dim]
                    detected_force_dim = force_np.shape[-1]

                    cam_keys = _find_camera_keys_in_obs(obs_grp)

                    ep_idx = len(self.ep_actions)
                    valid_paths.append(path)
                    self.ep_states.append(torch.from_numpy(state_np))
                    self.ep_forces.append(torch.from_numpy(force_np))
                    self.ep_actions.append(torch.from_numpy(actions_np))
                    self.ep_cam_keys.append(cam_keys)

                    if self.use_dual_planner:
                        s_ids, prog, kf, contact = segment_episode_by_force_and_gripper(
                            forces=force_np,
                            actions=actions_np,
                            gripper_indices=self.gripper_indices,
                            num_stages=self.num_stages,
                            keyframe_horizon=self.keyframe_horizon,
                        )
                        self.ep_stage_ids.append(torch.from_numpy(s_ids))
                        self.ep_progress.append(torch.from_numpy(prog))
                        self.ep_target_keyframes.append(torch.from_numpy(kf))
                        self.ep_contact_flags.append(torch.from_numpy(contact))

                    for t in range(0, T_ep, self.frame_stride):
                        self.index_map.append((ep_idx, t))
            except Exception as e:
                print(f"  [Warning] Failed reading {path}: {e}")

        self.hdf5_paths = valid_paths
        if len(self.ep_actions) == 0:
            raise RuntimeError(f"No valid episodes could be loaded from '{data_dir}'.")

        self.state_dim = int(self.ep_states[0].shape[-1])
        self.force_dim = int(detected_force_dim or self.ep_forces[0].shape[-1])
        self.action_dim = int(self.ep_actions[0].shape[-1])
        self.stats = self._compute_stats()

        print(
            f"[ECM2027HDF5Dataset] Loaded {len(self.ep_actions)} episodes ({len(self.index_map)} samples) | "
            f"state_dim={self.state_dim} | force_dim={self.force_dim} | action_dim={self.action_dim} | "
            f"cam_keys_ep0={self.ep_cam_keys[0]}"
        )

    def _compute_stats(self) -> Dict[str, torch.Tensor]:
        all_s = torch.cat(self.ep_states, dim=0)
        all_f = torch.cat(self.ep_forces, dim=0)
        all_a = torch.cat(self.ep_actions, dim=0)
        return {
            "state_mean": all_s.mean(dim=0),
            "state_std": torch.clamp(all_s.std(dim=0), min=1e-5),
            "force_mean": all_f.mean(dim=0),
            "force_std": torch.clamp(all_f.std(dim=0), min=1e-5),
            "action_mean": all_a.mean(dim=0),
            "action_std": torch.clamp(all_a.std(dim=0), min=1e-5),
        }

    def _get_h5_handle(self, ep_idx: int) -> "h5py.File":
        if ep_idx not in self._worker_handles:
            # Keep open handle cache bounded per worker to avoid OS FD limits on 900 episodes
            if len(self._worker_handles) >= 32:
                oldest_key = next(iter(self._worker_handles))
                try:
                    self._worker_handles[oldest_key].close()
                except Exception:
                    pass
                del self._worker_handles[oldest_key]
            self._worker_handles[ep_idx] = h5py.File(self.hdf5_paths[ep_idx], "r", swmr=True)
        return self._worker_handles[ep_idx]

    def _read_camera_tensors(self, ep_idx: int, t: int) -> torch.Tensor:
        cam_keys = self.ep_cam_keys[ep_idx]
        if all(k is None for k in cam_keys):
            return torch.zeros(3, 3, 224, 224, dtype=torch.float32)

        f = self._get_h5_handle(ep_idx)
        obs_grp = _resolve_demo_group(f)["obs"]
        tensors = []
        for k in cam_keys:
            if k is not None and k in obs_grp:
                raw = np.asarray(obs_grp[k][t])
                img = torch.from_numpy(raw)
                if img.ndim == 3 and img.shape[-1] in (3, 4):
                    img = img[..., :3].permute(2, 0, 1)
                img = img.float()
                if img.max() > 1.0:
                    img = img / 255.0
                img = self.image_transform(img)
            else:
                img = torch.zeros(3, 224, 224, dtype=torch.float32)
            tensors.append(img)
        return torch.stack(tensors, dim=0)  # [3, 3, 224, 224]

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx, t = self.index_map[idx]
        T_ep = self.ep_actions[ep_idx].shape[0]

        imgs = self._read_camera_tensors(ep_idx, t)
        state = self.ep_states[ep_idx][t]
        joint_force = self.ep_forces[ep_idx][t]
        prev_joint_force = self.ep_forces[ep_idx][max(t - 1, 0)]

        # Episode-safe action chunk [chunk_size, action_dim]
        indices = [min(t + offset, T_ep - 1) for offset in range(self.chunk_size)]
        action_chunk = self.ep_actions[ep_idx][indices]

        sample = {
            "images": imgs,
            "state": state,
            "joint_force": joint_force,
            "prev_joint_force": prev_joint_force,
            "action": action_chunk,
        }

        if self.use_dual_planner:
            sample["stage_id"] = self.ep_stage_ids[ep_idx][t]
            sample["progress"] = self.ep_progress[ep_idx][t]
            sample["target_keyframe"] = self.ep_target_keyframes[ep_idx][t]
            sample["contact_flag"] = self.ep_contact_flags[ep_idx][t]

        return sample

    def __del__(self):
        for handle in getattr(self, "_worker_handles", {}).values():
            try:
                handle.close()
            except Exception:
                pass
