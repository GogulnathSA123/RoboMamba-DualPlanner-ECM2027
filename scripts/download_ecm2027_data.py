#!/usr/bin/env python3
"""
Download & unpack ECM 2027 ChamberService HDF5 demonstrations from HuggingFace
(`sgeaichallenge/ecm2027_sim_data`) onto a remote GPU training PC.

Examples:
  # Download first 20 episodes from batch1 (fast start):
  python scripts/download_ecm2027_data.py --batch batch1 --num_episodes 20 --out_dir ./data/ecm2027

  # Download all episodes from batch1 and delete .tar.gz archives after extraction to save disk space:
  python scripts/download_ecm2027_data.py --batch batch1 --num_episodes -1 --out_dir ./data/ecm2027 --delete_archives

  # Inspect schema of an already downloaded HDF5 file:
  python scripts/download_ecm2027_data.py --inspect_only ./data/ecm2027
"""

import os
import tarfile
import argparse
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download


def inspect_first_hdf5(root_dir: str) -> None:
    try:
        import h5py
    except ImportError:
        print("Install `h5py` to inspect HDF5 tensors (`pip install h5py`).")
        return

    h5_files = sorted(Path(root_dir).rglob("galbot_success.hdf5"))
    if not h5_files:
        h5_files = sorted(Path(root_dir).rglob("*.hdf5"))
    if not h5_files:
        print(f"No HDF5 files found under {root_dir}.")
        return

    sample_file = str(h5_files[0])
    print(f"\n=== Inspecting HDF5 Schema: {sample_file} (Total HDF5 files: {len(h5_files)}) ===")
    with h5py.File(sample_file, "r") as f:
        def _visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  {name:<48s} shape={str(obj.shape):<20s} dtype={obj.dtype}")
        f.visititems(_visitor)


def main():
    parser = argparse.ArgumentParser(description="Download ECM 2027 HDF5 episodes from HuggingFace")
    parser.add_argument("--repo_id", type=str, default="sgeaichallenge/ecm2027_sim_data")
    parser.add_argument("--batch", type=str, default="batch1", choices=["batch1", "batch2", "batch3", "batch4", "all"])
    parser.add_argument("--num_episodes", type=int, default=20, help="Number of episodes to download (-1 for all)")
    parser.add_argument("--out_dir", type=str, default="./data/ecm2027")
    parser.add_argument("--delete_archives", action="store_true", help="Remove .tar.gz after unpacking to save disk")
    parser.add_argument("--inspect_only", type=str, default=None, help="Only inspect existing HDF5 directory")
    args = parser.parse_args()

    if args.inspect_only:
        inspect_first_hdf5(args.inspect_only)
        return

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    print(f"Listing archives in HuggingFace dataset '{args.repo_id}'...")
    info = api.dataset_info(args.repo_id)

    prefix = "Roco_ChamberTask/" if args.batch == "all" else f"Roco_ChamberTask/{args.batch}/"
    archives = sorted(
        f.rfilename for f in info.siblings
        if f.rfilename.startswith(prefix) and f.rfilename.endswith(".tar.gz")
    )

    if not archives:
        raise RuntimeError(f"No .tar.gz archives found under prefix '{prefix}' in {args.repo_id}")

    if args.num_episodes > 0:
        archives = archives[: args.num_episodes]

    print(f"Selected {len(archives)} episodes from '{prefix}' -> saving into '{out_path.resolve()}'")

    for i, rfilename in enumerate(archives, 1):
        ep_stem = Path(rfilename).name.replace(".tar.gz", "")
        ep_out_dir = out_path / args.batch / ep_stem
        existing_h5 = list(ep_out_dir.rglob("galbot_success.hdf5")) if ep_out_dir.exists() else []
        if existing_h5:
            print(f"[{i}/{len(archives)}] Already extracted: {existing_h5[0]}")
            continue

        print(f"[{i}/{len(archives)}] Downloading {rfilename}...")
        local_tar = hf_hub_download(
            repo_id=args.repo_id,
            filename=rfilename,
            repo_type="dataset",
            local_dir=str(out_path / "_downloads"),
        )

        ep_out_dir.mkdir(parents=True, exist_ok=True)
        print(f"  -> Extracting to {ep_out_dir}...")
        with tarfile.open(local_tar, "r:gz") as tar:
            # Safe extraction (prevent path traversal)
            for member in tar.getmembers():
                member_path = (ep_out_dir / member.name).resolve()
                if not str(member_path).startswith(str(ep_out_dir.resolve())):
                    continue
                # Skip broken batch2 LeRobot zip copy per official dataset README warning
                if member.name.endswith("galbot.zip"):
                    continue
                tar.extract(member, path=ep_out_dir)

        if args.delete_archives and os.path.exists(local_tar):
            os.remove(local_tar)

    inspect_first_hdf5(str(out_path))
    print(f"\nDone! You can now train with:\n  python train.py --config config_rtx5090.yaml --data_dir {args.out_dir}")


if __name__ == "__main__":
    main()
