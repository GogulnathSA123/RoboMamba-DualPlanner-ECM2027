#!/usr/bin/env bash
set -e

echo "========================================================================"
echo "  RoboMamba-DualPlanner-ECM2027 — Remote GPU Training PC Setup"
echo "========================================================================"

if command -v nvidia-smi &> /dev/null; then
    echo "[1/4] Detected NVIDIA GPU:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "[WARNING] nvidia-smi not found! Training will run on CPU unless CUDA is configured."
fi

echo "[2/4] Installing Python dependencies from requirements.txt..."
pip install --upgrade pip
pip install -r requirements.txt

echo "[3/4] Pre-caching frozen Meta DINOv2 ViT-B/14 weights..."
python3 -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14'); print('✓ DINOv2 ViT-B/14 cached!')"

echo "[4/4] Verifying PyTorch + CUDA + Dual-Planner imports..."
python3 -c "
import torch
from models.policy import DINOv2RoboMambaACTPolicy
from dataset.ecm2027_hdf5_dataset import ECM2027HDF5Dataset
print(f'✓ PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()} | BF16: {torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}')
"

echo ""
echo "========================================================================"
echo "  Setup Complete! Next steps on this GPU PC:"
echo "  1. Download HDF5 episodes (e.g., 20 episodes from batch1):"
echo "     python scripts/download_ecm2027_data.py --batch batch1 --num_episodes 20 --out_dir ./data/ecm2027 --delete_archives"
echo "  2. Launch Dual-Planner Training:"
echo "     python train.py --config config_rtx5090.yaml --data_dir ./data/ecm2027"
echo "========================================================================"
