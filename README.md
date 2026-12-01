# RoboMamba-DualPlanner-ECM2027

**Modality-Split Force-Visual Hierarchical Dual-Planner Policy** (`DINOv2 + Dual Mamba SSM + CVAE-ACT`) for long-horizon bimanual mobile manipulation in the **Singapore Embodied AI Challenge for Manufacturing (ECM 2027)**.

![Dual-Planner Architecture](docs/ecm2027_dual_planner_diagram.png)

---

## Architecture Overview

To solve 300+ step multi-stage cleanroom chamber maintenance (**Lift Lid → Extract Component → Pack in Box → Wipe Interior 3× → Install Replacement → Close & Lock**) without language embeddings or simulator process-score labels, this repository splits perception and control across **two specialized Mamba planners** sharing a single frozen **Meta DINOv2 ViT-B/14** visual frontend:

| Component | Inputs | Core Model | Outputs & Role |
| :--- | :--- | :--- | :--- |
| **Shared Visual Frontend** (`models/dino_backbone.py`) | 3 RGB Cameras (`Head`, `Left Wrist`, `Right Wrist`, 224×224) | Frozen DINOv2 ViT-B/14 + 4×4 Spatial Pooling | `48` spatial patch tokens (`768-D`) computed once per frame |
| **Planner 1 — Force-Visual Task Brain** (`models/subgoal_planner.py`) | Pooled DINOv2 scene token + **Joint Force/Torque ($\tau_t, \Delta\tau_t$)** + Stage ID (`0..5`) | 2-Layer Temporal Mamba SSM over episode macro-history (`W=16`) | Continuous Subgoal Latent (`64-D`), Physical Next Keyframe (`20-D`), Stage Logits (`6`), Progress ($c_t$), Contact Prob, Value Critic ($V_t$) |
| **Planner 2 — Kinematic Visuomotor Controller** (`models/policy.py`, `models/act_decoder.py`) | `48` DINOv2 spatial tokens + **77-D Kinematic State** (`q, dq, EEF`) + Planner 1 Subgoal Token | 6-Layer Spatial Mamba SSM + CVAE + ACT Cross-Attention Decoder | `32 × 20` Bimanual + Mobile Base Action Chunk at 30 Hz + Sticky Gripper Latching |

---

## Key Features

- **Modality-Split Force vs. Kinematics:** Isolates high-frequency contact force spikes (lid lift load, part extraction pull, 3× scrubber wipe pulses, seating/lock impacts) inside **Planner 1**, keeping **Planner 2** smooth and jitter-free on kinematic trajectories.
- **Force-Spike Wakeup & Slip Recovery (`LongHorizonTaskCoordinator`):** Planner 1 runs at macro-stride (`replan_stride=8`) during free-space motion and wakes up immediately upon sharp joint-force impulses ($\|\Delta \tau_t\|_2 \ge \tau_{\text{thresh}}$), with non-monotonic stage rewind on grasp slippage.
- **Unsupervised Force + Gripper Auto-Segmentation (`dataset/hf_dataset.py`):** Automatically extracts sub-stage boundaries, progress ramps ($0 \to 1$), `20-D` target keyframes, and contact flags from raw LeRobot demonstrations without language prompts or simulator process scores.
- **Verified 20-D GalBot Action Layout:** `0..6` Left Arm 7-D Pose, `7..13` Right Arm 7-D Pose, **`14` Left Gripper**, **`15` Right Gripper**, `16..19` Omni-Wheels.

---

## Repository Structure

```text
RoboMamba-DualPlanner-ECM2027/
├── config_rtx5090.yaml          # Dual-Planner training & inference config (GalBot 77-D / 20-D)
├── train.py                     # Joint Planner 1 + Planner 2 RTX 5090 training pipeline (W&B + AMP)
├── robomamba_policy.py          # Official ECM 2027 Isaac Sim evaluation policy adapter
├── test_inference.py            # Standalone forward-pass & latency benchmark
├── dataset/
│   └── hf_dataset.py            # LeRobot dataset loader + unsupervised force/gripper keyframe segmenter
├── models/
│   ├── dino_backbone.py         # Frozen Meta DINOv2 ViT-B/14 + 4x4 spatial adaptive pooling
│   ├── mamba_block.py           # Selective Scan State-Space Model (Mamba SSM)
│   ├── subgoal_planner.py       # Planner 1 (Force-Visual Temporal Mamba) + LongHorizonTaskCoordinator
│   ├── act_decoder.py           # CVAE Encoder + Subgoal-Conditioned ACT Transformer Decoder
│   └── policy.py                # Unified Modality-Split Dual-Planner Policy Network
├── docs/
│   ├── ECM2027_Dual_Planner_Research_Brief.pdf
│   ├── ecm2027_6stage_visual_tasks.png
│   └── ecm2027_dual_planner_diagram.png
└── Dockerfile / docker-compose.yml / run_docker.sh
```

---

## Quick Start

### 1. Train Joint Dual-Planner (RTX 5090 / CUDA)
```bash
python train.py --config config_rtx5090.yaml
```
*If your dataset contains a dedicated joint-force column, set `dataset.force_key` in `config_rtx5090.yaml` (or set `model.force_indices` if packed inside `observation.state`).*

### 2. Run Inference Sanity Benchmark
```bash
python test_inference.py --config config_rtx5090.yaml
```

### 3. 1-Click Docker Inference
```bash
bash run_docker.sh
```

### 4. ECM 2027 Isaac Sim Evaluation Track Integration
```bash
cp robomamba_policy.py /path/to/ecm2027_sim_track/policy/
cd /path/to/ecm2027_sim_track
bash scripts/run_policy_eval.sh configs/evaluation/robomamba_eval.yml
```

---

## Research Brief & Visual Task Storyboard

See [docs/ECM2027_Dual_Planner_Research_Brief.pdf](docs/ECM2027_Dual_Planner_Research_Brief.pdf) for the visual 6-stage Chamber Service storyboard and open research tracks (including Diffusion Transformer / Flow-Matching action heads, stateful $O(1)$ Mamba carry-over, and bimanual subgoal factorization).
