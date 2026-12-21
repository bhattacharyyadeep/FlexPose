"""
train_mmfi.py
-------------
Training script for UnifiedPoseNet on MMFi with:
  - Controlled modality-subset sampling
  - Modality-availability conditioning
  - Support for all 7 modalities (csi, depth, lidar, mmwave, rgb, infra1, infra2)
"""

import os
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import numpy as np
from tabulate import tabulate
import random

from mmfi_lib.mmfi import make_dataset, make_dataloader
from model.unified_pose_net import UnifiedPoseNet, count_parameters
from eval import calulate_error, compute_pck_pckh


# ============================================================
# Motion consistency loss
# ============================================================
def motion_cal(pred, gt, intervals=[2, 4, 6, 8]):
    if pred.dim() == 3:  # (B, J, C)
        return F.mse_loss(pred, gt)
    loss = 0.0
    T = pred.shape[1]
    for iv in intervals:
        if T <= iv:
            continue
        pred_vel = pred[:, iv:] - pred[:, :-iv]
        gt_vel   = gt[:, iv:]   - gt[:, :-iv]
        loss = loss + F.mse_loss(pred_vel, gt_vel)
    return loss / max(len(intervals), 1)


# ============================================================
# Controlled subset sampling
# ============================================================
ALL_INPUT_KEYS = [
    "input_wifi-csi",   # csi
    "input_depth",      # depth
    "input_lidar",      # lidar
    "input_mmwave",     # mmwave
    "input_rgb",        # rgb (keypoints)
    "input_infra1",     # infra1
    "input_infra2",     # infra2
]

# Sampling probabilities (tunable)
P_FULL    = 0.40   # all available modalities
P_PARTIAL = 0.35   # 2 to N-1 modalities
P_SINGLE  = 0.25   # exactly 1 modality


def sample_modality_subset(available_keys):
    """
    Controlled subset sampler.
    Returns a list of keys to keep.
    """
    n = len(available_keys)
    if n == 0:
        return []

    r = random.random()

    if r < P_FULL or n == 1:
        return available_keys[:]                     # full set

    elif r < P_FULL + P_PARTIAL:
        # sample size from 2 .. n-1 (or 2..n when n==2)
        max_k = n if n == 2 else max(2, n - 1)
        k = random.randint(2, max_k)
        return random.sample(available_keys, k)

    else:
        return [random.choice(available_keys)]       # single modality


def apply_subset(batch, keep_keys):
    """Return a new batch containing only the selected modality keys."""
    return {k: v for k, v in batch.items()
            if (not k.startswith("input_")) or k in keep_keys}


# ============================================================
# Config & Data
# ============================================================
config_path = "./mmfi_lib/config.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

dataset_root = "/home/raed/Documents/MVDoppler-Pose/MMFi_Dataset"
config["dataset_root"] = dataset_root

print("=" * 60)
print(f"Protocol     : {config['protocol']}")
print(f"Split        : {config['split_to_use']}")
print(f"Modalities   : {config['modality']}")
print(f"Data unit    : {config['data_unit']}")
print("=" * 60)

train_dataset, full_val_dataset = make_dataset(dataset_root, config)

val_indices, test_indices = train_test_split(
    list(range(len(full_val_dataset))),
    test_size=0.5,
    random_state=41,
)
val_dataset  = Subset(full_val_dataset, val_indices)
test_dataset = Subset(full_val_dataset, test_indices)

generator = torch.Generator()
generator.manual_seed(config.get("init_rand_seed", 0))

train_loader = make_dataloader(
    train_dataset, is_training=True, generator=generator,
    batch_size=config["train_loader"]["batch_size"]
)
val_loader = make_dataloader(
    val_dataset, is_training=False, generator=generator,
    batch_size=config["val_loader"]["batch_size"]
)
test_loader = make_dataloader(
    test_dataset, is_training=False, generator=generator,
    batch_size=config["val_loader"]["batch_size"]
)

print(f"Train samples : {len(train_dataset)}")
print(f"Val samples   : {len(val_dataset)}")
print(f"Test samples  : {len(test_dataset)}")


# ============================================================
# Model
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UnifiedPoseNet(
    dim=384,
    T=8,
    depth=3,
    heads=8,
    dim_head=64,
    mlp_ratio=1.5,
    num_experts=2,
    top_k=1,
    dropout=0.1,
    keypoint_in_dim=2,
    modalities=["csi", "depth", "lidar", "mmwave", "rgb", "infra1", "infra2"]
).to(device)

print(f"Trainable parameters: {count_parameters(model):,}")


# ============================================================
# Optimizer / Losses
# ============================================================
learning_rate     = 1e-4
weight_decay      = 1e-4
alpha_limb        = 0.5
alpha_limb_motion = 0.05

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=25, T_mult=1, eta_min=0.01 * learning_rate
)

loss_fn      = nn.MSELoss().to(device)
loss_fn_leg  = nn.MSELoss().to(device)
loss_fn_hand = nn.MSELoss().to(device)

LEG_IDX  = (2, 3, 5, 6)        # L.Knee, L.Foot, R.Knee, R.Foot
HAND_IDX = (12, 13, 15, 16)    # R.Elbow, R.Hand, L.Elbow, L.Hand


# ============================================================
# Train / Validate
# ============================================================
def train_one_epoch(loader, epoch):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch:02d} [Train]")

    for batch in pbar:
        for k in batch:
            if torch.is_tensor(batch[k]):
                batch[k] = batch[k].to(device, non_blocking=True)

        # ----- Controlled subset sampling -----
        present = [k for k in ALL_INPUT_KEYS if k in batch]
        keep = sample_modality_subset(present)
        batch = apply_subset(batch, keep)
        # --------------------------------------

        gt   = batch["output"].float()
        pred = model(batch)

        loss_coord = loss_fn(pred, gt)
        loss_leg   = loss_fn_leg(pred[:, LEG_IDX, :],  gt[:, LEG_IDX, :])
        loss_hand  = loss_fn_hand(pred[:, HAND_IDX, :], gt[:, HAND_IDX, :])

        loss_motion_leg  = motion_cal(pred[:, LEG_IDX, :].unsqueeze(1),
                                      gt[:, LEG_IDX, :].unsqueeze(1))
        loss_motion_hand = motion_cal(pred[:, HAND_IDX, :].unsqueeze(1),
                                      gt[:, HAND_IDX, :].unsqueeze(1))

        loss = (loss_coord
                + (loss_leg + loss_hand) * alpha_limb
                + (loss_motion_leg + loss_motion_hand) * alpha_limb_motion)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}",
                         coord=f"{loss_coord.item():.4f}")

    return total_loss / len(loader)


@torch.no_grad()
def validate(loader, epoch, subset_keys=None):
    model.eval()
    total_loss = 0.0
    all_pred, all_gt = [], []

    desc = f"Epoch {epoch:02d} [Val]"
    if subset_keys is not None:
        desc += f" ({len(subset_keys)} mod)"

    pbar = tqdm(loader, desc=desc)
    for batch in pbar:
        for k in batch:
            if torch.is_tensor(batch[k]):
                batch[k] = batch[k].to(device, non_blocking=True)

        if subset_keys is not None:
            batch = apply_subset(batch, subset_keys)

        # skip if no modality left
        present = [k for k in ALL_INPUT_KEYS if k in batch]
        if len(present) == 0:
            continue

        gt   = batch["output"].float()
        pred = model(batch)
        loss = loss_fn(pred, gt)
        total_loss += loss.item()

        all_pred.append(pred.cpu().numpy())
        all_gt.append(gt.cpu().numpy())

    if len(all_pred) == 0:
        return 0.0, float("nan"), float("nan")

    all_pred = np.concatenate(all_pred, axis=0)
    all_gt   = np.concatenate(all_gt, axis=0)
    mpjpe, pa_mpjpe = calulate_error(all_pred, all_gt)
    return total_loss / max(len(all_pred), 1), mpjpe, pa_mpjpe


# ============================================================
# Main training loop
# ============================================================
os.makedirs("checkpoints_mmfi_mod5_p2", exist_ok=True)
best_full_mpjpe = float("inf")
NUM_EPOCHS = 80

for epoch in range(1, NUM_EPOCHS + 1):
    train_loss = train_one_epoch(train_loader, epoch)

    # Full-modality validation (primary metric)
    val_loss, mpjpe, pa_mpjpe = validate(val_loader, epoch, subset_keys=None)
    scheduler.step()

    print(f"\nEpoch {epoch:02d} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")
    print(f"         Full MPJPE: {mpjpe:.4f}   | PA-MPJPE: {pa_mpjpe:.4f}")
    print(f"         LR: {scheduler.optimizer.param_groups[0]['lr']:.2e}")

    # Quick single-modality diagnostics every 10 epochs
    if epoch % 10 == 0:
        print("         --- Single-modality check ---")
        singles = {}
        for key in ["input_lidar", "input_wifi-csi", "input_depth",
                    "input_rgb", "input_mmwave", "input_infra1", "input_infra2"]:
            _, s_mpjpe, _ = validate(val_loader, epoch, subset_keys=[key])
            short = key.replace("input_", "")
            singles[short] = s_mpjpe
            print(f"           {short:8s}: {s_mpjpe:.4f}")
        avg_single = np.nanmean(list(singles.values()))
        print(f"         Avg single-modality MPJPE: {avg_single:.4f}")

    # Checkpoint selection – prioritise full-modality performance
    if mpjpe < best_full_mpjpe:
        best_full_mpjpe = mpjpe
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "mpjpe": mpjpe,
            "pa_mpjpe": pa_mpjpe,
        }, "checkpoints_mmfi_mod5_p2/best_model.pth")
        print(f"→ Best full-modality model saved (MPJPE = {mpjpe:.4f})")

    if epoch % 10 == 0:
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "mpjpe": mpjpe,
        }, f"checkpoints_mmfi_mod5_p2/epoch_{epoch:04d}.pth")

print("\nTraining finished.")
print(f"Best full-modality MPJPE: {best_full_mpjpe:.4f}")


