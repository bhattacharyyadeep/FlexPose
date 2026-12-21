"""
test_mmfi_5mod.py
Evaluates all 31 non-empty subsets of {W, D, L, R, I}
on the held-out 50% test split (same random_state=41 as training).
"""

import os
import yaml
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from tabulate import tabulate
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from itertools import combinations

from mmfi_lib.mmfi import make_dataset, make_dataloader
from model.unified_pose_net import UnifiedPoseNet
from eval import calulate_error, compute_pck_pckh


# ----------------------------------------------------------------
# Config & Data (identical split to training)
# ----------------------------------------------------------------
config_path = "./mmfi_lib/config.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

dataset_root = "/home/raed/Documents/MVDoppler-Pose/MMFi_Dataset"
config["dataset_root"] = dataset_root

_, full_val_dataset = make_dataset(dataset_root, config)

val_indices, test_indices = train_test_split(
    list(range(len(full_val_dataset))),
    test_size=0.5,
    random_state=41,
)
test_dataset = Subset(full_val_dataset, test_indices)

print(f"Held-out test size : {len(test_dataset)}")

generator = torch.Generator()
generator.manual_seed(config.get("init_rand_seed", 0))

test_loader = make_dataloader(
    test_dataset,
    is_training=False,
    generator=generator,
    batch_size=config["val_loader"]["batch_size"]
)


# ----------------------------------------------------------------
# Model
# ----------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UnifiedPoseNet(
    dim=384, T=8, depth=3, heads=8, dim_head=64,
    mlp_ratio=1.5, num_experts=2, top_k=1, dropout=0.1,
    keypoint_in_dim=2,
    # Only the 5 modalities used in the paper table
    modalities=["csi", "depth", "lidar", "rgb", "infra1"]
).to(device)

ckpt_path = "./checkpoints_mmfi_mod5/best_model.pth"
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"], strict=False)
model.eval()

print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')} "
      f"(val MPJPE = {ckpt.get('mpjpe', float('nan')):.4f})")


# ----------------------------------------------------------------
# Mapping: short name → input key
# ----------------------------------------------------------------
MOD_MAP = {
    "W": "input_wifi-csi",
    "D": "input_depth",
    "L": "input_lidar",
    "R": "input_rgb",
    "I": "input_infra1",          # change to "input_infra2" if you prefer
}

ALL_MODS = ["W", "D", "L", "R", "I"]


def apply_subset(batch, keep_keys):
    """Keep only the requested input keys + everything that is not an input_."""
    return {k: v for k, v in batch.items()
            if (not k.startswith("input_")) or k in keep_keys}


@torch.no_grad()
def evaluate(loader, keep_keys):
    model.eval()
    loss_fn = nn.MSELoss()
    all_pred, all_gt, losses = [], [], []

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        for k in batch:
            if torch.is_tensor(batch[k]):
                batch[k] = batch[k].to(device, non_blocking=True)

        batch = apply_subset(batch, keep_keys)

        # Skip if none of the requested modalities are present
        present = [k for k in keep_keys if k in batch]
        if len(present) == 0:
            continue

        gt   = batch["output"].float()
        pred = model(batch)

        losses.append(loss_fn(pred, gt).item())
        all_pred.append(pred.cpu().numpy())
        all_gt.append(gt.cpu().numpy())

    if len(all_pred) == 0:
        return float("nan"), float("nan")

    all_pred = np.concatenate(all_pred, axis=0)
    all_gt   = np.concatenate(all_gt,   axis=0)
    mpjpe, pa_mpjpe = calulate_error(all_pred, all_gt)
    return float(mpjpe), float(pa_mpjpe)


# ----------------------------------------------------------------
# Generate all 31 non-empty subsets (same order as your table)
# ----------------------------------------------------------------
def generate_subsets():
    subsets = []
    for r in range(1, 6):                       # 1 … 5 modalities
        for combo in combinations(ALL_MODS, r):
            name = "+".join(combo)
            keys = [MOD_MAP[m] for m in combo]
            subsets.append((name, keys))
    return subsets


SUBSETS = generate_subsets()
print(f"\nTotal subsets to evaluate: {len(SUBSETS)}")


# ----------------------------------------------------------------
# Run evaluation
# ----------------------------------------------------------------
print("\n" + "="*75)
print("EVALUATION ON HELD-OUT TEST SET  –  all 31 subsets of {W,D,L,R,I}")
print("="*75)

results = []
mpjpe_list = []
pa_list = []

for name, keys in SUBSETS:
    print(f"\n→ {name}")
    mpjpe, pa_mpjpe = evaluate(test_loader, keep_keys=keys)

    results.append([name, f"{mpjpe:.1f}", f"{pa_mpjpe:.1f}"])
    mpjpe_list.append(mpjpe)
    pa_list.append(pa_mpjpe)

    print(f"   MPJPE: {mpjpe:.1f}    PA-MPJPE: {pa_mpjpe:.1f}")

# Average
avg_mpjpe = np.nanmean(mpjpe_list)
avg_pa    = np.nanmean(pa_list)
results.append(["Average", f"{avg_mpjpe:.1f}", f"{avg_pa:.1f}"])

print("\n" + tabulate(
    results,
    headers=["Subset", "MPJPE", "PA-MPJPE"],
    tablefmt="github",
    floatfmt=".1f"
))
print("="*75)
print(f"Average over 31 subsets →  MPJPE: {avg_mpjpe:.1f}   PA-MPJPE: {avg_pa:.1f}")