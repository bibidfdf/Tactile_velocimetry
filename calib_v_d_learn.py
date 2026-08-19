import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torch.optim as optim
import torchvision.models as models
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import os
import cv2 as cv
from datetime import datetime, timedelta
from sklearn.metrics import accuracy_score, mean_squared_error
import matplotlib.pyplot as plt
import time
import csv
import pandas as pd

import dv_processing as dv


from learning_util.dataset import *
from learning_util.models import *
from learning_util.loss import *
from learning_util.loader import *




def _collect_train_labels(train_subset, mode='joint'):
    """
    Collect raw labels from a training Subset for computing histogram weights.

    Args
        train_subset : Subset (before normalization wrapping)
        mode : 'depth_only' | 'vel_only' | 'joint'

    Returns
        vel_array   : numpy (N,) or None
        depth_array : numpy (N,) or None
    """
    vels, depths = [], []
    for i in range(len(train_subset)):
        item = train_subset[i]
        if mode == 'depth_only':
            # expected: (ev4, y) or (ev4, y, count0)
            if len(item) == 2:
                _, y = item
            elif len(item) == 3:
                _, y, _count0 = item
            else:
                raise ValueError(f"Unexpected depth_only item length: {len(item)}")
            
            depths.append(float(y[0].item() if hasattr(y[0], "item") else y[0]))

        elif mode == 'vel_only':
            # expected: (seq, y) or (seq, y, count0)
            if len(item) == 2:
                _, y = item
            elif len(item) == 3:
                _, y, _count0 = item
            else:
                raise ValueError(f"Unexpected vel_only item length: {len(item)}")
            
            vels.append(float(y[0].item() if hasattr(y[0], "item") else y[0]))

        elif mode == 'joint':
            # expected: (seq, y_depth, y_vel) or (seq, y_depth, y_vel, count0)
            if len(item) == 3:
                _, y_depth, y_vel = item
            elif len(item) == 4:
                _, y_depth, y_vel, _count0 = item
            else:
                raise ValueError(f"Unexpected joint item length: {len(item)}")
            
            depths.append(float(y_depth[-1].item() if hasattr(y_depth[-1], "item") else y_depth[-1]))
            vels.append(float(y_vel[0].item() if hasattr(y_vel[0], "item") else y_vel[0]))

        else:
            raise ValueError(f"Unknown mode: {mode}")

    vel_array = np.array(vels, dtype=np.float32) if vels else None
    depth_array = np.array(depths, dtype=np.float32) if depths else None

    return vel_array, depth_array


# ── Stratified folder-level val split ────────────────────────────────
# Hold out ~1 folder per speed level so val covers the full range.
DEFAULT_VAL_FOLDERS = {
    'test51',   # 0.2 m/s
    'test58',   # 0.4 m/s
    'test60',   # 0.6 m/s
    'test62',   # 0.8 m/s
    'test93',   # -0.3 m/s
    'test95',   # -0.5 m/s
    'test97',   # -0.7 m/s
}


def split_folders_for_val(folders, start_times, val_folder_set=None):
    """Split folders and start_times into (train, val) by folder name.

    Returns
    -------
    train_folders, train_start_times, val_folders, val_start_times
    """
    if val_folder_set is None:
        val_folder_set = DEFAULT_VAL_FOLDERS

    train_f, train_st = [], []
    val_f, val_st = [], []
    for f, st in zip(folders, start_times):
        if f in val_folder_set:
            val_f.append(f)
            val_st.append(st)
        else:
            train_f.append(f)
            train_st.append(st)
    print(f"folder-level split: {len(train_f)} train / {len(val_f)} val folders")
    return train_f, train_st, val_f, val_st






def _to_scalar_stat(x):
    return float(torch.as_tensor(x, dtype=torch.float32).reshape(-1)[0].item())


def _rebuild_depth_flicker_norm_stats(
    mother_path,
    folders,
    time_window,
    min_x,
    min_y,
    dx,
    dy,
    start_times,
    val_folder_set=None,
):
    train_f, train_st, _, _ = split_folders_for_val(
        folders, start_times, val_folder_set)
    train_raw = build_concat_dataset(
        mother_path, train_f, time_window, min_x, min_y, dx, dy, train_st
    )
    mean, std = compute_train_label_stats(train_raw)
    return mean[0], std[0]



def train_recurrent_joint_dv_model(
    mother_path, folders, time_window, min_x, min_y, dx, dy, start_times,
    T=5, L_per_slice=10,
    batch_size=16, epochs=100, lr=1e-4, weight_decay=1e-4,
    val_folder_set=None, device=None,
    lambda_d=1.0, lambda_v=0.3,
    collapse_polarity=False,
    recurrent_block_type='convlstm',
    n_vel_bins=20, n_depth_bins=10, weight_floor=0.2, weight_cap=5.0,
    checkpoint_dir="./checkpoints_recurrent_joint_dv/",
):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    device_type = device.type
    use_amp = (device_type == "cuda")

    train_f, train_st, val_f, val_st = split_folders_for_val(
        folders, start_times, val_folder_set)

    # train_raw = build_concat_depth_velocity_window_dataset(
    #     mother_path, train_f, time_window,
    #     min_x, min_y, dx, dy, train_st,
    #     T=T, target_mode="last"
    # )
    train_raw = build_concat_depth_velocity_window_dataset_with_baseline(
    mother_path, train_f, time_window,
    min_x, min_y, dx, dy, train_st,
    T=T,
    target_mode="last",
    baseline_slices=10,
    baseline_side="auto",
    )   

    count_ref = compute_train_count_ref(train_raw)
    # val_raw = build_concat_depth_velocity_window_dataset(
    #     mother_path, val_f, time_window,
    #     min_x, min_y, dx, dy, val_st,
    #     T=T, target_mode="last"
    # )
    val_raw = build_concat_depth_velocity_window_dataset_with_baseline(
    mother_path, val_f, time_window,
    min_x, min_y, dx, dy, val_st,
    T=T,
    target_mode="last",
    baseline_slices=10,
    baseline_side="auto",
    )

    depth_mean, depth_std, vel_mean, vel_std = compute_train_joint_label_stats(train_raw)

    # 2D histogram-based sample weights
    train_vels, train_depths = _collect_train_labels(train_raw, mode='joint')
    hist_vel_edges, hist_depth_edges, hist_bin_wts = compute_histogram_bin_weights_2d(
        train_vels, train_depths,
        n_vel_bins=n_vel_bins, n_depth_bins=n_depth_bins,
        floor=weight_floor, cap=weight_cap)

    os.makedirs(checkpoint_dir, exist_ok=True)

    # train_ds = NormalizedJointTargetsDataset(train_raw, depth_mean, depth_std, vel_mean, vel_std)
    # val_ds   = NormalizedJointTargetsDataset(val_raw, depth_mean, depth_std, vel_mean, vel_std)

    # collate_fn = make_collate_event_windows_to_step_xyptb_joint(T=T)

    train_ds = NormalizedJointTargetsDatasetWithCount0(
    train_raw, depth_mean, depth_std, vel_mean, vel_std
    )

    val_ds = NormalizedJointTargetsDatasetWithCount0(
        val_raw, depth_mean, depth_std, vel_mean, vel_std
    )

    collate_fn = make_collate_event_windows_to_step_xyptb_joint_with_count0(T=T)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    model = make_recurrent_depth_velocity_model(
        T=T,
        L_per_slice=L_per_slice,
        H=dy,
        W=dx,
        collapse_polarity=collapse_polarity,
        recurrent_block_type=recurrent_block_type,
        stem_out_channels=24,
        base_num_channels=24,
        num_encoders=1,
        num_residual_blocks=1,
        count_ref=count_ref,
        eps_count=1.0,
        return_vox=False,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(device_type, enabled=use_amp)

    # scalar stats + histogram bins on device
    depth_mean_dev = torch.as_tensor(float(depth_mean), dtype=torch.float32, device=device).view(1, 1)
    depth_std_dev  = torch.as_tensor(float(depth_std),  dtype=torch.float32, device=device).view(1, 1)
    vel_mean_dev   = torch.as_tensor(float(vel_mean),   dtype=torch.float32, device=device).view(1, 1)
    vel_std_dev    = torch.as_tensor(float(vel_std),    dtype=torch.float32, device=device).view(1, 1)
    hist_vel_edges_t = torch.tensor(hist_vel_edges, dtype=torch.float32, device=device)
    hist_depth_edges_t = torch.tensor(hist_depth_edges, dtype=torch.float32, device=device)
    hist_bin_wts_t = torch.tensor(hist_bin_wts, dtype=torch.float32, device=device)

    best_val = float("inf")
    epoch_indices = []

    train_losses, val_losses = [], []
    train_depth_losses, val_depth_losses = [], []
    train_vel_losses, val_vel_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_loss_d = 0.0
        train_loss_v = 0.0
        n_batches = 0

        for seq_events5, y_depth_norm, y_vel_norm, count0 in train_loader:
            seq_events5 = [x.to(device, non_blocking=True) for x in seq_events5]
            y_depth_norm = y_depth_norm.to(device, non_blocking=True)  # (B,T)
            y_vel_norm = y_vel_norm.to(device, non_blocking=True)      # (B,1)
            count0 = count0.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device_type, enabled=use_amp):
                # pred_depth_norm, pred_vel_norm = model(seq_events5)
                pred_depth_norm, pred_vel_norm = model(seq_events5, count0=count0)

                # 2D histogram sample weights
                y_vel_raw = y_vel_norm * vel_std_dev + vel_mean_dev
                y_depth_last_raw = y_depth_norm[:, -1:] * depth_std_dev + depth_mean_dev
                sample_w = lookup_sample_weights_2d(
                    y_vel_raw, y_depth_last_raw,
                    hist_vel_edges_t, hist_depth_edges_t, hist_bin_wts_t)

                loss_d = weighted_smooth_l1_loss(pred_depth_norm, y_depth_norm, sample_w)
                loss_v = weighted_smooth_l1_loss(pred_vel_norm, y_vel_norm, sample_w)
                loss = lambda_d * loss_d + lambda_v * loss_v

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            train_loss += float(loss.item())
            train_loss_d += float(loss_d.item())
            train_loss_v += float(loss_v.item())
            n_batches += 1

        train_loss /= max(1, n_batches)
        train_loss_d /= max(1, n_batches)
        train_loss_v /= max(1, n_batches)

        model.eval()
        val_loss = 0.0
        val_loss_d = 0.0
        val_loss_v = 0.0
        n_batches = 0

        with torch.no_grad():
            for seq_events5, y_depth_norm, y_vel_norm, count0 in val_loader:
                seq_events5 = [x.to(device, non_blocking=True) for x in seq_events5]
                y_depth_norm = y_depth_norm.to(device, non_blocking=True)
                y_vel_norm = y_vel_norm.to(device, non_blocking=True)
                count0 = count0.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device_type, enabled=use_amp):
                    # pred_depth_norm, pred_vel_norm = model(seq_events5)
                    pred_depth_norm, pred_vel_norm = model(seq_events5, count0=count0)

                    y_vel_raw = y_vel_norm * vel_std_dev + vel_mean_dev
                    y_depth_last_raw = y_depth_norm[:, -1:] * depth_std_dev + depth_mean_dev
                    sample_w = lookup_sample_weights_2d(
                        y_vel_raw, y_depth_last_raw,
                        hist_vel_edges_t, hist_depth_edges_t, hist_bin_wts_t)

                    loss_d = weighted_smooth_l1_loss(pred_depth_norm, y_depth_norm, sample_w)
                    loss_v = weighted_smooth_l1_loss(pred_vel_norm, y_vel_norm, sample_w)
                    loss = lambda_d * loss_d + lambda_v * loss_v

                val_loss += float(loss.item())
                val_loss_d += float(loss_d.item())
                val_loss_v += float(loss_v.item())
                n_batches += 1

        val_loss /= max(1, n_batches)
        val_loss_d /= max(1, n_batches)
        val_loss_v /= max(1, n_batches)

        print(
            f"[Epoch {epoch:03d}/{epochs}] "
            f"train={train_loss:.6f} (d={train_loss_d:.6f}, v={train_loss_v:.6f}) "
            f"val={val_loss:.6f} (d={val_loss_d:.6f}, v={val_loss_v:.6f})"
        )

        epoch_indices.append(epoch)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_depth_losses.append(train_loss_d)
        val_depth_losses.append(val_loss_d)
        train_vel_losses.append(train_loss_v)
        val_vel_losses.append(val_loss_v)

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_loss": best_val,
                "depth_mean": float(depth_mean),
                "depth_std": float(depth_std),
                "vel_mean": float(vel_mean),
                "vel_std": float(vel_std),
                "T": T,
                "L_per_slice": L_per_slice,
                "dx": dx,
                "dy": dy,
                "lambda_d": lambda_d,
                "lambda_v": lambda_v,
                "collapse_polarity": collapse_polarity,
                "recurrent_block_type": recurrent_block_type,
                "n_vel_bins": n_vel_bins,
                "n_depth_bins": n_depth_bins,
                "weight_floor": weight_floor,
                "weight_cap": weight_cap,
                "count_ref": float(count_ref),
                "eps_count": 1.0,
                "baseline_slices": 10,
            }, os.path.join(checkpoint_dir, "recurrent_joint_best.pth"))

    # save curves
    plt.figure(figsize=(9, 5))
    plt.plot(epoch_indices, train_losses, label="Train total")
    plt.plot(epoch_indices, val_losses, label="Val total")
    plt.plot(epoch_indices, train_depth_losses, "--", label="Train depth")
    plt.plot(epoch_indices, val_depth_losses, "--", label="Val depth")
    plt.plot(epoch_indices, train_vel_losses, ":", label="Train vel")
    plt.plot(epoch_indices, val_vel_losses, ":", label="Val vel")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Recurrent Depth-Velocity Training/Validation Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(checkpoint_dir, "loss_curve.png"), dpi=150)
    plt.close()

    full_dataset = ConcatDataset([train_raw, val_raw])
    test_recurrent_joint_dv_model(
    model=model,
    dataset=full_dataset,
    collate_fn=make_collate_event_windows_to_step_xyptb_joint_with_count0(T=T),
    batch_size=batch_size,
    device=device,
    depth_mean=depth_mean,
    depth_std=depth_std,
    vel_mean=vel_mean,
    vel_std=vel_std,
    preds_are_normalized=True,
    targets_are_normalized=False,
    save_dir=checkpoint_dir,
)

    return model, train_raw, val_raw, depth_mean, depth_std, vel_mean, vel_std

def test_recurrent_joint_dv_model(model,dataset,collate_fn,batch_size=16,device=None,depth_mean=None,
                                  depth_std=None,vel_mean=None,vel_std=None,preds_are_normalized=True,
                                  targets_are_normalized=False,save_dir="checkpoints_recurrent_joint_dv",
                                  plot=True,return_arrays=False,):
    """
    Evaluate recurrent joint depth-history + velocity model.

    Model input:
        seq_events5: list length T, each (N_t,5)
    Model output:
        pred_depth: (B,T)
        pred_vel:   (B,1)

    Dataset item:
        seq, y_depth(T,), y_vel(1,)
    """

    os.makedirs(save_dir, exist_ok=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    model.eval()
    model.to(device)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    use_stats = (
        depth_mean is not None and depth_std is not None and
        vel_mean is not None and vel_std is not None
    )

    if use_stats:
        depth_mean = torch.as_tensor(depth_mean, dtype=torch.float32, device=device).view(1, 1)
        depth_std  = torch.as_tensor(depth_std,  dtype=torch.float32, device=device).view(1, 1)
        vel_mean   = torch.as_tensor(vel_mean,   dtype=torch.float32, device=device).view(1, 1)
        vel_std    = torch.as_tensor(vel_std,    dtype=torch.float32, device=device).view(1, 1)

    all_depth_true = []
    all_depth_pred = []
    all_vel_true = []
    all_vel_pred = []

    batch_total_losses = []
    batch_depth_losses = []
    batch_vel_losses = []

    with torch.no_grad():
        for seq_events5, y_depth, y_vel, count0 in loader:
            seq_events5 = [x.to(device, non_blocking=True) for x in seq_events5]
            y_depth = y_depth.to(device, non_blocking=True)   # (B,T)
            y_vel   = y_vel.to(device, non_blocking=True)     # (B,1)
            count0 = count0.to(device, non_blocking=True)

            # out = model(seq_events5)
            out = model(seq_events5, count0=count0)
            if isinstance(out, tuple) and len(out) == 3:
                pred_depth, pred_vel, _ = out
            else:
                pred_depth, pred_vel = out

            if preds_are_normalized:
                if not use_stats:
                    raise ValueError("preds_are_normalized=True but normalization stats were not provided.")
                pred_depth_real = pred_depth * depth_std + depth_mean
                pred_vel_real   = pred_vel   * vel_std   + vel_mean
            else:
                pred_depth_real = pred_depth
                pred_vel_real   = pred_vel

            if targets_are_normalized:
                if not use_stats:
                    raise ValueError("targets_are_normalized=True but normalization stats were not provided.")
                y_depth_real = y_depth * depth_std + depth_mean
                y_vel_real   = y_vel   * vel_std   + vel_mean
            else:
                y_depth_real = y_depth
                y_vel_real   = y_vel

            loss_d = F.mse_loss(pred_depth_real, y_depth_real)
            loss_v = F.mse_loss(pred_vel_real, y_vel_real)
            loss_total = loss_d + loss_v

            batch_total_losses.append(float(loss_total.item()))
            batch_depth_losses.append(float(loss_d.item()))
            batch_vel_losses.append(float(loss_v.item()))

            all_depth_true.append(y_depth_real.detach().cpu().numpy())
            all_depth_pred.append(pred_depth_real.detach().cpu().numpy())
            all_vel_true.append(y_vel_real.detach().cpu().numpy())
            all_vel_pred.append(pred_vel_real.detach().cpu().numpy())

    all_depth_true = np.concatenate(all_depth_true, axis=0)   # (N,T)
    all_depth_pred = np.concatenate(all_depth_pred, axis=0)   # (N,T)
    all_vel_true   = np.concatenate(all_vel_true, axis=0).reshape(-1)   # (N,)
    all_vel_pred   = np.concatenate(all_vel_pred, axis=0).reshape(-1)   # (N,)

    # depth metrics over all T
    depth_true_flat = all_depth_true.reshape(-1)
    depth_pred_flat = all_depth_pred.reshape(-1)

    depth_mse = np.mean((depth_pred_flat - depth_true_flat) ** 2)
    depth_rmse = np.sqrt(depth_mse)
    depth_mae = np.mean(np.abs(depth_pred_flat - depth_true_flat))

    ss_res_d = np.sum((depth_true_flat - depth_pred_flat) ** 2)
    ss_tot_d = np.sum((depth_true_flat - np.mean(depth_true_flat)) ** 2) + 1e-12
    depth_r2 = 1.0 - ss_res_d / ss_tot_d

    # last-step depth metrics
    depth_last_true = all_depth_true[:, -1]
    depth_last_pred = all_depth_pred[:, -1]
    depth_last_mse = np.mean((depth_last_pred - depth_last_true) ** 2)
    depth_last_rmse = np.sqrt(depth_last_mse)
    depth_last_mae = np.mean(np.abs(depth_last_pred - depth_last_true))

    # velocity metrics
    vel_mse = np.mean((all_vel_pred - all_vel_true) ** 2)
    vel_rmse = np.sqrt(vel_mse)
    vel_mae = np.mean(np.abs(all_vel_pred - all_vel_true))

    ss_res_v = np.sum((all_vel_true - all_vel_pred) ** 2)
    ss_tot_v = np.sum((all_vel_true - np.mean(all_vel_true)) ** 2) + 1e-12
    vel_r2 = 1.0 - ss_res_v / ss_tot_v

    metrics = {
        "num_samples": int(all_vel_true.shape[0]),

        "avg_batch_total_mse": float(np.mean(batch_total_losses)),
        "avg_batch_depth_mse": float(np.mean(batch_depth_losses)),
        "avg_batch_vel_mse": float(np.mean(batch_vel_losses)),

        "depth_mse_allT": float(depth_mse),
        "depth_rmse_allT": float(depth_rmse),
        "depth_mae_allT": float(depth_mae),
        "depth_r2_allT": float(depth_r2),

        "depth_last_mse": float(depth_last_mse),
        "depth_last_rmse": float(depth_last_rmse),
        "depth_last_mae": float(depth_last_mae),

        "vel_mse": float(vel_mse),
        "vel_rmse": float(vel_rmse),
        "vel_mae": float(vel_mae),
        "vel_r2": float(vel_r2),

        "depth_gt_min": float(depth_true_flat.min()),
        "depth_gt_max": float(depth_true_flat.max()),
        "depth_pred_min": float(depth_pred_flat.min()),
        "depth_pred_max": float(depth_pred_flat.max()),

        "vel_gt_min": float(all_vel_true.min()),
        "vel_gt_max": float(all_vel_true.max()),
        "vel_pred_min": float(all_vel_pred.min()),
        "vel_pred_max": float(all_vel_pred.max()),
    }

    print("\n===== Recurrent Joint Depth-Velocity Test Results =====")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    if plot:
        # last depth scatter
        plt.figure(figsize=(6, 6))
        plt.scatter(depth_last_true, depth_last_pred, s=10, alpha=0.7)
        lo = min(depth_last_true.min(), depth_last_pred.min())
        hi = max(depth_last_true.max(), depth_last_pred.max())
        plt.plot([lo, hi], [lo, hi], "r--", linewidth=1)
        plt.xlabel("Ground Truth Depth (last)")
        plt.ylabel("Predicted Depth (last)")
        plt.title("Last Depth Prediction vs Ground Truth")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, "pred_vs_gt_depth_last.png"), dpi=200, bbox_inches="tight")
        plt.close()

        # velocity scatter
        plt.figure(figsize=(6, 6))
        plt.scatter(all_vel_true, all_vel_pred, s=10, alpha=0.7)
        lo = min(all_vel_true.min(), all_vel_pred.min())
        hi = max(all_vel_true.max(), all_vel_pred.max())
        plt.plot([lo, hi], [lo, hi], "r--", linewidth=1)
        plt.xlabel("Ground Truth Velocity")
        plt.ylabel("Predicted Velocity")
        plt.title("Velocity Prediction vs Ground Truth")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, "pred_vs_gt_velocity.png"), dpi=200, bbox_inches="tight")
        plt.close()

        # last depth over order
        plt.figure(figsize=(12, 4))
        plt.plot(depth_last_true, label="GT depth(last)", linewidth=1.2)
        plt.plot(depth_last_pred, label="Pred depth(last)", linewidth=1.0)
        plt.xlabel("Sample Index")
        plt.ylabel("Depth")
        plt.title("Last Depth Prediction Over Dataset Order")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, "pred_over_index_depth_last.png"), dpi=200, bbox_inches="tight")
        plt.close()

        # velocity over order
        plt.figure(figsize=(12, 4))
        plt.plot(all_vel_true, label="GT vel", linewidth=1.2)
        plt.plot(all_vel_pred, label="Pred vel", linewidth=1.0)
        plt.xlabel("Sample Index")
        plt.ylabel("Velocity")
        plt.title("Velocity Prediction Over Dataset Order")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, "pred_over_index_velocity.png"), dpi=200, bbox_inches="tight")
        plt.close()

        # residual histograms
        plt.figure(figsize=(7, 4))
        plt.hist(depth_last_pred - depth_last_true, bins=40)
        plt.xlabel("Residual (Pred - GT)")
        plt.ylabel("Count")
        plt.title("Last Depth Residual Histogram")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, "residual_hist_depth_last.png"), dpi=200, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(7, 4))
        plt.hist(all_vel_pred - all_vel_true, bins=40)
        plt.xlabel("Residual (Pred - GT)")
        plt.ylabel("Count")
        plt.title("Velocity Residual Histogram")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, "residual_hist_velocity.png"), dpi=200, bbox_inches="tight")
        plt.close()

        np.save(os.path.join(save_dir, "depth_true_all.npy"), all_depth_true)
        np.save(os.path.join(save_dir, "depth_pred_all.npy"), all_depth_pred)
        np.save(os.path.join(save_dir, "vel_true.npy"), all_vel_true)
        np.save(os.path.join(save_dir, "vel_pred.npy"), all_vel_pred)

    if return_arrays:
        return metrics, all_depth_true, all_depth_pred, all_vel_true, all_vel_pred
    return metrics


def train_recurrent_joint_dv_model_from_depth(
    mother_path, folders, time_window, min_x, min_y, dx, dy, start_times,
    T=15, L_per_slice=10,
    batch_size=16, epochs=100, lr=1e-4, weight_decay=1e-4,
    val_folder_set=None, device=None,
    lambda_d=0.7, lambda_v=0.3,
    collapse_polarity=False,
    recurrent_block_type='convlstm',

    # label generation from depth
    vel_label_window_length=7,
    vel_label_polyorder=2,
    vel_label_causal=True,

    # model-side SG baseline + recent velocity features
    sg_window=7,
    sg_polyorder=2,
    vel_feature_window=7,

    # histogram-based sample weighting
    n_vel_bins=20, n_depth_bins=10, weight_floor=0.2, weight_cap=5.0,
    checkpoint_dir="./checkpoints_recurrent_joint_dv_from_depth/",
    # motion gate for velocity (applied only to v_hat, not depth)
    motion_range_dead=2e-4,
    motion_range_tau=0.5e-4,
):
    """
    Long-history recurrent model:
      - depth at every 1 ms step
      - velocity label derived causally from ground-truth depth
      - velocity baseline derived causally from predicted depth, using only recent sg_window steps
      - output cadence remains every 1 ms after warm-up because window stride is still 1
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    device_type = device.type
    use_amp = (device_type == "cuda")

    train_f, train_st, val_f, val_st = split_folders_for_val(
        folders, start_times, val_folder_set)

    _build_kwargs = dict(
        time_window=time_window,
        min_x=min_x, min_y=min_y, dx=dx, dy=dy,
        T=T, target_mode="last",
        vel_label_window_length=vel_label_window_length,
        vel_label_polyorder=vel_label_polyorder,
        vel_label_causal=vel_label_causal,
    )
    # train_raw = build_concat_depth_velocity_from_depth_window_dataset(
    #     mother_path=mother_path, folders=train_f, start_times=train_st,
    #     **_build_kwargs,
    # )
    train_raw = build_concat_depth_velocity_from_depth_window_dataset_with_baseline(
    mother_path, train_f, time_window,
    min_x, min_y, dx, dy, train_st,
    T=T,
    target_mode="last",
    vel_label_window_length=vel_label_window_length,
    vel_label_polyorder=vel_label_polyorder,
    vel_label_causal=vel_label_causal,
    baseline_slices=10,
    baseline_side="auto",
    )
    count_ref = compute_train_count_ref(train_raw)

    # val_raw = build_concat_depth_velocity_from_depth_window_dataset(
    #     mother_path=mother_path, folders=val_f, start_times=val_st,
    #     **_build_kwargs,
    # )
    val_raw = build_concat_depth_velocity_from_depth_window_dataset_with_baseline(
    mother_path, val_f, time_window,
    min_x, min_y, dx, dy, val_st,
    T=T,
    target_mode="last",
    vel_label_window_length=vel_label_window_length,
    vel_label_polyorder=vel_label_polyorder,
    vel_label_causal=vel_label_causal,
    baseline_slices=10,
    baseline_side="auto",
    )

    depth_mean, depth_std, vel_mean, vel_std = compute_train_joint_label_stats(train_raw)

    # 2D histogram-based sample weights
    train_vels, train_depths = _collect_train_labels(train_raw, mode='joint')
    hist_vel_edges, hist_depth_edges, hist_bin_wts = compute_histogram_bin_weights_2d(
        train_vels, train_depths,
        n_vel_bins=n_vel_bins, n_depth_bins=n_depth_bins,
        floor=weight_floor, cap=weight_cap)

    os.makedirs(checkpoint_dir, exist_ok=True)

    # train_ds = NormalizedJointTargetsDataset(train_raw, depth_mean, depth_std, vel_mean, vel_std)
    # val_ds   = NormalizedJointTargetsDataset(val_raw, depth_mean, depth_std, vel_mean, vel_std)

    # collate_fn = make_collate_event_windows_to_step_xyptb_joint(T=T)

    train_ds = NormalizedJointTargetsDatasetWithCount0(
        train_raw, depth_mean, depth_std, vel_mean, vel_std
    )

    val_ds = NormalizedJointTargetsDatasetWithCount0(
        val_raw, depth_mean, depth_std, vel_mean, vel_std
    )

    collate_fn = make_collate_event_windows_to_step_xyptb_joint_with_count0(T=T)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    # NEW: model needs normalization stats + dt + SG baseline settings
    model = make_recurrent_depth_velocity_model_from_depth(
        T=T,
        L_per_slice=L_per_slice,
        H=dy,
        W=dx,
        collapse_polarity=collapse_polarity,
        recurrent_block_type=recurrent_block_type,
        stem_out_channels=24,
        base_num_channels=24,
        num_encoders=1,
        num_residual_blocks=1,
        depth_mean=float(depth_mean),
        depth_std=float(depth_std),
        vel_mean=float(vel_mean),
        vel_std=float(vel_std),
        dt=float(time_window) * 1e-3,
        sg_window=sg_window,
        sg_polyorder=sg_polyorder,
        vel_feature_window=vel_feature_window,
        return_vox=False,
        count_ref=count_ref,
        eps_count=1.0,
        motion_range_dead=motion_range_dead,
        motion_range_tau=motion_range_tau,
    ).to(device)


    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(device_type, enabled=use_amp)

    # stats + histogram bins on device
    depth_mean_dev = torch.as_tensor(float(depth_mean), dtype=torch.float32, device=device).view(1, 1)
    depth_std_dev  = torch.as_tensor(float(depth_std),  dtype=torch.float32, device=device).view(1, 1)
    vel_mean_dev   = torch.as_tensor(float(vel_mean),   dtype=torch.float32, device=device).view(1, 1)
    vel_std_dev    = torch.as_tensor(float(vel_std),    dtype=torch.float32, device=device).view(1, 1)
    hist_vel_edges_t = torch.tensor(hist_vel_edges, dtype=torch.float32, device=device)
    hist_depth_edges_t = torch.tensor(hist_depth_edges, dtype=torch.float32, device=device)
    hist_bin_wts_t = torch.tensor(hist_bin_wts, dtype=torch.float32, device=device)

    best_val = float("inf")
    epoch_indices = []
    train_losses, val_losses = [], []
    train_depth_losses, val_depth_losses = [], []
    train_vel_losses, val_vel_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_loss_d = 0.0
        train_loss_v = 0.0
        n_batches = 0

        for seq_events5, y_depth_norm, y_vel_norm, count0 in train_loader:
            seq_events5 = [x.to(device, non_blocking=True) for x in seq_events5]
            y_depth_norm = y_depth_norm.to(device, non_blocking=True)  # (B,T)
            y_vel_norm = y_vel_norm.to(device, non_blocking=True)      # (B,1)
            count0 = count0.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device_type, enabled=use_amp):
                # pred_depth_norm, pred_vel_norm = model(seq_events5)
                pred_depth_norm, pred_vel_norm = model(seq_events5, count0=count0)

                # 2D histogram sample weights
                y_vel_raw = y_vel_norm * vel_std_dev + vel_mean_dev
                y_depth_last_raw = y_depth_norm[:, -1:] * depth_std_dev + depth_mean_dev
                sample_w = lookup_sample_weights_2d(
                    y_vel_raw, y_depth_last_raw,
                    hist_vel_edges_t, hist_depth_edges_t, hist_bin_wts_t)

                loss_d = weighted_smooth_l1_loss(pred_depth_norm, y_depth_norm, sample_w)
                loss_v = weighted_smooth_l1_loss(pred_vel_norm, y_vel_norm, sample_w)
                loss = lambda_d * loss_d + lambda_v * loss_v

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            train_loss += float(loss.item())
            train_loss_d += float(loss_d.item())
            train_loss_v += float(loss_v.item())
            n_batches += 1

        train_loss /= max(1, n_batches)
        train_loss_d /= max(1, n_batches)
        train_loss_v /= max(1, n_batches)

        model.eval()
        val_loss = 0.0
        val_loss_d = 0.0
        val_loss_v = 0.0
        n_batches = 0

        with torch.no_grad():
            for seq_events5, y_depth_norm, y_vel_norm, count0 in val_loader:
                seq_events5 = [x.to(device, non_blocking=True) for x in seq_events5]
                y_depth_norm = y_depth_norm.to(device, non_blocking=True)
                y_vel_norm = y_vel_norm.to(device, non_blocking=True)
                count0 = count0.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device_type, enabled=use_amp):
                    # pred_depth_norm, pred_vel_norm = model(seq_events5)
                    pred_depth_norm, pred_vel_norm = model(seq_events5, count0=count0)

                    y_vel_raw = y_vel_norm * vel_std_dev + vel_mean_dev
                    y_depth_last_raw = y_depth_norm[:, -1:] * depth_std_dev + depth_mean_dev
                    sample_w = lookup_sample_weights_2d(
                        y_vel_raw, y_depth_last_raw,
                        hist_vel_edges_t, hist_depth_edges_t, hist_bin_wts_t)

                    loss_d = weighted_smooth_l1_loss(pred_depth_norm, y_depth_norm, sample_w)
                    loss_v = weighted_smooth_l1_loss(pred_vel_norm, y_vel_norm, sample_w)
                    loss = lambda_d * loss_d + lambda_v * loss_v

                val_loss += float(loss.item())
                val_loss_d += float(loss_d.item())
                val_loss_v += float(loss_v.item())
                n_batches += 1

        val_loss /= max(1, n_batches)
        val_loss_d /= max(1, n_batches)
        val_loss_v /= max(1, n_batches)

        print(
            f"[Epoch {epoch:03d}/{epochs}] "
            f"train={train_loss:.6f} (d={train_loss_d:.6f}, v={train_loss_v:.6f}) "
            f"val={val_loss:.6f} (d={val_loss_d:.6f}, v={val_loss_v:.6f})"
        )

        epoch_indices.append(epoch)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_depth_losses.append(train_loss_d)
        val_depth_losses.append(val_loss_d)
        train_vel_losses.append(train_loss_v)
        val_vel_losses.append(val_loss_v)

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_loss": best_val,
                "depth_mean": float(depth_mean),
                "depth_std": float(depth_std),
                "vel_mean": float(vel_mean),
                "vel_std": float(vel_std),

                "T": T,
                "L_per_slice": L_per_slice,
                "dx": dx,
                "dy": dy,
                "collapse_polarity": collapse_polarity,
                "recurrent_block_type": recurrent_block_type,

                # label generation settings
                "vel_label_window_length": vel_label_window_length,
                "vel_label_polyorder": vel_label_polyorder,
                "vel_label_causal": vel_label_causal,

                # model-side baseline settings
                "sg_window": sg_window,
                "sg_polyorder": sg_polyorder,
                "vel_feature_window": vel_feature_window,

                "count_ref": float(count_ref),
                "eps_count": 1.0,
                "baseline_slices": 10,

                # motion gate (velocity only)
                "motion_range_dead": float(motion_range_dead),
                "motion_range_tau": float(motion_range_tau),
            }, os.path.join(checkpoint_dir, "recurrent_joint_best.pth"))

    plt.figure(figsize=(9, 5))
    plt.plot(epoch_indices, train_losses, label="Train total")
    plt.plot(epoch_indices, val_losses, label="Val total")
    plt.plot(epoch_indices, train_depth_losses, "--", label="Train depth")
    plt.plot(epoch_indices, val_depth_losses, "--", label="Val depth")
    plt.plot(epoch_indices, train_vel_losses, ":", label="Train vel")
    plt.plot(epoch_indices, val_vel_losses, ":", label="Val vel")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Recurrent Depth-Velocity Training/Validation Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(checkpoint_dir, "loss_curve.png"), dpi=150)
    plt.close()

    full_dataset = ConcatDataset([train_raw, val_raw])
    test_recurrent_joint_dv_model_with_sg(model=model,
    dataset=full_dataset,collate_fn=make_collate_event_windows_to_step_xyptb_joint_with_count0(T=T),
    batch_size=batch_size,device=device,depth_mean=depth_mean,depth_std=depth_std,
    vel_mean=vel_mean,vel_std=vel_std,preds_are_normalized=True,targets_are_normalized=False,
    save_dir=checkpoint_dir,)

    return model, train_raw, val_raw, depth_mean, depth_std, vel_mean, vel_std

def test_recurrent_joint_dv_model_with_sg(model,dataset,collate_fn,batch_size=16,device=None,
                                          depth_mean=None,depth_std=None,vel_mean=None,vel_std=None,
                                          preds_are_normalized=True,targets_are_normalized=False,
                                          save_dir="checkpoints_recurrent_joint_dv_from_depth",plot=True,
                                          return_arrays=False,
                                          ):
    """
    Test function for the recurrent model with:
      - depth prediction at every step
      - velocity prediction at final step
      - SG baseline velocity computed from predicted depth history

    Model output is expected to be one of:
      (pred_depth, pred_vel)
      (pred_depth, pred_vel, ...)
    where:
      pred_depth: (B,T)
      pred_vel:   (B,1)

    If the model has:
      model.sg_coeffs
      model.depth_mean / depth_std
      model.vel_mean / vel_std
    then the SG baseline velocity is also reconstructed and evaluated.
    Args:
        dataset:
            raw dataset preferred (targets_are_normalized=False)
        depth_mean/std, vel_mean/std:
            training-set normalization stats
    """
    os.makedirs(save_dir, exist_ok=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    model.eval()
    model.to(device)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    # use provided stats if available; otherwise try model buffers
    if depth_mean is None and hasattr(model, "depth_mean"):
        depth_mean = float(model.depth_mean.detach().cpu().item())
    if depth_std is None and hasattr(model, "depth_std"):
        depth_std = float(model.depth_std.detach().cpu().item())
    if vel_mean is None and hasattr(model, "vel_mean"):
        vel_mean = float(model.vel_mean.detach().cpu().item())
    if vel_std is None and hasattr(model, "vel_std"):
        vel_std = float(model.vel_std.detach().cpu().item())

    use_stats = (
        depth_mean is not None and depth_std is not None and
        vel_mean is not None and vel_std is not None
    )

    if use_stats:
        depth_mean_t = torch.tensor(depth_mean, dtype=torch.float32, device=device).view(1, 1)
        depth_std_t  = torch.tensor(depth_std,  dtype=torch.float32, device=device).view(1, 1)
        vel_mean_t   = torch.tensor(vel_mean,   dtype=torch.float32, device=device).view(1, 1)
        vel_std_t    = torch.tensor(vel_std,    dtype=torch.float32, device=device).view(1, 1)
    
    all_depth_true = []
    all_depth_pred = []
    all_vel_true = []
    all_vel_pred = []
    all_vel_base = []   # SG baseline from predicted depth history

    batch_total_losses = []
    batch_depth_losses = []
    batch_vel_losses = []

    with torch.no_grad():
        for seq_events5, y_depth, y_vel, count0 in loader:
            seq_events5 = [x.to(device, non_blocking=True) for x in seq_events5]
            y_depth = y_depth.to(device, non_blocking=True)   # (B,T)
            y_vel   = y_vel.to(device, non_blocking=True)     # (B,1)
            count0 = count0.to(device, non_blocking=True)

            # out = model(seq_events5)
            out = model(seq_events5, count0=count0)
            if isinstance(out, tuple):
                pred_depth = out[0]
                pred_vel = out[1]
            else:
                raise ValueError("Recurrent model must return at least (pred_depth, pred_vel).")
            
             # ---- de-normalize predictions ----
            if preds_are_normalized:
                if not use_stats:
                    raise ValueError("preds_are_normalized=True but normalization stats were not provided.")
                pred_depth_real = pred_depth * depth_std_t + depth_mean_t    # (B,T)
                pred_vel_real   = pred_vel   * vel_std_t   + vel_mean_t      # (B,1)
            else:
                pred_depth_real = pred_depth
                pred_vel_real   = pred_vel

            # ---- de-normalize targets only if dataset is normalized ----
            if targets_are_normalized:
                if not use_stats:
                    raise ValueError("targets_are_normalized=True but normalization stats were not provided.")
                y_depth_real = y_depth * depth_std_t + depth_mean_t
                y_vel_real   = y_vel   * vel_std_t   + vel_mean_t
            else:
                y_depth_real = y_depth
                y_vel_real   = y_vel

            # ---- reconstruct SG baseline from predicted depth history ----
            # Use model.sg_coeffs if present
            if hasattr(model, "sg_coeffs"):
                coeffs = model.sg_coeffs.to(device)   # shape (1,W)
                sg_window = coeffs.shape[1]

                if pred_depth_real.shape[1] < sg_window:
                    raise ValueError(
                        f"pred_depth_real has T={pred_depth_real.shape[1]} but sg_window={sg_window}"
                    )

                d_hist = pred_depth_real[:, -sg_window:]            # (B,W)
                vel_base_real = (d_hist * coeffs).sum(dim=1, keepdim=True)   # (B,1)
            else:
                vel_base_real = torch.full_like(y_vel_real, float("nan"))

            # ---- losses in real units for reporting ----
            loss_d = F.mse_loss(pred_depth_real, y_depth_real)
            loss_v = F.mse_loss(pred_vel_real, y_vel_real)
            loss_total = loss_d + loss_v

            batch_total_losses.append(float(loss_total.item()))
            batch_depth_losses.append(float(loss_d.item()))
            batch_vel_losses.append(float(loss_v.item()))

            all_depth_true.append(y_depth_real.detach().cpu().numpy())
            all_depth_pred.append(pred_depth_real.detach().cpu().numpy())
            all_vel_true.append(y_vel_real.detach().cpu().numpy())
            all_vel_pred.append(pred_vel_real.detach().cpu().numpy())
            all_vel_base.append(vel_base_real.detach().cpu().numpy())

    all_depth_true = np.concatenate(all_depth_true, axis=0)   # (N,T)
    all_depth_pred = np.concatenate(all_depth_pred, axis=0)   # (N,T)
    all_vel_true   = np.concatenate(all_vel_true, axis=0).reshape(-1)
    all_vel_pred   = np.concatenate(all_vel_pred, axis=0).reshape(-1)
    all_vel_base   = np.concatenate(all_vel_base, axis=0).reshape(-1)

    # ---------- depth metrics ----------
    depth_true_flat = all_depth_true.reshape(-1)
    depth_pred_flat = all_depth_pred.reshape(-1)

    depth_mse = np.mean((depth_pred_flat - depth_true_flat) ** 2)
    depth_rmse = np.sqrt(depth_mse)
    depth_mae = np.mean(np.abs(depth_pred_flat - depth_true_flat))

    ss_res_d = np.sum((depth_true_flat - depth_pred_flat) ** 2)
    ss_tot_d = np.sum((depth_true_flat - np.mean(depth_true_flat)) ** 2) + 1e-12
    depth_r2 = 1.0 - ss_res_d / ss_tot_d

    # last depth only
    depth_last_true = all_depth_true[:, -1]
    depth_last_pred = all_depth_pred[:, -1]
    depth_last_mse = np.mean((depth_last_pred - depth_last_true) ** 2)
    depth_last_rmse = np.sqrt(depth_last_mse)
    depth_last_mae = np.mean(np.abs(depth_last_pred - depth_last_true))

    # ---------- corrected velocity metrics ----------
    vel_mse = np.mean((all_vel_pred - all_vel_true) ** 2)
    vel_rmse = np.sqrt(vel_mse)
    vel_mae = np.mean(np.abs(all_vel_pred - all_vel_true))

    ss_res_v = np.sum((all_vel_true - all_vel_pred) ** 2)
    ss_tot_v = np.sum((all_vel_true - np.mean(all_vel_true)) ** 2) + 1e-12
    vel_r2 = 1.0 - ss_res_v / ss_tot_v

    # ---------- baseline velocity metrics ----------
    valid_base = np.isfinite(all_vel_base)
    if np.any(valid_base):
        vel_base_mse = np.mean((all_vel_base[valid_base] - all_vel_true[valid_base]) ** 2)
        vel_base_rmse = np.sqrt(vel_base_mse)
        vel_base_mae = np.mean(np.abs(all_vel_base[valid_base] - all_vel_true[valid_base]))

        ss_res_b = np.sum((all_vel_true[valid_base] - all_vel_base[valid_base]) ** 2)
        ss_tot_b = np.sum((all_vel_true[valid_base] - np.mean(all_vel_true[valid_base])) ** 2) + 1e-12
        vel_base_r2 = 1.0 - ss_res_b / ss_tot_b
    else:
        vel_base_mse = np.nan
        vel_base_rmse = np.nan
        vel_base_mae = np.nan
        vel_base_r2 = np.nan

    metrics = {
        "num_samples": int(all_vel_true.shape[0]),

        "avg_batch_total_mse": float(np.mean(batch_total_losses)),
        "avg_batch_depth_mse": float(np.mean(batch_depth_losses)),
        "avg_batch_vel_mse": float(np.mean(batch_vel_losses)),

        "depth_mse_allT": float(depth_mse),
        "depth_rmse_allT": float(depth_rmse),
        "depth_mae_allT": float(depth_mae),
        "depth_r2_allT": float(depth_r2),

        "depth_last_mse": float(depth_last_mse),
        "depth_last_rmse": float(depth_last_rmse),
        "depth_last_mae": float(depth_last_mae),

        "vel_mse": float(vel_mse),
        "vel_rmse": float(vel_rmse),
        "vel_mae": float(vel_mae),
        "vel_r2": float(vel_r2),

        "vel_base_mse": float(vel_base_mse),
        "vel_base_rmse": float(vel_base_rmse),
        "vel_base_mae": float(vel_base_mae),
        "vel_base_r2": float(vel_base_r2),
    }

    print("\n===== Recurrent Joint Depth-Velocity with SG Test Results =====")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    if plot:
        # 1) last-depth scatter
        plt.figure(figsize=(6, 6))
        plt.scatter(depth_last_true, depth_last_pred, s=10, alpha=0.7)
        lo = min(depth_last_true.min(), depth_last_pred.min())
        hi = max(depth_last_true.max(), depth_last_pred.max())
        plt.plot([lo, hi], [lo, hi], 'r--', linewidth=1)
        plt.xlabel("Ground Truth Depth (last)")
        plt.ylabel("Predicted Depth (last)")
        plt.title("Last Depth Prediction vs Ground Truth")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, "pred_vs_gt_depth_last.png"), dpi=200, bbox_inches="tight")
        plt.close()

        # 2) corrected velocity scatter
        plt.figure(figsize=(6, 6))
        plt.scatter(all_vel_true, all_vel_pred, s=10, alpha=0.7, label="Corrected")
        lo = min(all_vel_true.min(), all_vel_pred.min())
        hi = max(all_vel_true.max(), all_vel_pred.max())
        plt.plot([lo, hi], [lo, hi], 'r--', linewidth=1)
        plt.xlabel("Ground Truth Velocity")
        plt.ylabel("Predicted Velocity")
        plt.title("Corrected Velocity vs Ground Truth")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.savefig(os.path.join(save_dir, "pred_vs_gt_velocity_corrected.png"), dpi=200, bbox_inches="tight")
        plt.close()

        # 3) baseline velocity scatter
        if np.any(valid_base):
            plt.figure(figsize=(6, 6))
            plt.scatter(all_vel_true[valid_base], all_vel_base[valid_base], s=10, alpha=0.7, label="Baseline SG")
            lo = min(all_vel_true[valid_base].min(), all_vel_base[valid_base].min())
            hi = max(all_vel_true[valid_base].max(), all_vel_base[valid_base].max())
            plt.plot([lo, hi], [lo, hi], 'r--', linewidth=1)
            plt.xlabel("Ground Truth Velocity")
            plt.ylabel("Baseline SG Velocity")
            plt.title("Baseline SG Velocity vs Ground Truth")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.savefig(os.path.join(save_dir, "pred_vs_gt_velocity_baseline.png"), dpi=200, bbox_inches="tight")
            plt.close()

        # 4) velocity over sample index
        plt.figure(figsize=(12, 4))
        plt.plot(all_vel_true, label="GT vel", linewidth=1.2)
        plt.plot(all_vel_pred, label="Pred vel (corrected)", linewidth=1.0)
        if np.any(valid_base):
            plt.plot(all_vel_base, label="Baseline SG vel", linewidth=1.0, alpha=0.8)
        plt.xlabel("Sample Index")
        plt.ylabel("Velocity")
        plt.title("Velocity Prediction Over Dataset Order")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, "pred_over_index_velocity.png"), dpi=200, bbox_inches="tight")
        plt.close()

        # 5) residual histograms
        plt.figure(figsize=(7, 4))
        plt.hist(depth_last_pred - depth_last_true, bins=40)
        plt.xlabel("Residual (Pred - GT)")
        plt.ylabel("Count")
        plt.title("Last Depth Residual Histogram")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, "residual_hist_depth_last.png"), dpi=200, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(7, 4))
        plt.hist(all_vel_pred - all_vel_true, bins=40, alpha=0.7, label="Corrected")
        if np.any(valid_base):
            plt.hist(all_vel_base[valid_base] - all_vel_true[valid_base], bins=40, alpha=0.5, label="Baseline SG")
        plt.xlabel("Residual (Pred - GT)")
        plt.ylabel("Count")
        plt.title("Velocity Residual Histogram")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.savefig(os.path.join(save_dir, "residual_hist_velocity.png"), dpi=200, bbox_inches="tight")
        plt.close()

        np.save(os.path.join(save_dir, "depth_true_all.npy"), all_depth_true)
        np.save(os.path.join(save_dir, "depth_pred_all.npy"), all_depth_pred)
        np.save(os.path.join(save_dir, "vel_true.npy"), all_vel_true)
        np.save(os.path.join(save_dir, "vel_pred.npy"), all_vel_pred)
        np.save(os.path.join(save_dir, "vel_base.npy"), all_vel_base)

    if return_arrays:
        return metrics, all_depth_true, all_depth_pred, all_vel_true, all_vel_pred, all_vel_base
    return metrics

            

    
def test_trained_flicker_models_on_new_dataset(new_mother_path,new_folders,time_window,min_x,min_y,
                                               dx,dy,new_start_times,batch_size=16,device=None,
                                               save_root="./checkpoints_flicker_model_test",
                                               recurrent_joint_ckpt=None,
                                               recurrent_from_depth_ckpt=None,
                                               ):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(save_root, exist_ok=True)

    results = {}

    # -------------------------------------------------
    # 1) recurrent joint depth-velocity model
    # -------------------------------------------------
    if recurrent_joint_ckpt is not None:
        ckpt = torch.load(recurrent_joint_ckpt, map_location=device)

        T = ckpt.get("T", 5)
        L_per_slice = ckpt.get("L_per_slice", 10)
        collapse_polarity = ckpt.get("collapse_polarity", True)
        recurrent_block_type = ckpt.get("recurrent_block_type", "convlstm")

        depth_mean = ckpt["depth_mean"]
        depth_std = ckpt["depth_std"]
        vel_mean = ckpt["vel_mean"]
        vel_std = ckpt["vel_std"]

        count_ref = ckpt.get("count_ref", 175.0)

        recurrent_dataset = build_concat_depth_velocity_window_dataset_with_baseline(
            mother_path=new_mother_path,
            folders=new_folders,
            time_window=time_window,
            min_x=min_x,
            min_y=min_y,
            dx=dx,
            dy=dy,
            start_times=new_start_times,
            T=T,
            target_mode="last",
            baseline_slices=ckpt.get("baseline_slices", 10),
            baseline_side="auto",
        )

        recurrent_model = make_recurrent_depth_velocity_model(
            T=T,
            L_per_slice=L_per_slice,
            H=dy,
            W=dx,
            collapse_polarity=collapse_polarity,
            recurrent_block_type=recurrent_block_type,
            stem_out_channels=24,
            base_num_channels=24,
            num_encoders=1,
            num_residual_blocks=1,
            count_ref=count_ref,
            eps_count=1.0,
            return_vox=False,
        ).to(device)

        recurrent_model.load_state_dict(ckpt["model"])
        recurrent_model.eval()

        recurrent_save_dir = os.path.join(save_root, "recurrent_joint_eval")
        os.makedirs(recurrent_save_dir, exist_ok=True)

        recurrent_metrics = test_recurrent_joint_dv_model(
            model=recurrent_model,
            dataset=recurrent_dataset,
            collate_fn=make_collate_event_windows_to_step_xyptb_joint_with_count0(T=T),
            batch_size=batch_size,
            device=device,
            depth_mean=depth_mean,
            depth_std=depth_std,
            vel_mean=vel_mean,
            vel_std=vel_std,
            preds_are_normalized=True,
            targets_are_normalized=False,
            save_dir=recurrent_save_dir,
        )

        results["recurrent_joint"] = recurrent_metrics

    # -------------------------------------------------
    # 2) recurrent joint model with velocity target derived from depth
    # -------------------------------------------------
    if recurrent_from_depth_ckpt is not None:
        ckpt = torch.load(recurrent_from_depth_ckpt, map_location=device)

        T = ckpt.get("T", 15)
        L_per_slice = ckpt.get("L_per_slice", 10)
        collapse_polarity = ckpt.get("collapse_polarity", True)
        recurrent_block_type = ckpt.get("recurrent_block_type", "convlstm")

        depth_mean = ckpt["depth_mean"]
        depth_std = ckpt["depth_std"]
        vel_mean = ckpt["vel_mean"]
        vel_std = ckpt["vel_std"]

        vel_label_window_length = ckpt.get("vel_label_window_length", 7)
        vel_label_polyorder = ckpt.get("vel_label_polyorder", 2)
        vel_label_causal = ckpt.get("vel_label_causal", True)

        sg_window = ckpt.get("sg_window", 7)
        sg_polyorder = ckpt.get("sg_polyorder", 2)
        vel_feature_window = ckpt.get("vel_feature_window", 7)
        count_ref = ckpt.get("count_ref", 175.0)

        # IMPORTANT:
        # this dataset builds GT velocity from the depth trajectory, not from base_ds.v_list
        recurrent_from_depth_dataset = build_concat_depth_velocity_from_depth_window_dataset_with_baseline(
            mother_path=new_mother_path,
            folders=new_folders,
            time_window=time_window,
            min_x=min_x,
            min_y=min_y,
            dx=dx,
            dy=dy,
            start_times=new_start_times,
            T=T,
            target_mode="last",
            vel_label_window_length=vel_label_window_length,
            vel_label_polyorder=vel_label_polyorder,
            vel_label_causal=vel_label_causal,
            baseline_slices=ckpt.get("baseline_slices", 10),
            baseline_side="auto",
        )

        recurrent_from_depth_model = make_recurrent_depth_velocity_model_from_depth(
            T=T,
            L_per_slice=L_per_slice,
            H=dy,
            W=dx,
            collapse_polarity=collapse_polarity,
            recurrent_block_type=recurrent_block_type,
            stem_out_channels=24,
            base_num_channels=24,
            num_encoders=1,
            num_residual_blocks=1,
            depth_mean=float(depth_mean),
            depth_std=float(depth_std),
            vel_mean=float(vel_mean),
            vel_std=float(vel_std),
            dt=float(time_window) * 1e-3,
            sg_window=sg_window,
            sg_polyorder=sg_polyorder,
            vel_feature_window=vel_feature_window,
            count_ref=count_ref,
            eps_count=1.0,
            return_vox=False,
            motion_range_dead=float(ckpt.get("motion_range_dead", 2e-4)),
            motion_range_tau=float(ckpt.get("motion_range_tau", 0.5e-4)),
        ).to(device)

        recurrent_from_depth_model.load_state_dict(ckpt["model"])
        recurrent_from_depth_model.eval()

        recurrent_from_depth_save_dir = os.path.join(save_root, "recurrent_from_depth_eval")
        os.makedirs(recurrent_from_depth_save_dir, exist_ok=True)

        recurrent_from_depth_metrics = test_recurrent_joint_dv_model_with_sg(
            model=recurrent_from_depth_model,
            dataset=recurrent_from_depth_dataset,
            collate_fn=make_collate_event_windows_to_step_xyptb_joint_with_count0(T=T),
            batch_size=batch_size,
            device=device,
            depth_mean=depth_mean,
            depth_std=depth_std,
            vel_mean=vel_mean,
            vel_std=vel_std,
            preds_are_normalized=True,
            targets_are_normalized=False,
            save_dir=recurrent_from_depth_save_dir,
        )

        results["recurrent_from_depth"] = recurrent_from_depth_metrics

    return results



if __name__ == "__main__":

    # flickering data
    mother_path = 'event_folder_reindex/var_input/flickering_depth'
    flicker_folders = ['test50','test51','test52','test53','test54',
                    'test55','test56','test57','test58','test59',
                    'test60','test61','test62',
                    'test63','test64','test65','test66','test67',
                    'test68','test69','test70',
                    'test71','test72','test73','test74','test75',
                    'test76','test77','test78',
                    'test79','test80','test81','test82','test83',
                    'test84','test85','test86',
                    'test87','test88','test89','test90',
                    'test92','test93','test94','test95',
                    'test96','test97','test98',
                    'test101','test102','test103',
                    'test104','test105','test106',
                    'test108','test110','test111',
                    'test112','test113','test114',
                    'test116','test117','test118','test119',
                    'test120','test121','test122',
                    'test124','test125','test126','test127',
                    'test128','test129','test130',
                    ]
    time_window = 1 
    min_x = 395 
    min_y = 125
    dx = 40
    dy = 40
    smoothing = "none"
    start_times = [297, 383, 560, 264, 254,
                    599, 400, 328, 298, 277,
                    267, 257, 252,
                    586, 400, 332, 302, 278,
                    263, 256, 249,
                    596, 401, 331, 303, 277,
                    264, 258, 250,
                    597, 401, 335, 300, 278,
                    266, 258, 250,
                    277, 269, 258, 252, #test90
                    1159, 1178, 1172, 1173,
                    1175, 1175, 1175, #test98
                    1168, 1173, 1175,
                    1172, 1175, 1174, #test106
                    1165, 1170, 1173,
                    1175, 1172, 1174, #test114
                    1153, 1167, 1171, 1172,
                    1172, 1173, 1175, #test122
                    1155, 1160, 1165, 1168,
                    1170, 1173, 1173,
                    ]

    speed_labels = ['0.4m/s','0.2m/s','0.1m/s','0.6m/s','0.8m/s',
                    '0.1m/s','0.2m/s','0.3m/s','0.4m/s','0.5m/s',
                    '0.6m/s','0.7m/s','0.8m/s',
                    '0.1m/s','0.2m/s','0.3m/s','0.4m/s','0.5m/s',
                    '0.6m/s','0.7m/s','0.8m/s',
                    '0.1m/s','0.2m/s','0.3m/s','0.4m/s','0.5m/s',
                    '0.6m/s','0.7m/s','0.8m/s',
                    '0.1m/s','0.2m/s','0.3m/s','0.4m/s','0.5m/s',
                    '0.6m/s','0.7m/s','0.8m/s',
                    '0.5m/s','0.6m/s','0.7m/s','0.8m/s',
                    '-0.2m/s','-0.3m/s','-0.4m/s','-0.5m/s',
                    '-0.6m/s','-0.7m/s','-0.8m/s',
                    '-0.3m/s','-0.4m/s','-0.5m/s',
                    '-0.6m/s','-0.7m/s','-0.8m/s',
                    '-0.2m/s','-0.4m/s','-0.5m/s',
                    '-0.6m/s','-0.7m/s','-0.8m/s',
                    '-0.2m/s','-0.3m/s','-0.4m/s','-0.5m/s',
                    '-0.6m/s','-0.7m/s','-0.8m/s',
                    '-0.2m/s','-0.3m/s','-0.4m/s','-0.5m/s',
                    '-0.6m/s','-0.7m/s','-0.8m/s'
                    ]
    



    train_recurrent_joint_dv_model_from_depth(mother_path=mother_path,folders=flicker_folders,time_window=time_window,min_x=min_x,
                                   min_y=min_y,dx=dx,dy=dy,start_times=start_times)



    ## train thin sensor model

    mother_path_thin = 'event_folder_reindex/var_input/flickering_depth_thin'
    flicker_folders_thin = [
                          'test41','test42','test43','test44','test45','test46',
                          'test48','test49','test50','test51','test52',
                          'test53','test54','test55','test56','test57','test58',
                          'test59','test60','test61','test62','test63','test64',
                          'test65','test66','test67','test68','test69','test70',
                          'test71','test72','test73','test74','test75','test76',
                          'test77','test78','test79','test80',
                          'test81','test82','test83','test84','test85',
                          'test86','test87','test88','test89','test90',
                          'test91','test92','test93','test94','test95','test96',
                          'test97','test98','test99','test100','test101','test102',
                          'test103','test104','test105','test106','test107','test108',
                          'test109','test110','test111','test112','test113','test114',
                          'test115','test116','test117','test118','test119','test120',
                          'test121','test122','test123','test124','test125','test126',
                          'test127','test128','test129','test130',
                    ]
    speed_labels_thin = [
        '-0.1m/s','-0.2m/s','-0.3m/s','-0.4m/s','-0.5m/s','-0.6m/s',
        '-0.2m/s','-0.3m/s','-0.4m/s','-0.5m/s','-0.6m/s',
        '-0.1m/s','-0.2m/s','-0.3m/s','-0.4m/s','-0.5m/s','-0.6m/s',
        '-0.1m/s','-0.2m/s','-0.3m/s','-0.4m/s','-0.5m/s','-0.6m/s',
        '-0.1m/s','-0.2m/s','-0.3m/s','-0.4m/s','-0.5m/s','-0.6m/s',
        '-0.1m/s','-0.2m/s','-0.3m/s','-0.4m/s','-0.5m/s','-0.6m/s',
        '-0.3m/s','-0.4m/s','-0.5m/s','-0.6m/s',
        '0.1m/s','0.3m/s','0.4m/s','0.5m/s','0.6m/s',
        '-0.1m/s','-0.3m/s','-0.4m/s','-0.5m/s','-0.6m/s',
        '0.1m/s','0.2m/s','0.3m/s','0.4m/s','0.5m/s','0.6m/s',
        '0.1m/s','0.2m/s','0.3m/s','0.4m/s','0.5m/s','0.6m/s',
        '0.1m/s','0.2m/s','0.3m/s','0.4m/s','0.5m/s','0.6m/s',
        '0.1m/s','0.2m/s','0.3m/s','0.4m/s','0.5m/s','0.6m/s',
        '0.1m/s','0.2m/s','0.3m/s','0.4m/s','0.5m/s','0.6m/s',
        '0.1m/s','0.2m/s','0.3m/s','0.4m/s','0.5m/s','0.6m/s',
        '0.3m/s','0.4m/s','0.5m/s','0.6m/s',
    ]
    start_times_thin = [
        1190,1191,1190,1190,1189,1190,
        1190,1190,1190,1190,1190,
        1190,1190,1190,1190,1190,1190,
        1190,1190,1189,1190,1190,1191,
        1190,1190,1191,1189,1187,1190,
        1190,1193,1189,1191,1191,1190,
        1190,1190,1190,1191,
        641,348,310,290,273,
        1190,1189,1190,1188,1189,
        633,417,348,309,284,268,
        632,420,346,311,286,276,
        646,420,347,311,287,273,
        647,421,348,311,287,274,
        648,420,346,309,287,274,
        648,420,348,310,287,276,
        348,311,288,275,
    ]

    time_window_thin = 1 
    min_x_thin = 395 
    min_y_thin = 125
    dx_thin = 40
    dy_thin = 40
    smoothing_thin = "none"

    train_recurrent_joint_dv_model(mother_path=mother_path_thin, folders=flicker_folders_thin, time_window=time_window_thin, min_x=min_x_thin, min_y=min_y_thin, 
                                   dx=dx_thin, dy=dy_thin, start_times=start_times_thin,
                                    T=7, L_per_slice=10,
                                    batch_size=16, epochs=100, lr=1e-4, weight_decay=1e-4,
                                    val_folder_set=None, device=None,
                                    lambda_d=1.0, lambda_v=0.3,
                                    collapse_polarity=False,
                                    recurrent_block_type='convlstm',
                                    n_vel_bins=20, n_depth_bins=10, weight_floor=0.2, weight_cap=10.0,
                                    checkpoint_dir="./checkpoints_recurrent_joint_dv_thin/",
                                    )





    ## test trained flicker model
    mother_path_test = 'event_folder_reindex/var_input/flickering_depth_test'
    flicker_folders_test = [
                    'test1','test2','test3','test4','test5', 
                    'test6','test7','test8','test9','test10',
                    ]
    time_window = 1 
    min_x = 395
    min_y = 125
    dx = 40
    dy = 40
    smoothing = "none"
    start_times_test = [
                        600, 402, 302, 268, 257,
                        1163, 1168, 1171, 1172, 1175,
                        ]
    speed_labels_test = [
                    '0.1m/s','0.2m/s','0.4m/s','0.6m/s','0.8m/s',
                    '-0.2m/s','-0.3m/s','-0.4m/s','-0.6m/s','-0.8m/s',
                    ]

    test_trained_flicker_models_on_new_dataset(
    new_mother_path=mother_path_test,new_folders=flicker_folders_test,
    time_window=time_window,min_x=min_x,min_y=min_y,dx=dx,dy=dy,
    new_start_times=start_times_test,batch_size=16,
    recurrent_from_depth_ckpt="./checkpoints_recurrent_joint_dv_from_depth/recurrent_joint_best.pth",
)


    ## test trained flicker_thin model
    mother_path_test_thin = 'event_folder_reindex/var_input/flickering_depth_thin_test'
    flicker_folders_test_thin = [
                    'test11','test12','test13','test14','test15',
                    'test16','test17','test18','test19','test20',
                    ]
    speed_labels_test_thin = [
                    '0.2m/s','0.3m/s','0.4m/s','0.5m/s','0.6m/s',
                    '-0.2m/s','-0.3m/s','-0.4m/s','-0.5m/s','-0.6m/s',
                    ]
    start_times_test_thin = [
                    425,356,317,291,277,
                    1179,1181,1180,1179,1178,
                        ]
    

    test_trained_flicker_models_on_new_dataset(
    new_mother_path=mother_path_test_thin,new_folders=flicker_folders_test_thin,
    time_window=time_window_thin,min_x=min_x_thin,min_y=min_y_thin,dx=dx_thin,dy=dy_thin,
    new_start_times=start_times_test_thin,batch_size=16,
    save_root="./checkpoints_flicker_model_test_thin",
    recurrent_joint_ckpt="./checkpoints_recurrent_joint_dv_thin/recurrent_joint_best.pth",
)
