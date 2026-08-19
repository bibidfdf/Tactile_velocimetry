import torch
import torch.nn.functional as F
import numpy as np


def MSELoss(prediction, target):
    criterion = torch.nn.MSELoss()
    loss = criterion(prediction, target)
    return loss


# ---------------------------------------------------------------------------
# Histogram-based inverse-density sample weighting
# ---------------------------------------------------------------------------

def compute_histogram_bin_weights_1d(values, n_bins=20, floor=0.2, cap=5.0):
    """
    Compute inverse-density bin weights from a 1D label distribution.

    Each bin weight = target_count / actual_count, where target_count
    makes all non-empty bins contribute equally.  Upweights rare regions,
    downweights overrepresented regions.

    Returns
        bin_edges   : (n_bins+1,) float32
        bin_weights : (n_bins,)   float32
    """
    counts, bin_edges = np.histogram(values, bins=n_bins)
    n_nonempty = max(np.sum(counts > 0), 1)
    target_per_bin = len(values) / n_nonempty
    safe_counts = np.where(counts > 0, counts, 1.0)
    bin_weights = np.where(counts > 0, target_per_bin / safe_counts, 1.0)
    bin_weights = np.clip(bin_weights, floor, cap)
    return bin_edges.astype(np.float32), bin_weights.astype(np.float32)


def compute_histogram_bin_weights_2d(vel_values, depth_values,
                                     n_vel_bins=20, n_depth_bins=10,
                                     floor=0.2, cap=5.0):
    """
    Compute inverse-density bin weights from a 2D (velocity, depth) joint
    distribution.

    Returns
        vel_edges      : (n_vel_bins+1,)               float32
        depth_edges    : (n_depth_bins+1,)              float32
        bin_weights    : (n_vel_bins, n_depth_bins)     float32
    """
    counts, vel_edges, depth_edges = np.histogram2d(
        vel_values, depth_values, bins=[n_vel_bins, n_depth_bins]
    )
    n_nonempty = max(np.sum(counts > 0), 1)
    target_per_bin = len(vel_values) / n_nonempty
    safe_counts = np.where(counts > 0, counts, 1.0)
    bin_weights = np.where(counts > 0, target_per_bin / safe_counts, 1.0)
    bin_weights = np.clip(bin_weights, floor, cap)
    return (vel_edges.astype(np.float32),
            depth_edges.astype(np.float32),
            bin_weights.astype(np.float32))


def lookup_sample_weights_1d(values, bin_edges, bin_weights):
    """
    Look up per-sample weights from precomputed 1D histogram bins.

    Args
        values      : (B,) or (B,1) tensor — raw (un-normalised) labels
        bin_edges   : (n_bins+1,) tensor on same device
        bin_weights : (n_bins,)   tensor on same device
    Returns
        weights : (B,1) tensor
    """
    v = values.reshape(-1)
    idx = torch.bucketize(v, bin_edges[1:-1])
    idx = idx.clamp(0, bin_weights.shape[0] - 1)
    return bin_weights[idx].unsqueeze(1)


def lookup_sample_weights_2d(vel_values, depth_values,
                             vel_edges, depth_edges, bin_weights_2d):
    """
    Look up per-sample weights from precomputed 2D histogram bins.

    Args
        vel_values     : (B,) or (B,1) tensor — raw velocities
        depth_values   : (B,) or (B,1) tensor — raw depths
        vel_edges      : (n_vel_bins+1,) tensor
        depth_edges    : (n_depth_bins+1,) tensor
        bin_weights_2d : (n_vel_bins, n_depth_bins) tensor
    Returns
        weights : (B,1) tensor
    """
    v = vel_values.reshape(-1)
    d = depth_values.reshape(-1)
    v_idx = torch.bucketize(v, vel_edges[1:-1]).clamp(0, bin_weights_2d.shape[0] - 1)
    d_idx = torch.bucketize(d, depth_edges[1:-1]).clamp(0, bin_weights_2d.shape[1] - 1)
    return bin_weights_2d[v_idx, d_idx].unsqueeze(1)


# ---------------------------------------------------------------------------
# Legacy manual-threshold velocity weighting (kept for reference)
# ---------------------------------------------------------------------------

def compute_velocity_sample_weights(
    y_vel_norm: torch.Tensor,
    vel_mean: torch.Tensor,
    vel_std: torch.Tensor,
    y_depth_last_norm: torch.Tensor | None = None,
    depth_mean: torch.Tensor | None = None,
    depth_std: torch.Tensor | None = None,
    depth_gate: float | None = 0.004,   # meters; only downweight low-v when already deep
    v_low_cut: float = 0.10,            # m/s
    v_mid_cut: float = 0.20,            # m/s
    v_high_cut: float = 0.50,           # m/s
    w_low_deep: float = 0.05,           # very low weight for redundant deep low-v windows
    w_mid_deep: float = 0.35,           # moderate weight for 0.1~0.2 m/s deep windows
    w_base: float = 1.0,                # default weight
    w_high: float = 1.5,                # boost rare high-speed windows
) -> torch.Tensor:
    """
    Build per-sample velocity weights from *raw* velocity, with optional depth gate.

    Inputs:
        y_vel_norm:       (B,1) normalized velocity target
        vel_mean/std:     scalar tensors shaped (1,1)
        y_depth_last_norm:(B,1) normalized last-depth target
        depth_mean/std:   scalar tensors shaped (1,1)

    Returns:
        weights: (B,1)
    """
    y_vel_raw = y_vel_norm * vel_std + vel_mean
    vabs = y_vel_raw.abs()

    weights = torch.full_like(vabs, w_base)

    # by default apply the low-speed downweight only when already sufficiently deep
    if (
        depth_gate is not None
        and y_depth_last_norm is not None
        and depth_mean is not None
        and depth_std is not None
    ):
        depth_last_raw = y_depth_last_norm * depth_std + depth_mean
        deep_mask = depth_last_raw >= depth_gate
    else:
        deep_mask = torch.ones_like(vabs, dtype=torch.bool)

    low_mask = (vabs <= v_low_cut) & deep_mask
    mid_mask = (vabs > v_low_cut) & (vabs <= v_mid_cut) & deep_mask
    high_mask = vabs >= v_high_cut

    weights[low_mask] = w_low_deep
    weights[mid_mask] = w_mid_deep
    weights[high_mask] = w_high

    return weights

    


def weighted_smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """
    Weighted SmoothL1 loss for per-sample regression.

    pred, target: (B,1) or (B,D)
    weights:      (B,1)
    """
    per_elem = F.smooth_l1_loss(pred, target, reduction="none")   # (B,1) or (B,D)
    if per_elem.ndim > 1:
        per_sample = per_elem.mean(dim=1, keepdim=True)           # (B,1)
    else:
        per_sample = per_elem.unsqueeze(1)

    num = (per_sample * weights).sum()
    den = weights.sum().clamp_min(1e-6)
    return num / den