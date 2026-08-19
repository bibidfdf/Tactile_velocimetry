import math
import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset



def savgol_coeffs_1d(window_length: int, polyorder: int, deriv: int = 0,
                     delta: float = 1.0, causal: bool = False) -> np.ndarray:
    """
    Compute Savitzky-Golay FIR coefficients by least squares.

    If causal=False, uses a centered window.
    If causal=True, uses a backward-looking window ending at the current time.
    """
    if window_length <= polyorder:
        raise ValueError("window_length must be > polyorder")

    if causal:
        x = np.arange(-(window_length - 1), 1, dtype=np.float64)   # old ... current
    else:
        if window_length % 2 == 0:
            raise ValueError("Centered Savitzky-Golay requires odd window_length")
        half = window_length // 2
        x = np.arange(-half, half + 1, dtype=np.float64)

    A = np.stack([x ** i for i in range(polyorder + 1)], axis=1)   # (W, p+1)
    pinv = np.linalg.pinv(A)                                        # (p+1, W)
    coeffs = pinv[deriv] * math.factorial(deriv) / (delta ** deriv)
    return coeffs.astype(np.float32)


def apply_fir_same_1d(x: np.ndarray, coeffs: np.ndarray, causal: bool = False) -> np.ndarray:
    """
    Apply FIR coefficients to a 1D signal with edge padding.
    """
    x = np.asarray(x, dtype=np.float64)
    coeffs = np.asarray(coeffs, dtype=np.float64)
    W = len(coeffs)

    if causal:
        pad_left, pad_right = W - 1, 0
    else:
        half = W // 2
        pad_left, pad_right = half, half

    xp = np.pad(x, (pad_left, pad_right), mode="edge")
    y = np.empty_like(x, dtype=np.float64)

    for i in range(len(x)):
        y[i] = np.dot(coeffs, xp[i:i + W])

    return y.astype(np.float32)

def compute_velocity_from_depth_series(
    depth_series,
    dt: float,
    window_length: int = 7,
    polyorder: int = 2,
    causal: bool = True,   # NEW default: causal label to match inference
) -> np.ndarray:
    """
    Build velocity labels from the depth trajectory itself.

    For training this recurrent-from-depth model, use causal=True so that
    the label matches the same causal SG logic used online.
    """
    depth_series = np.asarray(depth_series, dtype=np.float32)
    n = len(depth_series)

    if n < 3:
        return np.zeros(n, dtype=np.float32)

    # make window valid
    if causal:
        w = min(window_length, n)
        w = max(w, polyorder + 1)
    else:
        w = min(window_length, n if n % 2 == 1 else n - 1)
        if w % 2 == 0:
            w -= 1
        w = max(w, polyorder + 1 if (polyorder + 1) % 2 == 1 else polyorder + 2)

    coeffs = savgol_coeffs_1d(w, polyorder, deriv=1, delta=dt, causal=causal)
    vel = apply_fir_same_1d(depth_series, coeffs, causal=causal)
    return vel