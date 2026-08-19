import torch.nn as nn
from os.path import join, dirname, isfile
import torch
import torch.nn.functional as F
import numpy as np
from torchvision.models.resnet import resnet18, ResNet18_Weights
import tqdm
from sklearn.mixture import GaussianMixture
from .submodules import ConvLSTM, ConvGRU, ResidualBlock
from .utils import *

class ValueLayer(nn.Module):
    def __init__(self, mlp_layers, activation=nn.ReLU(), num_channels=9):
        assert mlp_layers[-1] == 1, "Last layer of mlp must have 1 input channel"
        assert mlp_layers[0] == 1, "First layer of mlp must have 1 output channel"

        super().__init__()
        self.mlp = nn.ModuleList()
        self.activation = activation

        # create mlp
        in_channels = 1
        for out_channels in mlp_layers[1:]:
            self.mlp.append(nn.Linear(in_channels, out_channels))
            in_channels = out_channels

        # init with trilinear krenel
        path = join(dirname(__file__), "quantization_layer_init", "trilinear_init.pth")
        if isfile(path):
            state_dict = torch.load(path)
            self.load_state_dict(state_dict)
        else:
            self.init_kernel(num_channels)

    def forward(self, x):
        # create sample of batchsize 1 and input channels 1
        x = x[None,...,None]

        # apply mlp convolution after each hidden, but not final output layer
        for i in range(len(self.mlp[:-1])):
            x = self.activation(self.mlp[i](x))

        x = self.mlp[-1](x)
        x = x.squeeze()

        return x

    def init_kernel(self, num_channels):
        #ts: time offset between event timestamp and bin center after normalization, ts -> k(ts)
        ts = torch.zeros((1, 2000)) 
        optim = torch.optim.Adam(self.parameters(), lr=1e-2)

        torch.manual_seed(1)

        for _ in tqdm.tqdm(range(1000)):  # converges in a reasonable time
            optim.zero_grad()

            ts.uniform_(-1, 1) # fills with uniform distribution random val

            # gt 
            gt_values = self.trilinear_kernel(ts, num_channels) #learnt trilinear kernel

            # pred 
            values = self.forward(ts)

            # otpimize
            loss = (values - gt_values).pow(2).sum()

            loss.backward()
            optim.step()
    
    def trilinear_kernel(self, ts, num_channels):
        # soft binning, hard binning reduces jitter jump at boundaries
        gt_values = torch.zeros_like(ts)

        gt_values[ts > 0] = (1-(num_channels - 1) * ts)[ts > 0] # num channel is num of temp bins
        gt_values[ts < 0] = ((num_channels - 1) * ts + 1)[ts < 0]

        gt_values[ts < -1.0 / (num_channels - 1)] = 0
        gt_values[ts > 1.0 / (num_channels - 1)] = 0

        return gt_values


class QuantizationLayer(nn.Module):
    def __init__(self, dim, mlp_layers=[1,100,100,1],
                 activation=nn.LeakyReLU(negative_slope=0.1)):
        super().__init__()

        self.value_layer = ValueLayer(mlp_layers,
                                      activation=activation,
                                      num_channels=dim[0])

        self.dim = dim # [C, H, W]

    def forward(self, events):
        # points is a list, since events can have any size
        #compute batch size, as [x, y, t, p, b], last rol, last batchidx is b
        events = events.to(dtype=torch.float32)
        B = int((1+events[-1,-1]).item()) 
        num_voxels = int(2 * np.prod(self.dim) * B)
        vox = events[0].new_full([num_voxels,], fill_value=0)
        C, H, W = self.dim

        # Force voxel buffer to float32 explicitly (do NOT use events[0].new_full)
        vox = torch.zeros((num_voxels,), device=events.device, dtype=torch.float32)

        # get values for each channel
        x, y, t, p, b = events.t()

        # # for normalizing timestamp
        # for bi in range(B):
        #     t[events[:,-1] == bi] /= t[events[:, -1] == bi].max()

        p = (p+1)/2

        idx_before_bins = x \
                        + W * y \
                        + 0 \
                        + W * H * C * p \
                        + W * H * C * 2 * b

        for i_bin in range(C):
            values = t * self.value_layer.forward(t - i_bin/(C-1))
            # values = self.value_layer.forward(t - i_bin/(C-1)) # remove t at start to make PWM contribute

            # draw in voxel grid
            idx = idx_before_bins + W * H * i_bin #list of address
            vox.put_(idx.long(), values.to(vox.dtype), accumulate=True) # add if an index multiple times

        vox = vox.view(-1, 2, C, H, W)
        vox = torch.cat([vox[:, 0, ...], vox[:, 1, ...]], 1) #select polarity as separate channel
        

        return vox
    

def _gaussian_kernel2d(ksize: int, sigma: float, device, dtype):
    ax = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1)/2.0 # symm kernel centered at middle
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()

    return kernel # (ksize, ksize)

class EventCountHistogramLayer(nn.Module):
    """
    Phase-invariant event representation:
      - 1 ms slice -> (H,W) count image per polarity
      - output: (B,2,H,W)
    """
    def __init__(self, H: int, W: int, smoothing: str = "avg", ksize: int = 3, 
                 sigma: float = 1.0):
        super().__init__()
        self.H = int(H)
        self.W = int(W)

        smoothing = smoothing.lower().strip()
        assert smoothing in ("none", "avg", "gauss"), "smoothing must be one of: none, avg, gauss"
        self.smoothing = smoothing
        self.ksize = int(ksize)

        if self.smoothing == "gauss":
            # register a placeholder buffer; real kernel built on first forward to match device/dtype
            self.register_buffer("_gauss_kernel", torch.empty(0), persistent=False)
            self.sigma = float(sigma)

    def _apply_smoothing(self, vox: torch.Tensor) -> torch.Tensor:
        # vox: (B,2,H,W)
        if self.smoothing == "none":
            return vox
        if self.smoothing == "avg":
            k = self.ksize
            pad = k // 2
            return F.avg_pool2d(vox, kernel_size=k, stride=1, padding=pad)
        
        # gaussian blur (depthwise conv)
        k = self.ksize
        pad = k // 2
        #check whether gaussian kernel was built/initted 
        if self._gauss_kernel.numel() == 0 or self._gauss_kernel.device != vox.device or self._gauss_kernel.dtype != vox.dtype:
            ker2d = _gaussian_kernel2d(k, self.sigma, vox.device, vox.dtype) # (k,k)
            # depthwise: (out_ch=2, in_ch=1, k, k) with groups=2
            ker = ker2d.view(1, 1, k, k).repeat(2, 1, 1, 1)
            self._gauss_kernel = ker
        return F.conv2d(vox, self._gauss_kernel, padding=pad,
                        groups=2) #how many input channels connected to output channels
    
    def select_middle_component(self, t_norm, max_components=3, min_events=8, middle_band=(0.15, 0.85),
                                center=0.5, post_thresh=0.7, random_state=0):
        """
        t_norm: (N,) timestamps normalized to [0,1] for one polarity
        returns:
            keep_mask_local: (N,) boolean mask of kept events
            info: dict
        """
        N = len(t_norm)
        if N == 0:
            return np.zeros(0, dtype=bool), {"n_components": 0}

        t_norm = np.asarray(t_norm, dtype=np.float32).reshape(-1, 1)

        # Fallback for very sparse cases
        if N < min_events:
            keep = ((t_norm[:, 0] >= middle_band[0]) & (t_norm[:, 0] <= middle_band[1]))
            if keep.sum() == 0:
                keep[:] = True
            return keep, {"n_components": 1, "fallback": True}
        
        n_unique = len(np.unique(t_norm))
        max_k = min(max_components, N, n_unique)

        # Fit GMM with K=1..min(max_components, N)
        best_gmm = None
        best_bic = np.inf
        best_k = None

        for k in range(1, max_k + 1):
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="full",
                reg_covar=1e-4,
                random_state=random_state,
                n_init=5
            )
            gmm.fit(t_norm)
            bic = gmm.bic(t_norm)
            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm
                best_k = k

        gmm = best_gmm
        means = gmm.means_[:, 0]
        covs = gmm.covariances_.reshape(-1)
        weights = gmm.weights_

        # Prefer components whose mean lies in the middle part of the interval
        candidates = np.where((means >= middle_band[0]) & (means <= middle_band[1]))[0]
        if len(candidates) == 0:
            candidates = np.arange(len(means))

        # Choose the component closest to slice center
        j = candidates[np.argmin(np.abs(means[candidates] - center))]

        # Posterior-based keep mask
        post = gmm.predict_proba(t_norm)[:, j] # (N,)
        keep = post >= post_thresh

        # Optional extra tightening by component spread, not too far
        sigma = np.sqrt(max(covs[j], 1e-6))
        keep &= (np.abs(t_norm[:, 0] - means[j]) <= 2.5 * sigma) 

        # Fallback if too strict
        if keep.sum() == 0:
            keep = post == post.max()

        info = {
            "n_components": best_k,
            "chosen_component": int(j),
            "mean": float(means[j]),
            "sigma": float(sigma),
            "weight": float(weights[j]),
            "bic": float(best_bic),
        }
        return keep, info


    def filter_main_pwm_clusters(self, x, y, t_in, p, window_us=1000):
        """
        Keep only the main positive and negative clusters in a 1ms slice.
        Inputs:
            x, y, t_us, p: numpy arrays of same length
        Returns:
            x_f, y_f, t_f, p_f, keep_mask, debug_info
        """
        if len(t_in) == 0:
            keep = np.zeros(0, dtype=bool)
            return x, y, t_in, p, keep, {}

        x = np.asarray(x)
        y = np.asarray(y)
        p = np.asarray(p)
        t_in = np.asarray(t_in)

        # If timestamps already look normalized, keep them as-is.
        # Otherwise convert from microseconds to [0,1] inside the slice.
        if np.max(t_in) <= 1.5:
            t_norm = t_in.astype(np.float32)
        else:
            t0 = np.min(t_in)
            t_rel = t_in - t0
            t_norm = np.clip(t_rel.astype(np.float32) / float(window_us), 0.0, 1.0)

        pos_mask = p > 0
        neg_mask = p < 0

        keep = np.zeros(len(t_in), dtype=bool)
        debug = {}

        # Positive cluster
        keep_pos_local, info_pos = self.select_middle_component(t_norm[pos_mask])
        keep[pos_mask] = keep_pos_local
        debug["pos"] = info_pos

        # Negative cluster
        keep_neg_local, info_neg = self.select_middle_component(t_norm[neg_mask])
        keep[neg_mask] = keep_neg_local
        debug["neg"] = info_neg

        return x[keep], y[keep], t_in[keep], p[keep], keep, debug
    
        
    
    def forward(self, events5: torch.Tensor) -> torch.Tensor:
        """
        events5: (N,5) float tensor [x,y,t,p,b]
        returns: (B,2,H,W) float32 counts (optionally smoothed)
        """
        # keep histogram in float32 even under AMP
        device_type = events5.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            events5 = events5.to(dtype=torch.float32)

            if events5.numel() == 0:
                return torch.zeros((0, 2, self.H, self.W), device=events5.device, dtype=torch.float32)

            x, y, _t, p, b = events5.t() # t is unused now (phase-invariant)
            # infer B robustly
            B = int(b.max().item()) + 1

            # ignore dummy / invalid coords
            valid = (x >= 0) & (x < self.W) & (y >= 0) & (y < self.H)

            if p.min().item() >= 0:
                p01 = p
            else:
                p01 = (p + 1.0) * 0.5

            x = x[valid].long()
            y = y[valid].long()
            p01 = p01[valid].long().clamp(0, 1)
            b = b[valid].long()

            vox = torch.zeros((B, 2, self.H, self.W), device=events5.device, dtype=torch.float32)

            if x.numel() == 0:
                return self._apply_smoothing(vox)
            
            idx = x + self.W * y + (self.W * self.H) * p01 + (self.W * self.H * 2) * b
            vals = torch.ones_like(idx, dtype=torch.float32)
            

            idx = x + self.W * y + (self.W * self.H) * p01 + (self.W * self.H * 2) * b
            vals = torch.ones_like(idx, dtype=torch.float32)

            vox_flat = vox.view(-1)
            vox_flat.index_add_(0, idx, vals)
            vox = vox_flat.view(B, 2, self.H, self.W)

            return self._apply_smoothing(vox)


class EventVoxelGridLayer(nn.Module):
    """
    for 3D CNN only
    Hard-binned event voxel grid.
    Input:
        events5: (N,5) = [x, y, t_norm, p, b]
            t_norm in [0,1]
            p in {-1,+1} or {0,1}
    Output:
        vox: (B, 2, L, H, W)
    """
    def __init__(self, L: int, H: int, W: int):
        super().__init__()
        self.L = int(L)
        self.H = int(H)
        self.W = int(W)

    
    def forward(self, events5: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=events5.device.type, enabled=False):
            events5 = events5.to(dtype=torch.float32)

            if events5.numel() == 0:
                return torch.zeros((0, 2, self.L, self.H, self.W),
                                   device=events5.device, dtype=torch.float32)

            x, y, t, p, b = events5.t()
            B = int(b.max().item()) + 1

            valid = (x >= 0) & (x < self.W) & (y >= 0) & (y < self.H)
            if valid.sum() == 0:
                return torch.zeros((B, 2, self.L, self.H, self.W),
                                   device=events5.device, dtype=torch.float32)

            x = x[valid].long()
            y = y[valid].long()
            t = t[valid]
            p = p[valid]
            b = b[valid].long()

            # polarity -> {0,1}
            if p.min().item() >= 0:
                p01 = p.long().clamp(0, 1)
            else:
                p01 = ((p + 1.0) * 0.5).long().clamp(0, 1)

            # hard time binning
            # if t == 1.0, map it to the last bin
            tbin = torch.floor(t * self.L).long().clamp(0, self.L - 1)

            vox = torch.zeros((B, 2, self.L, self.H, self.W),
                              device=events5.device, dtype=torch.float32)

            idx = (
                x
                + self.W * y
                + self.W * self.H * tbin
                + self.W * self.H * self.L * p01
                + self.W * self.H * self.L * 2 * b
            )

            vals = torch.ones_like(idx, dtype=torch.float32)
            vox_flat = vox.view(-1)
            vox_flat.index_add_(0, idx, vals)
            vox = vox_flat.view(B, 2, self.L, self.H, self.W)

            # # normalize each (batch, polarity, time_bin) slice to a
            # # spatial distribution: divide by total events in that slice
            # bin_sum = vox.sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)
            # vox = vox / bin_sum

            return vox



class EventVoxelGridLayerCollapsed(nn.Module):
    """
    for 3D CNN only
    Hard-binned event voxel grid WITHOUT polarity distinction.

    Input:
        events5: (N,5) = [x, y, t_norm, p, b]
            t_norm in [0,1]
            p is ignored
    Output:
        vox: (B, 1, L, H, W)
    """
    def __init__(self, L: int, H: int, W: int):
        super().__init__()
        self.L = int(L)
        self.H = int(H)
        self.W = int(W)

    def forward(self, events5: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=events5.device.type, enabled=False):
            events5 = events5.to(dtype=torch.float32)

            if events5.numel() == 0:
                return torch.zeros((0, 1, self.L, self.H, self.W),
                                   device=events5.device, dtype=torch.float32)

            x, y, t, _p, b = events5.t()
            B = int(b.max().item()) + 1

            valid = (x >= 0) & (x < self.W) & (y >= 0) & (y < self.H)
            if valid.sum() == 0:
                return torch.zeros((B, 1, self.L, self.H, self.W),
                                   device=events5.device, dtype=torch.float32)

            x = x[valid].long()
            y = y[valid].long()
            t = t[valid]
            b = b[valid].long()

            # hard time binning
            tbin = torch.floor(t * self.L).long().clamp(0, self.L - 1)

            vox = torch.zeros((B, 1, self.L, self.H, self.W),
                              device=events5.device, dtype=torch.float32)

            # layout: [b, 0, t, y, x]
            idx = (
                x
                + self.W * y
                + self.W * self.H * tbin
                + self.W * self.H * self.L * b
            )

            vals = torch.ones_like(idx, dtype=torch.float32)
            vox_flat = vox.view(-1)
            vox_flat.index_add_(0, idx, vals)

            return vox_flat.view(B, 1, self.L, self.H, self.W)

class EventVoxelGridLayer3D(nn.Module):
    """
    for ConvRNN
    Hard-binned event voxel grid for one 1 ms slice.

    Input:
        events5: (N,5) = [x, y, t_norm, p, b]
    Output:
        if collapse_polarity:
            vox: (B, 1, L, H, W)
        else:
            vox: (B, 2, L, H, W)
    """
    def __init__(self, L: int, H: int, W: int, collapse_polarity: bool = True):
        super().__init__()
        self.L = int(L)
        self.H = int(H)
        self.W = int(W)
        self.collapse_polarity = bool(collapse_polarity)

    def forward(self, events5: torch.Tensor, num_batch=None) -> torch.Tensor:
        with torch.amp.autocast(device_type=events5.device.type, enabled=False):
            events5 = events5.to(dtype=torch.float32)

            if events5.numel() == 0:
                C = 1 if self.collapse_polarity else 2
                B0 = int(num_batch) if num_batch is not None else 0
                return torch.zeros((B0, C, self.L, self.H, self.W),
                                   device=events5.device, dtype=torch.float32)

            x, y, t, p, b = events5.t()
            # When the caller knows the batch size (e.g. streaming
            # forward_step, where B == number of ROIs), pass it as
            # `num_batch` so we skip int(b.max().item()): that scalar pull
            # forces a CUDA device->host sync and a torch.compile graph
            # break on every call. Default None keeps the original
            # data-derived behaviour for forward()/training (bit-identical).
            if num_batch is not None:
                B = int(num_batch)
            else:
                B = int(b.max().item()) + 1

            valid = (x >= 0) & (x < self.W) & (y >= 0) & (y < self.H)
            if valid.sum() == 0:
                C = 1 if self.collapse_polarity else 2
                return torch.zeros((B, C, self.L, self.H, self.W),
                                   device=events5.device, dtype=torch.float32)

            x = x[valid].long()
            y = y[valid].long()
            t = t[valid]
            p = p[valid]
            b = b[valid].long()

            tbin = torch.floor(t * self.L).long().clamp(0, self.L - 1)

            if self.collapse_polarity:
                vox = torch.zeros((B, 1, self.L, self.H, self.W),
                                  device=events5.device, dtype=torch.float32)

                idx = (
                    x
                    + self.W * y
                    + self.W * self.H * tbin
                    + self.W * self.H * self.L * b
                )

                vals = torch.ones_like(idx, dtype=torch.float32)
                vox_flat = vox.view(-1)
                vox_flat.index_add_(0, idx, vals)
                return vox_flat.view(B, 1, self.L, self.H, self.W)

            else:
                # polarity -> {0,1}
                if p.min().item() >= 0:
                    p01 = p.long().clamp(0, 1)
                else:
                    p01 = ((p + 1.0) * 0.5).long().clamp(0, 1)

                vox = torch.zeros((B, 2, self.L, self.H, self.W),
                                  device=events5.device, dtype=torch.float32)

                idx = (
                    x
                    + self.W * y
                    + self.W * self.H * tbin
                    + self.W * self.H * self.L * p01
                    + self.W * self.H * self.L * 2 * b
                )

                vals = torch.ones_like(idx, dtype=torch.float32)
                vox_flat = vox.view(-1)
                vox_flat.index_add_(0, idx, vals)
                return vox_flat.view(B, 2, self.L, self.H, self.W)


class Regressor(nn.Module):
    def __init__(self, 
                 voxel_dimension=(11, 20, 20),
                 crop_dimension = (224, 224), # resize target for resnet
                 mlp_layers=[1,30,30,1],
                 activation=nn.LeakyReLU(negative_slope=0.1),
                 output_len = 2, # 1 by 2, depth and vel
                 pretrained=True,
                 return_vox = False, # useful for debugging
                 ):

        super().__init__()
        self.quantization_layer = QuantizationLayer(voxel_dimension, mlp_layers, activation)
        self.crop_dimension = crop_dimension
        self.return_vox = return_vox
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.regressor = resnet18(weights=weights)
        self.output_len = output_len

        input_channels = 2*voxel_dimension[0]
        self.regressor.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.regressor.fc = nn.Linear(self.regressor.fc.in_features, self.output_len)

    @staticmethod
    def _center_crop_square(x: torch.Tensor) -> torch.Tensor:
        """Center-crop to square (optional, but matches many vision pipelines)."""
        B, C, H, W = x.shape
        if H == W:
            return x
        if H > W:
            top = (H - W) // 2
            return x[:, :, top: top + W, :]
        else:
            left = (W - H) // 2
            return x[:, :, :, left:left + H]

    def forward(self, events_xyptb: torch.Tensor):
        """
        events_xyptb: (N,5) [x,y,t,p,b] float tensor
        returns:
          pred: (B,2)
          (optional) vox: (B,2C,H,W) before resize
        """
        vox = self.quantization_layer.forward(events_xyptb) # (B, 2C, H, W)
        # If ROI is small (20x20), upsample so ResNet has spatial support
        vox_sq = self._center_crop_square(vox)
        vox_in = F.interpolate(vox_sq, size=self.crop_dimension)
        pred = self.regressor.forward(vox_in)

        if self.return_vox:
            return pred, vox
        
        return pred

class Regressor_hist(nn.Module):
    def __init__(self, 
                 H=20, W = 20,
                 smoothing="avg", ksize=3, sigma=1.0,
                 output_len = 1, # 1 by 2, depth and vel
                 pretrained=True,
                 resize_to=(64,64),
                 return_vox=False,
                 ):

        super().__init__()
        self.hist = EventCountHistogramLayer(H, W, smoothing=smoothing, ksize=ksize, sigma=sigma)
        self.resize_to = resize_to
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.regressor = resnet18(weights=weights)
        self.return_vox = return_vox

        self.regressor.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False) # 2 channels: 0 and 1
        self.regressor.fc = nn.Linear(self.regressor.fc.in_features, output_len)

    def forward(self, events_xyptb: torch.Tensor):
        """
        events_xyptb: (N,5) [x,y,t,p,b] float tensor

        vox: (B,2,H,W)
        returns:
          pred: (B,2) or (B,1) dep on whether pred vel
        """
        vox = self.hist(events_xyptb)
        # per-sample normalization: scale counts to [0, 1]
        vox_max = vox.flatten(1).max(dim=1).values  # (B,)
        vox_max = vox_max.clamp(min=1.0).view(-1, 1, 1, 1)
        vox = vox / vox_max
        # If ROI is small (20x20), upsample so ResNet has spatial support
        if self.resize_to is not None:
            vox_in = F.interpolate(vox, size=self.resize_to)
        pred = self.regressor.forward(vox_in)

        if self.return_vox:
            return pred, vox
        
        return pred
    

def _choose_gn_groups(num_channels: int) -> int:
    """
    Pick a valid GroupNorm group count.
    """
    for g in (8, 4, 2, 1):
        if num_channels % g == 0:
            return g
    return 1


class DepthRegressor3DCNN(nn.Module):
    """
    Direct depth regression from event voxel grid.
    Input voxel shape: (B, 2, L, H, W)
    Output: (B, 1)
    """
    def __init__(self, L=20, H=20, W=20, output_len=1, return_vox=False):
        super().__init__()
        self.voxelizer = EventVoxelGridLayer(L=L, H=H, W=W)
        # self.voxelizer = EventVoxelGridLayerCollapsed(L=L, H=H, W=W)
        self.return_vox = return_vox

        self.encoder = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=3, padding=1),
            # nn.BatchNorm3d(16),
            nn.GroupNorm(_choose_gn_groups(16), 16),
            nn.ReLU(inplace=True),

            # downsample spatially first, keep time intact
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),

            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            # nn.BatchNorm3d(32),
            nn.GroupNorm(_choose_gn_groups(32),32),
            nn.ReLU(inplace=True),

            # now compress time a bit too
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            # nn.BatchNorm3d(64),
            nn.GroupNorm(_choose_gn_groups(64), 64),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool3d((1, 1, 1))
        )

        self.head = nn.Sequential(
            # nn.Flatten(),
            # nn.Linear(64, 32),
            nn.Linear(64 + 3, 32),
            # nn.Linear(64 + 1, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(32, output_len)
        )

    @staticmethod
    def _global_count_feature(vox: torch.Tensor) -> torch.Tensor:
        """
        vox: (B,2,L,H,W), raw counts before log1p
        returns: (B,3) = [log1p(total), log1p(neg), log1p(pos)]
        """
        count_all = vox.sum(dim=(1, 2, 3, 4), keepdim=False).unsqueeze(1)   # (B,1)
        count_neg = vox[:, 0].sum(dim=(1, 2, 3), keepdim=False).unsqueeze(1) # (B,1)
        count_pos = vox[:, 1].sum(dim=(1, 2, 3), keepdim=False).unsqueeze(1) # (B,1)

        g = torch.cat([
            torch.log1p(count_all),
            torch.log1p(count_neg),
            torch.log1p(count_pos)
        ], dim=1)   # (B,3)

        # g = torch.log1p(count_all)

        return g

    def forward(self, events_xyptb: torch.Tensor):
        vox = self.voxelizer(events_xyptb)   # (B,2,L,H,W)
        g = self._global_count_feature(vox)     # (B,1)

        vox_in = torch.log1p(vox) # compressed counts
        z = self.encoder(vox_in).flatten(1) # (B, 64)

        feat = torch.cat([z, g], dim=1)         # (B,67)
        pred = self.head(feat)                  # (B,1)

        if self.return_vox:
            return pred, vox
        return pred
    

class VelocityRegressor3DCNNWindow(nn.Module):
    """
    Input:
        events5 -> voxelized to (B, 2, T*L_per_ms, H, W)
    Output:
        velocity (B,1)
    """
    def __init__(self, T=5, L_per_ms=20, H=20, W=20, output_len=1, return_vox=False):
        super().__init__()
        self.T = int(T)
        self.L_per_ms = int(L_per_ms)
        self.L_total = self.T * self.L_per_ms
        self.return_vox = return_vox

        self.voxelizer = EventVoxelGridLayer(L=self.L_total, H=H, W=W)
        # self.voxelizer = EventVoxelGridLayerCollapsed(L=self.L_total, H=H, W=W)

        self.encoder = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=(5, 3, 3), padding=(2, 1, 1)),
            # nn.BatchNorm3d(16),
            nn.GroupNorm(_choose_gn_groups(16), 16),
            nn.ReLU(inplace=True),

            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),

            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            # nn.BatchNorm3d(32),
            nn.GroupNorm(_choose_gn_groups(32), 32),
            nn.ReLU(inplace=True),

            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            # nn.BatchNorm3d(64),
            nn.GroupNorm(_choose_gn_groups(64), 64),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool3d((1, 1, 1))
        )


        self.head = nn.Sequential(
            # nn.Flatten(),
            # nn.Linear(64, 32),
            nn.Linear(64 + 3, 32),
            # nn.Linear(64 + 1, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(32, output_len)
        )

    @staticmethod
    def _global_count_feature(vox: torch.Tensor) -> torch.Tensor:
        """
        vox: (B,2,L_total,H,W), raw counts over the whole 5 ms window
        returns: (B,3)
        """
        count_all = vox.sum(dim=(1, 2, 3, 4), keepdim=False).unsqueeze(1)
        count_neg = vox[:, 0].sum(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
        count_pos = vox[:, 1].sum(dim=(1, 2, 3), keepdim=False).unsqueeze(1)

        g = torch.cat([
            torch.log1p(count_all),
            torch.log1p(count_neg),
            torch.log1p(count_pos)
        ], dim=1)
        # g = torch.log1p(count_all)

        return g

    def forward(self, events_xyptb: torch.Tensor):
        vox = self.voxelizer(events_xyptb)   # (B,2,L_total,H,W), raw counts
        g = self._global_count_feature(vox)

        vox_in = torch.log1p(vox)
        z = self.encoder(vox_in).flatten(1) # (B, 64)

        feat = torch.cat([z, g], dim=1) # (B, 67)
        pred = self.head(feat)  # (B,1)

        if self.return_vox:
            return pred, vox
        return pred


class JointDepthVelocity3DCNNWindow(nn.Module):
    """
    Variant A:
        shared 3D encoder
        depth-history head: predicts T depths
        velocity head conditioned on:
            - shared latent z
            - depth feature u_d
            - predicted depth history d_hat_seq

    Input:
        events5 -> voxelized to (B, 2, T*L_per_ms, H, W)
    Output:
        depth_seq: (B, T)
        vel: (B, 1)
    """
    def __init__(self, T=5, L_per_ms=20, H=20, W=20, return_vox=False):
        super().__init__()
        self.T = int(T)
        self.L_per_ms = int(L_per_ms)
        self.L_total = self.T * self.L_per_ms
        self.return_vox = return_vox

        self.voxelizer = EventVoxelGridLayer(L=self.L_total, H=H, W=W)
        # self.voxelizer = EventVoxelGridLayerCollapsed(L=self.L_total, H=H, W=W)

        # shared encoder
        self.encoder = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=(5, 3, 3), padding=(2, 1, 1)),
            # nn.BatchNorm3d(16),
            nn.GroupNorm(_choose_gn_groups(16), 16),
            nn.ReLU(inplace=True),

            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),

            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            # nn.BatchNorm3d(32),
            nn.GroupNorm(_choose_gn_groups(32), 32),
            nn.ReLU(inplace=True),

            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            # nn.BatchNorm3d(64),
            nn.GroupNorm(_choose_gn_groups(64), 64),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool3d((1, 1, 1))
        )

        # depth branch
        self.depth_feat_head = nn.Sequential(
            # nn.Linear(64, 32),
            nn.Linear(64 + 3, 32),
            # nn.Linear(64 + 1, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1)
        )
        self.depth_out = nn.Linear(32, self.T)  # output full depth history

        # velocity branch conditioned on predicted depths
        self.vel_head = nn.Sequential(
            # nn.Linear(64 + 32 + self.T, 64),
            nn.Linear(64 + 32 + self.T + 3, 64),
            # nn.Linear(64 + 32 + self.T + 1, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(64, 1)
        )

    @staticmethod
    def _global_count_feature(vox: torch.Tensor) -> torch.Tensor:
        """
        vox: (B,2,L_total,H,W), raw counts over full 5 ms window
        returns: (B,3)
        """
        count_all = vox.sum(dim=(1, 2, 3, 4), keepdim=False).unsqueeze(1)
        count_neg = vox[:, 0].sum(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
        count_pos = vox[:, 1].sum(dim=(1, 2, 3), keepdim=False).unsqueeze(1)

        g = torch.cat([
            torch.log1p(count_all),
            torch.log1p(count_neg),
            torch.log1p(count_pos)
        ], dim=1)
        # g = torch.log1p(count_all)

        return g
    
    def forward(self, events_xyptb: torch.Tensor):
        vox = self.voxelizer(events_xyptb)   # (B,2,L_total,H,W), raw counts
        g = self._global_count_feature(vox)

        vox_in = torch.log1p(vox)
        z = self.encoder(vox_in).flatten(1)     # (B,64)

        depth_in = torch.cat([z, g], dim=1) # (B, 65)
        u_d = self.depth_feat_head(depth_in)        # (B,32)
        d_hat_seq = self.depth_out(u_d)      # (B,T)

        vel_in = torch.cat([z, u_d, d_hat_seq, g], dim=1)  # (B,64+32+T+3)
        v_hat = self.vel_head(vel_in)        # (B,1)

        if self.return_vox:
            return d_hat_seq, v_hat, vox
        return d_hat_seq, v_hat



class Small3DStem(nn.Module):
    """
    turning 3D voxel into 2D feature map
    Per-slice spatiotemporal stem:
        (B,C,L,H,W) -> (B,C2,H/2,W/2)
    """
    def __init__(self, in_channels=1, out_channels=32):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, 16, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.gn1 = nn.GroupNorm(_choose_gn_groups(16), 16)
        self.conv2 = nn.Conv3d(16, out_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.gn2 = nn.GroupNorm(_choose_gn_groups(out_channels), out_channels)

    def forward(self, x):
        # x: (B,C,L,H,W)
        x = F.relu(self.gn1(self.conv1(x)), inplace=True)
        x = F.max_pool3d(x, kernel_size=(1, 2, 2), stride=(1, 2, 2))   # keep temporal bins, shrink spatial
        x = F.relu(self.gn2(self.conv2(x)), inplace=True)
        x = F.adaptive_avg_pool3d(x, (1, x.shape[-2], x.shape[-1]))     # collapse temporal dim -> 1
        x = x.squeeze(2)                                                 # (B,C2,H/2,W/2)
        return x

class RecurrentEncoderLayerGN(nn.Module):
    """
    Same idea as RecurrentConvLayer in your uploaded code, but with GroupNorm.
    conv(stride=2) -> recurrent block
    """
    def __init__(self, in_channels, out_channels, recurrent_block_type='convlstm',
                 kernel_size=3, stride=2, padding=1):
        super().__init__()
        assert recurrent_block_type in ['convlstm', 'convgru']
        self.recurrent_block_type = recurrent_block_type

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        self.gn = nn.GroupNorm(_choose_gn_groups(out_channels), out_channels)

        if recurrent_block_type == 'convlstm':
            self.recurrent_block = ConvLSTM(input_size=out_channels, hidden_size=out_channels, kernel_size=3)
        else:
            self.recurrent_block = ConvGRU(input_size=out_channels, hidden_size=out_channels, kernel_size=3)

    def forward(self, x, prev_state):
        x = F.relu(self.gn(self.conv(x)), inplace=True)
        state = self.recurrent_block(x, prev_state)
        x = state[0] if self.recurrent_block_type == 'convlstm' else state
        return x, state
    
class RecurrentDepthVelocityNet(nn.Module):
    """
    Input:
        seq_events5: list length T, each (N_t,5) [x,y,t,p,b] for one 1 ms slice
    Output:
        d_hat_seq: (B,T)
        v_hat:     (B,1)

    Structure:
        one 1 ms slice -> voxel -> small 3D stem -> 2D recurrent encoder
        depth head at every step
        velocity head at final step, conditioned on predicted depth history
    """

    def __init__(
        self,
        T=5,
        L_per_slice=10,
        H=20,
        W=20,
        collapse_polarity=True,
        recurrent_block_type='convlstm',
        stem_out_channels=32,
        base_num_channels=32,
        num_encoders=2,
        num_residual_blocks=1,
        return_vox=False,
        count_ref=175.0,
        eps_count=1.0,
    ):
        super().__init__()
        self.T = int(T)
        self.L_per_slice = int(L_per_slice)
        self.H = int(H)
        self.W = int(W)
        self.collapse_polarity = bool(collapse_polarity)
        self.return_vox = return_vox
        self.register_buffer("count_ref", torch.tensor(float(count_ref), dtype=torch.float32))
        self.eps_count = float(eps_count)           

        in_channels = 1 if collapse_polarity else 2
        self.voxelizer = EventVoxelGridLayer3D(
            L=self.L_per_slice, H=self.H, W=self.W,
            collapse_polarity=self.collapse_polarity
        )

        self.stem = Small3DStem(in_channels=in_channels, out_channels=stem_out_channels)

        # 2D head before recurrent encoder
        self.head2d = nn.Sequential(
            nn.Conv2d(stem_out_channels, base_num_channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(_choose_gn_groups(base_num_channels), base_num_channels),
            nn.ReLU(inplace=True)
        )

        # recurrent encoder pyramid
        enc_in = [base_num_channels]
        enc_out = []
        for i in range(num_encoders):
            out_ch = base_num_channels * (2 ** (i + 1))
            enc_out.append(out_ch)
            if i < num_encoders - 1:
                enc_in.append(out_ch)


        self.encoders = nn.ModuleList([
            RecurrentEncoderLayerGN(
                in_channels=inp,
                out_channels=outp,
                recurrent_block_type=recurrent_block_type,
                kernel_size=3,
                stride=2,
                padding=1
            )
            for inp, outp in zip(enc_in, enc_out)
        ])

        max_ch = enc_out[-1]

        self.resblocks = nn.ModuleList([
            ResidualBlock(max_ch, max_ch, norm=None)
            for _ in range(num_residual_blocks)
        ])


        # depth head:
        # z_t (max_ch) + g_t (1 scalar count feature)
        self.depth_head = nn.Sequential(
            nn.Linear(max_ch + 1, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(64, 1)
        )

        # velocity head:
        # z_last + depth_seq + depth_diffs + g_window
        vel_in_dim = max_ch + self.T + (self.T - 1) + 1
        self.vel_head = nn.Sequential(
            nn.Linear(vel_in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(64, 1)
        )

    @staticmethod
    def _count_feature_from_vox(vox_t: torch.Tensor) -> torch.Tensor:
        """
        vox_t: (B,C,L,H,W)
        returns: (B,1) = log1p(total_count_at_this_step)
        """
        count_t = vox_t.sum(dim=(1, 2, 3, 4), keepdim=False).unsqueeze(1)
        return torch.log1p(count_t)
    
    def _prepare_count0(self, count0, B, device):
        """
        count0: (B,1), scalar idle count per sample.
        If None, use count_ref as fallback.
        """
        if count0 is None:
            count0 = torch.full(
                (B, 1),
                float(self.count_ref.detach().cpu().item()),
                device=device,
                dtype=torch.float32
            )
        else:
            count0 = count0.to(device=device, dtype=torch.float32).view(B, 1)

        return count0

    def _baseline_relative_voxel_and_count_feature(self, vox_t, count0):
        """
        Option B normalization.

        vox_t:  (B,C,L,H,W), raw event-count voxel
        count0: (B,1), idle baseline count per 1ms slice

        returns:
            vox_cal: calibrated voxel
            g_t:     relative count feature, shape (B,1)
            count_t: raw total count, shape (B,1)
        """
        B = vox_t.shape[0]

        count_t = vox_t.sum(dim=(1, 2, 3, 4), keepdim=False).view(B, 1)

        scale = self.count_ref / (count0 + self.eps_count)          # (B,1)
        scale_vox = scale.view(B, 1, 1, 1, 1)

        vox_cal = vox_t * scale_vox

        g_t = torch.log((count_t + self.eps_count) / (count0 + self.eps_count))

        return vox_cal, g_t, count_t

    def init_stream_state(self, B, device=None):
        """
        State container for one-slice-at-a-time streaming inference (mirrors
        RecurrentDepthVelocityNetFromDepth.init_stream_state).

        The recurrent encoder state is persistent; depth/count histories are
        fixed-size (B,T) ring buffers in chronological order (oldest in column 0,
        newest in column T-1). Each step shifts left and appends the new value,
        keeping the windows fed to the velocity head the same length/order as the
        windowed forward pass while staying shape-stable for torch.compile.
        """
        B = int(B)
        if device is not None:
            d_buf = torch.zeros(B, self.T, device=device)
            count_buf = torch.zeros(B, self.T, device=device)
        else:
            d_buf = None
            count_buf = None
        return {
            "B": B,
            "device": device,
            "prev_states": [None] * len(self.encoders),
            "d_buf": d_buf,
            "count_buf": count_buf,
            "steps": 0,
        }

    @staticmethod
    def _detach_recurrent_state(state):
        if state is None:
            return None
        if isinstance(state, tuple):
            return tuple(s.detach() for s in state)
        return state.detach()

    def forward_step(self, events5_t, count0=None, stream_state=None):
        """
        Fast streaming path for one 1 ms slice (mirrors the FromDepth model's
        forward_step, but with this model's full-T velocity-head input and no SG
        baseline / motion gate).

        events5_t: (N,5) [x,y,t,p,b] for the current slice.
        count0:    (B,1) idle count baseline, same meaning as forward().
        """
        # Batch size is known here (== number of ROIs): take it from the
        # persistent stream_state, else count0's leading dim, to avoid the
        # int(b.max().item()) device sync / graph break in the voxelizer.
        num_batch = None
        if stream_state is not None and stream_state.get("B") is not None:
            num_batch = int(stream_state["B"])
        elif isinstance(count0, torch.Tensor) and count0.dim() >= 1 and count0.shape[0] > 0:
            num_batch = int(count0.shape[0])
        vox_t = self.voxelizer(events5_t, num_batch=num_batch)
        B = vox_t.shape[0]
        device = vox_t.device

        if stream_state is None:
            stream_state = self.init_stream_state(B, device=device)
        elif int(stream_state.get("B", B)) != int(B):
            raise ValueError(f"Streaming batch size changed from {stream_state.get('B')} to {B}.")

        if stream_state.get("d_buf") is None:
            stream_state["d_buf"] = torch.zeros(B, self.T, device=device)
            stream_state["count_buf"] = torch.zeros(B, self.T, device=device)

        count0 = self._prepare_count0(count0, B, device)
        vox_cal, g_t, count_t = self._baseline_relative_voxel_and_count_feature(
            vox_t, count0
        )

        x = torch.log1p(vox_cal)
        x = self.stem(x)
        x = self.head2d(x)

        prev_states = stream_state["prev_states"]
        for i, enc in enumerate(self.encoders):
            x, prev_states[i] = enc(x, prev_states[i])
            prev_states[i] = self._detach_recurrent_state(prev_states[i])

        for rb in self.resblocks:
            x = rb(x)

        z_t = F.adaptive_avg_pool2d(x, 1).flatten(1)
        d_in = torch.cat([z_t, g_t], dim=1)
        d_t = self.depth_head(d_in)

        # Shift-left and append the new (B,1) values; keep buffers (B,T) in
        # chronological order (newest in the last column).
        stream_state["d_buf"] = torch.cat(
            [stream_state["d_buf"][:, 1:], d_t.detach()], dim=1
        )
        stream_state["count_buf"] = torch.cat(
            [stream_state["count_buf"][:, 1:], count_t.detach()], dim=1
        )
        steps = int(stream_state.get("steps", 0)) + 1
        stream_state["steps"] = steps

        if steps < self.T:
            return {
                "ready": False,
                "warmup_remaining": self.T - steps,
                "depth_norm": d_t,
                "velocity_norm": None,
                "count_t": count_t,
                "stream_state": stream_state,
            }

        # Velocity head over the full T window (matches forward()):
        # [z_last, d_hat_seq(B,T), d_diff(B,T-1), g_window(B,1)].
        d_hat_seq = stream_state["d_buf"]
        d_diff = d_hat_seq[:, 1:] - d_hat_seq[:, :-1]
        count_window = stream_state["count_buf"].sum(dim=1, keepdim=True)
        g_window = torch.log(
            (count_window + self.eps_count)
            / (self.T * count0 + self.eps_count)
        )
        v_in = torch.cat([z_t, d_hat_seq, d_diff, g_window], dim=1)
        v_hat = self.vel_head(v_in)

        return {
            "ready": True,
            "warmup_remaining": 0,
            "depth_norm": d_t,
            "velocity_norm": v_hat,
            "count_t": count_t,
            "stream_state": stream_state,
        }

    def forward(self, seq_events5, count0=None):
        """
        seq_events5: Python list of length T
                     each element is (N_t,5) [x,y,t,p,b]

        returns:
            d_hat_seq: (B,T)
            v_hat: (B,1)
            optionally raw vox list if return_vox=True
        """
        assert isinstance(seq_events5, (list, tuple))
        assert len(seq_events5) == self.T

        prev_states = [None] * len(self.encoders)
        d_preds = []
        z_hist = []
        g_hist = []
        vox_hist = []
        count_hist = []
        device = seq_events5[0].device

        for t in range(self.T):
            events5_t = seq_events5[t]
            vox_t = self.voxelizer(events5_t)       # (B,C,L,H,W), raw counts
            # g_t = self._count_feature_from_vox(vox_t)  # (B,1) , for absolute count feature 

            # x = torch.log1p(vox_t)

            # for relative normalized count feature
            B = vox_t.shape[0] 
            if t == 0:
                count0 = self._prepare_count0(count0, B, vox_t.device)

            vox_cal, g_t, count_t = self._baseline_relative_voxel_and_count_feature(
                vox_t, count0
            )

            x = torch.log1p(vox_cal)
            # x = torch.log1p(vox_t)
            x = self.stem(x)                        # (B,stem_out,H',W')
            x = self.head2d(x)                      # (B,base,H',W')

            for i, enc in enumerate(self.encoders):
                x, prev_states[i] = enc(x, prev_states[i])

            for rb in self.resblocks:
                x = rb(x)

            z_t = F.adaptive_avg_pool2d(x, 1).flatten(1)   # (B,max_ch)
            d_in = torch.cat([z_t, g_t], dim=1)
            d_t = self.depth_head(d_in)                    # (B,1)

            d_preds.append(d_t)
            z_hist.append(z_t)
            # g_hist.append(g_t)
            count_hist.append(count_t)
            if self.return_vox:
                vox_hist.append(vox_t)
            
        d_hat_seq = torch.cat(d_preds, dim=1)              # (B,T)
        z_last = z_hist[-1]                                # (B,max_ch)

        # finite-difference depth features
        d_diff = d_hat_seq[:, 1:] - d_hat_seq[:, :-1]      # (B,T-1)

        # # whole-window count feature
        # g_window = torch.log1p(torch.cat(g_hist, dim=1).sum(dim=1, keepdim=True))  # (B,1)

        count_window = torch.cat(count_hist, dim=1).sum(dim=1, keepdim=True)
        g_window = torch.log(
            (count_window + self.eps_count)
            / (self.T * count0 + self.eps_count)
        )

        v_in = torch.cat([z_last, d_hat_seq, d_diff, g_window], dim=1)
        v_hat = self.vel_head(v_in)                        # (B,1)

        if self.return_vox:
            return d_hat_seq, v_hat, vox_hist
        return d_hat_seq, v_hat

    
class RecurrentDepthVelocityNetFromDepth(nn.Module):
    """
    Recurrent model:
      - predicts normalized depth at every step
      - computes a causal Savitzky–Golay baseline velocity from the LAST sg_window predicted depths
      - predicts a correction on top of that baseline

    Final:
        v_hat_norm = v_base_norm + delta_v_norm
    """
    def __init__(
        self,
        T=15,                     # full recurrent history
        L_per_slice=10,
        H=20,
        W=20,
        collapse_polarity=True,
        recurrent_block_type='convlstm',
        stem_out_channels=32,
        base_num_channels=32,
        num_encoders=2,
        num_residual_blocks=1,
        depth_mean=0.0,
        depth_std=1.0,
        vel_mean=0.0,
        vel_std=1.0,
        dt=0.001,                 # 1 ms
        sg_window=7,              # short causal SG baseline window
        sg_polyorder=2,
        vel_feature_window=7,     # recent history fed to velocity head
        return_vox=False,
        count_ref=175.0,
        eps_count=1.0,
        # motion gate for velocity (applied only to v_hat, not to depth)
        motion_range_dead=2.5e-4,
        motion_range_tau=0.5e-4,
    ):
        super().__init__()
        self.T = int(T)
        self.L_per_slice = int(L_per_slice)
        self.H = int(H)
        self.W = int(W)
        self.collapse_polarity = bool(collapse_polarity)
        self.return_vox = return_vox
        self.dt = float(dt)
        self.sg_window = int(sg_window)
        self.sg_polyorder = int(sg_polyorder)
        self.vel_feature_window = int(vel_feature_window)

        # motion gate for velocity (set <=0 to effectively disable)
        self.motion_range_dead = float(motion_range_dead)
        self.motion_range_tau = float(motion_range_tau)

        if self.sg_window > self.T:
            raise ValueError(f"sg_window={sg_window} cannot exceed T={T}")
        if self.vel_feature_window > self.T:
            raise ValueError(f"vel_feature_window={vel_feature_window} cannot exceed T={T}")
        if self.sg_window <= self.sg_polyorder:
            raise ValueError("sg_window must be > sg_polyorder")
        
        in_channels = 1 if collapse_polarity else 2
        self.voxelizer = EventVoxelGridLayer3D(
            L=self.L_per_slice,
            H=self.H,
            W=self.W,
            collapse_polarity=self.collapse_polarity
        )
        self.register_buffer("count_ref", torch.tensor(float(count_ref), dtype=torch.float32))
        self.eps_count = float(eps_count)

        self.stem = Small3DStem(in_channels=in_channels, out_channels=stem_out_channels)

        # 2D head before recurrent encoder
        self.head2d = nn.Sequential(
            nn.Conv2d(stem_out_channels, base_num_channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(_choose_gn_groups(base_num_channels), base_num_channels),
            nn.ReLU(inplace=True)
        )

        # recurrent encoder pyramid
        enc_in = [base_num_channels]
        enc_out = []
        for i in range(num_encoders):
            out_ch = base_num_channels * (2 ** (i + 1))
            enc_out.append(out_ch)
            if i < num_encoders - 1:
                enc_in.append(out_ch)

        self.encoders = nn.ModuleList([
            RecurrentEncoderLayerGN(
                in_channels=inp,
                out_channels=outp,
                recurrent_block_type=recurrent_block_type,
                kernel_size=3,
                stride=2,
                padding=1
            )
            for inp, outp in zip(enc_in, enc_out)
        ])

        max_ch = enc_out[-1]

        self.resblocks = nn.ModuleList([
            ResidualBlock(max_ch, max_ch, norm=None)
            for _ in range(num_residual_blocks)
        ])

        # depth head:
        # [z_t(max_ch), g_t(1 scalar count feature)] -> d_hat_norm_t
        self.depth_head = nn.Sequential(
            nn.Linear(max_ch + 1, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(64, 1)
        )

        # velocity correction head uses only RECENT history, not entire T sequence
        # [z_last, recent_depth_norm, recent_step_vel_norm, v_base_norm, g_window]
        vel_in_dim = max_ch + self.vel_feature_window + (self.vel_feature_window - 1) + 1 + 1
        self.vel_head = nn.Sequential(
            nn.Linear(vel_in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(64, 1)
        )

        # store normalization stats as buffers so the model can build baseline velocity in the correct units
        self.register_buffer("depth_mean", torch.tensor(float(depth_mean), dtype=torch.float32))
        self.register_buffer("depth_std",  torch.tensor(float(depth_std), dtype=torch.float32))
        self.register_buffer("vel_mean",   torch.tensor(float(vel_mean), dtype=torch.float32))
        self.register_buffer("vel_std",    torch.tensor(float(vel_std), dtype=torch.float32))

        # causal SG derivative coefficients (oldest -> current)
        coeffs = savgol_coeffs_1d(
            window_length=self.sg_window,
            polyorder=self.sg_polyorder,
            deriv=1,
            delta=self.dt,
            causal=True
        )

        self.register_buffer("sg_coeffs", torch.tensor(coeffs, dtype=torch.float32).view(1, self.sg_window))

    @staticmethod
    def _count_feature_from_vox(vox_t: torch.Tensor) -> torch.Tensor:
        """
        vox_t: (B,C,L,H,W)
        returns: (B,1) = log1p(total_count_at_this_step)
        """
        count_t = vox_t.sum(dim=(1, 2, 3, 4), keepdim=False).unsqueeze(1)
        return torch.log1p(count_t)
    
    def _causal_sg_baseline(self, d_hat_norm_seq: torch.Tensor):
        """
        d_hat_norm_seq: (B,T)
        returns:
            v_base_norm: (B,1)
            v_base_real: (B,1)
        """
        d_real = d_hat_norm_seq * self.depth_std + self.depth_mean   # (B,T)

        d_hist = d_real[:, -self.sg_window:]                         # (B,sg_window)
        v_base_real = (d_hist * self.sg_coeffs).sum(dim=1, keepdim=True)   # (B,1)
        v_base_norm = (v_base_real - self.vel_mean) / self.vel_std
        return v_base_norm, v_base_real
    

    def _prepare_count0(self, count0, B, device):
        """
        count0: (B,1), scalar idle count per sample.
        If None, use count_ref as fallback.
        """
        if count0 is None:
            count0 = torch.full(
                (B, 1),
                float(self.count_ref.detach().cpu().item()),
                device=device,
                dtype=torch.float32
            )
        else:
            count0 = count0.to(device=device, dtype=torch.float32).view(B, 1)

        return count0


    def _baseline_relative_voxel_and_count_feature(self, vox_t, count0):
        """
        Option B normalization.

        vox_t:  (B,C,L,H,W), raw event-count voxel
        count0: (B,1), idle baseline count per 1ms slice

        returns:
            vox_cal: calibrated voxel
            g_t:     relative count feature, shape (B,1)
            count_t: raw total count, shape (B,1)
        """
        B = vox_t.shape[0]

        count_t = vox_t.sum(dim=(1, 2, 3, 4), keepdim=False).view(B, 1)

        scale = self.count_ref / (count0 + self.eps_count)          # (B,1)
        scale_vox = scale.view(B, 1, 1, 1, 1)

        vox_cal = vox_t * scale_vox

        g_t = torch.log((count_t + self.eps_count) / (count0 + self.eps_count))

        return vox_cal, g_t, count_t

    def init_stream_state(self, B, device=None):
        """
        State container for one-slice-at-a-time streaming inference.

        The recurrent encoder state is persistent; depth/count histories are
        fixed-size (B,T) ring buffers held in chronological order (oldest in
        column 0, newest in column T-1). Each step shifts left and appends the
        new value, so the windows fed to the trained velocity head are the same
        length and ordering as the original windowed forward pass — but the
        tensors stay shape-stable, which keeps torch.compile to a single graph
        (the old growing-list `d_hist` recompiled on every step).

        Buffers are preallocated here when `device` is known; otherwise they are
        created lazily on the first `forward_step` once B/device are resolved.
        """
        B = int(B)
        if device is not None:
            d_buf = torch.zeros(B, self.T, device=device)
            count_buf = torch.zeros(B, self.T, device=device)
        else:
            d_buf = None
            count_buf = None
        return {
            "B": B,
            "device": device,
            "prev_states": [None] * len(self.encoders),
            "d_buf": d_buf,
            "count_buf": count_buf,
            "steps": 0,
        }

    @staticmethod
    def _detach_recurrent_state(state):
        if state is None:
            return None
        if isinstance(state, tuple):
            return tuple(s.detach() for s in state)
        return state.detach()

    def forward_step(self, events5_t, count0=None, stream_state=None):
        """
        Fast streaming path for one 1 ms slice.

        events5_t: (N,5) [x,y,t,p,b] for the current slice.
        count0:    (B,1) idle count baseline, same meaning as forward().
        """
        # Batch size is known here (== number of ROIs): take it from the
        # persistent stream_state, else count0's leading dim. Passing it
        # avoids the int(b.max().item()) device sync / graph break in the
        # voxelizer. Falls back to data-derived B when neither is available.
        num_batch = None
        if stream_state is not None and stream_state.get("B") is not None:
            num_batch = int(stream_state["B"])
        elif isinstance(count0, torch.Tensor) and count0.dim() >= 1 and count0.shape[0] > 0:
            num_batch = int(count0.shape[0])
        vox_t = self.voxelizer(events5_t, num_batch=num_batch)
        B = vox_t.shape[0]
        device = vox_t.device

        if stream_state is None:
            stream_state = self.init_stream_state(B, device=device)
        elif int(stream_state.get("B", B)) != int(B):
            raise ValueError(f"Streaming batch size changed from {stream_state.get('B')} to {B}.")

        # Lazy buffer allocation for the case init_stream_state was called
        # without a device (buffers deferred until B/device are known here).
        if stream_state.get("d_buf") is None:
            stream_state["d_buf"] = torch.zeros(B, self.T, device=device)
            stream_state["count_buf"] = torch.zeros(B, self.T, device=device)

        count0 = self._prepare_count0(count0, B, device)
        vox_cal, g_t, count_t = self._baseline_relative_voxel_and_count_feature(
            vox_t, count0
        )

        x = torch.log1p(vox_cal)
        x = self.stem(x)
        x = self.head2d(x)

        prev_states = stream_state["prev_states"]
        for i, enc in enumerate(self.encoders):
            x, prev_states[i] = enc(x, prev_states[i])
            prev_states[i] = self._detach_recurrent_state(prev_states[i])

        for rb in self.resblocks:
            x = rb(x)

        z_t = F.adaptive_avg_pool2d(x, 1).flatten(1)
        d_in = torch.cat([z_t, g_t], dim=1)
        d_t = self.depth_head(d_in)

        # Shift-left and append the new (B,1) values, keeping each buffer a
        # fixed (B,T) tensor in chronological order (newest in the last column).
        # Equivalent to the old "append then trim to last T" on a growing list,
        # but shape-stable for torch.compile.
        stream_state["d_buf"] = torch.cat(
            [stream_state["d_buf"][:, 1:], d_t.detach()], dim=1
        )
        stream_state["count_buf"] = torch.cat(
            [stream_state["count_buf"][:, 1:], count_t.detach()], dim=1
        )
        steps = int(stream_state.get("steps", 0)) + 1
        stream_state["steps"] = steps

        if steps < self.T:
            return {
                "ready": False,
                "warmup_remaining": self.T - steps,
                "depth_norm": d_t,
                "velocity_norm": None,
                "count_t": count_t,
                "stream_state": stream_state,
            }

        d_hat_norm_seq = stream_state["d_buf"]
        v_base_norm, _v_base_real = self._causal_sg_baseline(d_hat_norm_seq)

        d_recent_norm = d_hat_norm_seq[:, -self.vel_feature_window:]
        d_recent_real = d_recent_norm * self.depth_std + self.depth_mean
        step_vel_real = (d_recent_real[:, 1:] - d_recent_real[:, :-1]) / self.dt
        step_vel_norm = (step_vel_real - self.vel_mean) / self.vel_std

        count_window = stream_state["count_buf"].sum(dim=1, keepdim=True)
        g_window = torch.log(
            (count_window + self.eps_count)
            / (self.T * count0 + self.eps_count)
        )

        vel_in = torch.cat([z_t, d_recent_norm, step_vel_norm, v_base_norm, g_window], dim=1)
        v_raw_norm = self.vel_head(vel_in)
        d_recent_real_for_gate = d_recent_norm * self.depth_std + self.depth_mean
        depth_range = (
            d_recent_real_for_gate.max(dim=1, keepdim=True).values
            - d_recent_real_for_gate.min(dim=1, keepdim=True).values
        )
        motion_gate = torch.sigmoid(
            (depth_range - self.motion_range_dead) / self.motion_range_tau
        )
        v_raw_real = v_raw_norm * self.vel_std + self.vel_mean
        v_hat_real = motion_gate * v_raw_real
        v_hat_norm = (v_hat_real - self.vel_mean) / self.vel_std

        return {
            "ready": True,
            "warmup_remaining": 0,
            "depth_norm": d_t,
            "velocity_norm": v_hat_norm,
            "count_t": count_t,
            "stream_state": stream_state,
        }
    
    def forward(self, seq_events5, count0=None):
        """
        seq_events5: list length T
            each element is (N_t,5) [x,y,t,p,b]

        returns:
            d_hat_norm_seq: (B,T)
            v_hat_norm: (B,1)
            optionally vox list
        """
        assert isinstance(seq_events5, (list, tuple))
        assert len(seq_events5) == self.T

        prev_states = [None] * len(self.encoders)
        d_preds = []
        z_hist = []
        count_hist = []
        vox_hist = []

        for t in range(self.T):
            events5_t = seq_events5[t]
            # vox_t = self.voxelizer(events5_t)            # (B,C,L,H,W), raw counts
            # count_t = vox_t.sum(dim=(1, 2, 3, 4), keepdim=False).unsqueeze(1)  # (B,1)
            # g_t = torch.log1p(count_t)

            # x = torch.log1p(vox_t)

            vox_t = self.voxelizer(events5_t)

            B = vox_t.shape[0]
            if t == 0:
                count0 = self._prepare_count0(count0, B, vox_t.device)

            vox_cal, g_t, count_t = self._baseline_relative_voxel_and_count_feature(
                vox_t, count0
            )

            x = torch.log1p(vox_cal)
            x = self.stem(x)                             # (B,C2,H',W')
            x = self.head2d(x)                           # (B,base,H',W')

            for i, enc in enumerate(self.encoders):
                x, prev_states[i] = enc(x, prev_states[i])

            for rb in self.resblocks:
                x = rb(x)

            z_t = F.adaptive_avg_pool2d(x, 1).flatten(1)   # (B,max_ch)
            d_in = torch.cat([z_t, g_t], dim=1)
            d_t = self.depth_head(d_in)                    # (B,1), normalized depth

            d_preds.append(d_t)
            z_hist.append(z_t)
            count_hist.append(count_t)
            if self.return_vox:
                vox_hist.append(vox_t)

        d_hat_norm_seq = torch.cat(d_preds, dim=1)         # (B,T)
        z_last = z_hist[-1]

        # baseline velocity from predicted depth history (causal SG derivative on recent window)
        v_base_norm, v_base_real = self._causal_sg_baseline(d_hat_norm_seq)

        # recent predicted depth history for velocity head
        d_recent_norm = d_hat_norm_seq[:, -self.vel_feature_window:]    # (B,Wv)
        d_recent_real = d_recent_norm * self.depth_std + self.depth_mean

        # finite differences over recent predicted depth history
        step_vel_real = (d_recent_real[:, 1:] - d_recent_real[:, :-1]) / self.dt   # (B,Wv-1)
        step_vel_norm = (step_vel_real - self.vel_mean) / self.vel_std

        # # full-window count feature, but from raw counts
        # count_window = torch.cat(count_hist, dim=1).sum(dim=1, keepdim=True)       # (B,1)
        # g_window = torch.log1p(count_window)

        # full-window count feature from normalized relative count
        count_window = torch.cat(count_hist, dim=1).sum(dim=1, keepdim=True)
        g_window = torch.log(
            (count_window + self.eps_count)
            / (self.T * count0 + self.eps_count)
        )

        vel_in = torch.cat([z_last, d_recent_norm, step_vel_norm, v_base_norm, g_window], dim=1)
        # delta_v_norm = self.vel_head(vel_in)
        # v_hat_norm = v_base_norm + delta_v_norm

        # # directly feed vel_in to vel_head
        # v_hat_norm = self.vel_head(vel_in) 

        # apply motion gate based on depth
        v_raw_norm = self.vel_head(vel_in)
        d_recent_real_for_gate = d_recent_norm * self.depth_std + self.depth_mean
        depth_range = (
            d_recent_real_for_gate.max(dim=1, keepdim=True).values
            - d_recent_real_for_gate.min(dim=1, keepdim=True).values
        )

        motion_gate = torch.sigmoid(
            (depth_range - self.motion_range_dead) / self.motion_range_tau
        )

        v_raw_real = v_raw_norm * self.vel_std + self.vel_mean
        v_hat_real = motion_gate * v_raw_real
        v_hat_norm = (v_hat_real - self.vel_mean) / self.vel_std

        if self.return_vox:
            return d_hat_norm_seq, v_hat_norm, vox_hist, v_base_norm
        return d_hat_norm_seq, v_hat_norm



# def make_depth_velocity_model(C, H, W, pretrained=True, crop_dim=(224, 224),
#                               output_len=2, mlp_layers=(1,30,30,1),
#                               activation=nn.LeakyReLU(negative_slope=0.1),
#                               return_vox=False):
#     return Regressor(
#         voxel_dimension=(C, H, W),
#         crop_dimension=crop_dim,
#         mlp_layers=mlp_layers,
#         activation=activation,
#         output_len=output_len,
#         pretrained=pretrained,
#         return_vox=return_vox,

#     )
    
def make_depth_velocity_model(H, W,
                 smoothing, ksize, sigma,
                 output_len, # 1 by 2, depth and vel
                 pretrained,
                 resize_to,
                 return_vox,
                ):
    
    return Regressor_hist(
        H=H, W = W,
        smoothing=smoothing, ksize=ksize, sigma=sigma,
        output_len = output_len, # 1 by 2, depth and vel
        pretrained=pretrained,
        resize_to=resize_to,
        return_vox=return_vox,
    )

def make_depth_model_3d(L, H, W, output_len=1, return_vox=False):
    return DepthRegressor3DCNN(
        L=L,
        H=H,
        W=W,
        output_len=output_len,
        return_vox=return_vox
    )

def make_velocity_model_3d_window(T=5, L_per_ms=20, H=20, W=20, output_len=1, return_vox=False):
    return VelocityRegressor3DCNNWindow(
        T=T,
        L_per_ms=L_per_ms,
        H=H,
        W=W,
        output_len=output_len,
        return_vox=return_vox
    )


def make_joint_depth_velocity_model_3d_window(T=5, L_per_ms=20, H=20, W=20, return_vox=False):
    return JointDepthVelocity3DCNNWindow(
        T=T,
        L_per_ms=L_per_ms,
        H=H,
        W=W,
        return_vox=return_vox
    )

def make_recurrent_depth_velocity_model(
    T=5,
    L_per_slice=10,
    H=20,
    W=20,
    collapse_polarity=True,
    recurrent_block_type='convlstm',
    stem_out_channels=32,
    base_num_channels=32,
    num_encoders=2,
    num_residual_blocks=1,
    return_vox=False,
    count_ref=175.0,
    eps_count=1.0,
):
    return RecurrentDepthVelocityNet(
        T=T,
        L_per_slice=L_per_slice,
        H=H,
        W=W,
        collapse_polarity=collapse_polarity,
        recurrent_block_type=recurrent_block_type,
        stem_out_channels=stem_out_channels,
        base_num_channels=base_num_channels,
        num_encoders=num_encoders,
        num_residual_blocks=num_residual_blocks,
        return_vox=return_vox,
        count_ref=count_ref,
        eps_count=eps_count,
    )

def make_recurrent_depth_velocity_model_from_depth(
    T=15,
    L_per_slice=10,
    H=20,
    W=20,
    collapse_polarity=True,
    recurrent_block_type='convlstm',
    stem_out_channels=32,
    base_num_channels=32,
    num_encoders=2,
    num_residual_blocks=1,
    depth_mean=0.0,
    depth_std=1.0,
    vel_mean=0.0,
    vel_std=1.0,
    dt=0.001,
    sg_window=7,
    sg_polyorder=2,
    vel_feature_window=7,
    count_ref=175.0,
    eps_count=1.0,
    return_vox=False,
    motion_range_dead=2.5e-4,
    motion_range_tau=0.5e-4,
):
    return RecurrentDepthVelocityNetFromDepth(
        T=T,
        L_per_slice=L_per_slice,
        H=H,
        W=W,
        collapse_polarity=collapse_polarity,
        recurrent_block_type=recurrent_block_type,
        stem_out_channels=stem_out_channels,
        base_num_channels=base_num_channels,
        num_encoders=num_encoders,
        num_residual_blocks=num_residual_blocks,
        depth_mean=depth_mean,
        depth_std=depth_std,
        vel_mean=vel_mean,
        vel_std=vel_std,
        dt=dt,
        sg_window=sg_window,
        sg_polyorder=sg_polyorder,
        vel_feature_window=vel_feature_window,
        return_vox=return_vox,
        count_ref=count_ref,
        eps_count=eps_count,
        motion_range_dead=motion_range_dead,
        motion_range_tau=motion_range_tau,
    )
