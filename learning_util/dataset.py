import numpy as np
from os import listdir
from os.path import join
import torch
from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset
import dv_processing as dv
from datetime import datetime, timedelta
import pandas as pd
from sklearn.mixture import GaussianMixture
from .utils import * 

def estimate_baseline_count_from_event_slices(voxel_list, baseline_slices=10, min_count=1.0):
    """
    Estimate N0 from the first `baseline_slices` event slices.

    voxel_list contains tensors ev4 with shape (N,4) = [x,y,t,p].
    Since voxelization uses unit event weights, total voxel count equals N.

    Returns:
        N0: scalar baseline event count per 1 ms slice
    """
    counts = []

    M = min(int(baseline_slices), len(voxel_list))
    for i in range(M):
        ev4 = voxel_list[i]
        counts.append(float(ev4.shape[0]))

    if len(counts) == 0:
        return float(min_count)

    return float(max(np.mean(counts), min_count))

import numpy as np

def infer_baseline_side_from_depth_velocity(base_ds, vel_eps=1e-6):
    """
    Decide whether the zero-load baseline is before or after the sequence.

    Compression:
        depth increases, velocity mostly positive -> baseline before start_time

    Bounce-back / release:
        depth decreases, velocity mostly negative -> baseline after sequence
    """
    d = np.asarray(base_ds.d_list, dtype=np.float32)

    if len(d) >= 2:
        if d[-1] < d[0]:
            return "after"
        if d[-1] > d[0]:
            return "before"

    # fallback to velocity sign if available
    if hasattr(base_ds, "v_list") and len(base_ds.v_list) > 0:
        v = np.asarray(base_ds.v_list, dtype=np.float32)
        med_v = np.nanmedian(v)

        if med_v < -vel_eps:
            return "after"
        elif med_v > vel_eps:
            return "before"

    # safe default
    return "before"

def estimate_baseline_count_for_sequence(
    base_ds,
    baseline_slices=10,
    baseline_side="auto",   # "auto", "before", or "after"
    min_count=1.0,
    verbose=False,
):
    """
    Estimate N0 from idle slices either before or after the aligned sequence.

    For compression:
        baseline_side="before"
        use all_voxel_list[start_time - baseline_slices : start_time]

    For bounce-back:
        baseline_side="after"
        use all_voxel_list[start_time + len(d_list) :
                           start_time + len(d_list) + baseline_slices]
    """
    baseline_slices = int(baseline_slices)

    if baseline_side == "auto":
        baseline_side = infer_baseline_side_from_depth_velocity(base_ds)

    if baseline_side not in ("before", "after"):
        raise ValueError("baseline_side must be 'auto', 'before', or 'after'")

    if not hasattr(base_ds, "all_voxel_list"):
        raise AttributeError(
            "base_ds has no all_voxel_list. "
            "In v_d_dataset_flicker, save self.all_voxel_list before trimming self.voxel_list."
        )

    seq_start = int(base_ds.start_time)
    seq_end = int(base_ds.start_time + len(base_ds.d_list))
    n_all = len(base_ds.all_voxel_list)

    if baseline_side == "before":
        start = max(0, seq_start - baseline_slices)
        end = seq_start
    else:
        start = seq_end
        end = min(n_all, seq_end + baseline_slices)

    baseline_list = base_ds.all_voxel_list[start:end]

    # fallback if chosen side has no slices
    if len(baseline_list) == 0:
        if baseline_side == "before":
            fallback_start = seq_end
            fallback_end = min(n_all, seq_end + baseline_slices)
            fallback_side = "after"
        else:
            fallback_start = max(0, seq_start - baseline_slices)
            fallback_end = seq_start
            fallback_side = "before"

        baseline_list = base_ds.all_voxel_list[fallback_start:fallback_end]

        if verbose:
            print(
                f"[WARN] No baseline slices on requested side='{baseline_side}'. "
                f"Falling back to side='{fallback_side}', "
                f"range=[{fallback_start}, {fallback_end})."
            )

    if len(baseline_list) == 0:
        if verbose:
            print("[WARN] No baseline slices available at all. Using min_count.")
        return float(min_count), baseline_side

    counts = [float(ev4.shape[0]) for ev4 in baseline_list]
    N0 = float(max(np.mean(counts), min_count))

    if verbose:
        print(
            f"[baseline] side={baseline_side}, "
            f"range=[{start}, {end}), "
            f"num_slices={len(baseline_list)}, "
            f"N0={N0:.3f}, "
            f"counts={counts}"
        )

        if len(base_ds.d_list) >= 2:
            print(
                f"  depth first/last: "
                f"{float(base_ds.d_list[0]):.6f} -> {float(base_ds.d_list[-1]):.6f}"
            )

        if hasattr(base_ds, "v_list") and len(base_ds.v_list) > 0:
            v = np.asarray(base_ds.v_list, dtype=np.float32)
            print(f"  median velocity: {float(np.nanmedian(v)):.6f}")

    return N0, baseline_side


def estimate_baseline_count_before_start(
    base_ds,
    baseline_slices=10,
    min_count=1.0,
    verbose=False,
):
    """
    Estimate N0 from slices immediately BEFORE base_ds.start_time.

    Uses:
        base_ds.all_voxel_list[start_time - baseline_slices : start_time]

    Falls back to the first baseline_slices of base_ds.voxel_list
    only if pre-start slices are unavailable.
    """
    baseline_slices = int(baseline_slices)

    # Preferred path: use the untrimmed event slices before start_time
    if hasattr(base_ds, "all_voxel_list"):
        end = int(base_ds.start_time)
        start = max(0, end - baseline_slices)

        baseline_list = base_ds.all_voxel_list[start:end]

        if len(baseline_list) > 0:
            counts = [float(ev4.shape[0]) for ev4 in baseline_list]
            N0 = float(max(np.mean(counts), min_count))

            if verbose:
                print(
                    f"[baseline before start] "
                    f"start={start}, end={end}, "
                    f"num_slices={len(baseline_list)}, "
                    f"counts={counts}, N0={N0:.3f}"
                )

            return N0

    # Fallback path: use first slices after start_time
    # Only used if all_voxel_list is unavailable or start_time is too early.
    M = min(baseline_slices, len(base_ds.voxel_list))
    counts = [float(base_ds.voxel_list[i].shape[0]) for i in range(M)]

    if len(counts) == 0:
        return float(min_count)

    N0 = float(max(np.mean(counts), min_count))

    if verbose:
        print(
            f"[baseline fallback after start] "
            f"num_slices={len(counts)}, counts={counts}, N0={N0:.3f}"
        )

    return N0

class v_d_dataset_flicker(Dataset):
    def __init__(self, mother_path, time_window, 
                 min_x, min_y, dx, dy, start_time):
        self.mother_path = mother_path
        self.min_x = min_x # min_x coord
        self.min_y = min_y # min_y coord
        self.dx = dx
        self.dy = dy
        # slice length in ms
        self.sampling_time = int(time_window)
        self.start_time = int(start_time)

        # store per slice event packets as torch.FloatTensor (N, 4): [x,y,t_norm_p]
        self.voxel_list = []
        self.d_list = []
        self.v_list = []

        event_path = '{}/{}.aedat4'.format(self.mother_path, 'event_raw')
        egae_ev_reader = dv.io.MonoCameraRecording(event_path)

        store = dv.EventStore()
        resolution = None
        print(f"loading events from {event_path}...")
        while egae_ev_reader.isRunning():
            events = egae_ev_reader.getNextEventBatch()
            resolution = egae_ev_reader.getEventResolution()
            if events is not None:
                # Print received packet time range
                store.add(events)

        self.neg_filter = dv.EventPolarityFilter(False) # negative events
        self.pos_filter = dv.EventPolarityFilter(True) # positive events
        self.neg_region_filter = dv.EventRegionFilter((self.min_x,self.min_y,self.dx,self.dy)) #ev.x(), ev.y(), x length, y length
        self.pos_region_filter = dv.EventRegionFilter((self.min_x,self.min_y,self.dx,self.dy)) #ev.x(), ev.y(), x length, y length
        self.neg_highpass_filter = dv.noise.HighPassFilter(resolution, 50)
        self.pos_highpass_filter = dv.noise.HighPassFilter(resolution, 50)
        self.neg_lowpass_filter = dv.noise.LowPassFilter(resolution, 1200)
        self.pos_lowpass_filter = dv.noise.LowPassFilter(resolution, 1200)

        self._load_event_packets(store)

        # IMPORTANT:
        # Keep the full untrimmed event-slice list.
        # self.voxel_list currently contains all 1 ms event slices from the recording.
        self.all_voxel_list = list(self.voxel_list)

        self.robot_data_path = '{}/{}.csv'.format(self.mother_path, 'realtime_robot_data_aug')
        self._load_v_d_list()

        # Trim only after saving all_voxel_list.
        # These are the slices aligned to robot labels.
        self.voxel_list = self.all_voxel_list[
            self.start_time : self.start_time + len(self.d_list)
        ]

        print("aligned voxel_list length:", len(self.voxel_list))
        print("all_voxel_list length:", len(self.all_voxel_list))
        print("start_time:", self.start_time)

    
    @staticmethod
    def _ev_numpy_to_xyts(arr: np.ndarray):
        if arr is None or arr.size == 0:
            return (np.empty((0,), np.int32),
                    np.empty((0,), np.int32),
                    np.empty((0,), np.int64),
                    np.empty((0,), np.bool_))
        
        if arr.dtype.fields is not None:  # structured dtype
            ts = arr["timestamp"]
            x = arr["x"]
            y = arr["y"]
            pol = arr["polarity"]

        return x, y, ts, pol

    @staticmethod
    def _fit_gmm_components(t_norm,
                            max_components=3,
                            min_events=8,
                            random_state=0):
        """
        Fit a 1D GMM and return component statistics + posterior matrix.
        t_norm: (N,) timestamps in [0,1] for ONE polarity
        """
        N = len(t_norm)
        if N == 0:
            return None

        t_norm = np.asarray(t_norm, dtype=np.float32).reshape(-1, 1)

        # Sparse fallback: pretend there is one component
        if N < min_events:
            means = np.array([np.median(t_norm[:, 0])], dtype=np.float32)
            sigmas = np.array([max(np.std(t_norm[:, 0]), 0.03)], dtype=np.float32)
            weights = np.array([1.0], dtype=np.float32)
            resp = np.ones((N, 1), dtype=np.float32)
            return {
                "gmm": None,
                "means": means,
                "sigmas": sigmas,
                "weights": weights,
                "resp": resp,
                "best_k": 1,
                "bic": np.nan,
                "N": N,
                "fallback": True,
            }

        n_unique = len(np.unique(t_norm))
        max_k = min(max_components, N, n_unique)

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

        means = best_gmm.means_[:, 0]
        vars_ = best_gmm.covariances_.reshape(-1)
        sigmas = np.sqrt(np.maximum(vars_, 1e-6))
        weights = best_gmm.weights_
        resp = best_gmm.predict_proba(t_norm)

        return {
            "gmm": best_gmm,
            "means": means,
            "sigmas": sigmas,
            "weights": weights,
            "resp": resp,
            "best_k": best_k,
            "bic": best_bic,
            "N": N,
            "fallback": False,
        }
    
    @staticmethod
    def _component_keep_mask(t_norm, fit_info, j,
                             post_thresh=0.5,
                             sigma_mult=3.0):
        """
        Build keep mask for chosen component j.
        """
        t_norm = np.asarray(t_norm, dtype=np.float32)
        means = fit_info["means"]
        sigmas = fit_info["sigmas"]
        resp = fit_info["resp"]

        post = resp[:, j]
        mu = means[j]
        sigma = sigmas[j]

        keep = (post >= post_thresh)
        keep &= (np.abs(t_norm - mu) <= sigma_mult * sigma)

        if keep.sum() == 0:
            keep = (post == post.max())

        return keep
    
    def filter_main_pwm_clusters(self, x, y, t_norm, p,
                                 max_components=3,
                                 min_events=8,
                                 center=0.5,
                                 post_thresh=0.5,
                                 sigma_mult=3.0):
        """
        Choose ONE positive component and ONE negative component jointly,
        based on the pair whose midpoint is closest to the center of the slice.
        """
        if len(t_norm) == 0:
            keep = np.zeros(0, dtype=bool)
            return np.empty((0, 4), dtype=np.float32), keep, {}

        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        t_norm = np.asarray(t_norm, dtype=np.float32)
        p = np.asarray(p, dtype=np.float32)

        pos_mask = p > 0
        neg_mask = p < 0

        # If one polarity is missing, just return everything for now
        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            keep = np.ones(len(t_norm), dtype=bool)
            ev4_filtered = np.stack([x[keep], y[keep], t_norm[keep], p[keep]], axis=1).astype(np.float32)
            return ev4_filtered, keep, {"fallback": "missing polarity"}

        pos_fit = self._fit_gmm_components(
            t_norm[pos_mask], max_components=max_components, min_events=min_events
        )
        neg_fit = self._fit_gmm_components(
            t_norm[neg_mask], max_components=max_components, min_events=min_events
        )

        pos_means = pos_fit["means"]
        neg_means = neg_fit["means"]

        pos_counts = pos_fit["weights"] * pos_fit["N"]
        neg_counts = neg_fit["weights"] * neg_fit["N"]

        # Joint pair selection
        best_score = -np.inf
        best_pair = None

        for jp in range(len(pos_means)):
            for jn in range(len(neg_means)):
                mu_p = pos_means[jp]
                mu_n = neg_means[jn]

                midpoint = 0.5 * (mu_p + mu_n)
                span = abs(mu_p - mu_n)

                # prefer pair centered in the slice
                center_score = -abs(midpoint - center)

                # prefer substantial components
                count_score = 0.05 * np.log1p(pos_counts[jp]) + 0.05 * np.log1p(neg_counts[jn])

                # avoid degenerate pairs that are too close in time
                span_penalty = -0.2 if span < 0.05 else 0.0

                score = center_score + count_score + span_penalty

                if score > best_score:
                    best_score = score
                    best_pair = (jp, jn)

        jp, jn = best_pair

        keep = np.zeros(len(t_norm), dtype=bool)

        # local masks within each polarity subset
        keep_pos_local = self._component_keep_mask(
            t_norm[pos_mask], pos_fit, jp,
            post_thresh=post_thresh, sigma_mult=sigma_mult
        )
        keep_neg_local = self._component_keep_mask(
            t_norm[neg_mask], neg_fit, jn,
            post_thresh=post_thresh, sigma_mult=sigma_mult
        )

        keep[pos_mask] = keep_pos_local
        keep[neg_mask] = keep_neg_local

        ev4_filtered = np.stack(
            [x[keep], y[keep], t_norm[keep], p[keep]],
            axis=1
        ).astype(np.float32)

        debug = {
            "pos_means": pos_fit["means"].tolist(),
            "neg_means": neg_fit["means"].tolist(),
            "pos_sigmas": pos_fit["sigmas"].tolist(),
            "neg_sigmas": neg_fit["sigmas"].tolist(),
            "pos_counts": pos_counts.tolist(),
            "neg_counts": neg_counts.tolist(),
            "chosen_pos": int(jp),
            "chosen_neg": int(jn),
            "chosen_pos_mean": float(pos_means[jp]),
            "chosen_neg_mean": float(neg_means[jn]),
            "pair_midpoint": float(0.5 * (pos_means[jp] + neg_means[jn])),
            "pair_span": float(abs(pos_means[jp] - neg_means[jn])),
            "best_score": float(best_score),
        }

        return ev4_filtered, keep, debug

    def _load_event_packets(self, store: dv.EventStore):

        def ev_voxel_callback(events: dv.EventStore):
            self.neg_filter.accept(events)
            neg_events = self.neg_filter.generateEvents()
            self.pos_filter.accept(events)
            pos_events = self.pos_filter.generateEvents()

            self.neg_region_filter.accept(neg_events)
            neg_events = self.neg_region_filter.generateEvents()
            self.pos_region_filter.accept(pos_events)
            pos_events = self.pos_region_filter.generateEvents()

            self.neg_highpass_filter.accept(neg_events)
            neg_events = self.neg_highpass_filter.generateEvents()
            self.pos_highpass_filter.accept(pos_events)
            pos_events = self.pos_highpass_filter.generateEvents()

            self.neg_lowpass_filter.accept(neg_events)
            neg_events = self.neg_lowpass_filter.generateEvents()
            self.pos_lowpass_filter.accept(pos_events)
            pos_events = self.pos_lowpass_filter.generateEvents()

            neg_arr = neg_events.numpy()
            pos_arr = pos_events.numpy()

            # convert to arrays
            nx, ny, nts, _ = self._ev_numpy_to_xyts(neg_arr)
            px, py, pts, _ = self._ev_numpy_to_xyts(pos_arr)

            npol = -np.ones(nx.shape[0], dtype=np.float32)
            ppol = +np.ones(px.shape[0], dtype=np.float32)

            # ROI shift (region filter keeps original coordinates)
            nx = (nx.astype(np.int32) - self.min_x)
            ny = (ny.astype(np.int32) - self.min_y)
            px = (px.astype(np.int32) - self.min_x)
            py = (py.astype(np.int32) - self.min_y)

            # concat
            x = np.concatenate([nx, px], axis=0).astype(np.float32)
            y = np.concatenate([ny, py], axis=0).astype(np.float32)
            ts = np.concatenate([nts, pts], axis=0)
            p = np.concatenate([npol, ppol], axis=0).astype(np.float32)

            if ts.size == 0:
                # empty slicer -> store empty (N=0,4)
                self.voxel_list.append(torch.empty((0, 4), dtype=torch.float32))
                return

            # normalize time inside 1ms slice to [0, 1]
            ts0 = ts.min()
            t_rel = ts - ts0 # in us
            t_norm = np.clip(t_rel.astype(np.float32) / 1000.0, 0.0, 1.0).astype(np.float32)  # 1ms = 1000us

            # build raw (N,4): [x,y,t,p]
            ev4 = np.stack([x, y, t_norm, p], axis=1).astype(np.float32)

            self.voxel_list.append(torch.from_numpy(ev4))

            # # GMM filter in dataset (CPU preprocessing, done once)
            # ev4_filtered, keep_mask, debug = self.filter_main_pwm_clusters(
            #     ev4[:, 0], ev4[:, 1], ev4[:, 2], ev4[:, 3]
            #     )
            
            # # store filtered events
            # self.voxel_list.append(torch.from_numpy(ev4_filtered))


        # process the event store
        slicer = dv.EventStreamSlicer()
        slicer.doEveryTimeInterval(timedelta(milliseconds=self.sampling_time), ev_voxel_callback)
        slicer.accept(store)


    def _load_v_d_list(self):
        with open(self.robot_data_path, 'r', newline='') as file:
            df = pd.read_csv(self.robot_data_path)
            speeds = df['speeds_x'].astype(float)
            depths = df['depths_x'].astype(float)
        
        self.v_list.extend(speeds)
        self.d_list.extend(depths)

    def __len__(self):
        return len(self.voxel_list)
    
    def __getitem__(self, idx):
        ev4 = self.voxel_list[idx] # (N,4)
        # y = torch.tensor([self.d_list[idx], self.v_list[idx]], dtype=torch.float32) # (2,)
        y = torch.tensor([self.d_list[idx]], dtype=torch.float32) # (1,)
        return ev4, y



    
class RollingWindowVelocityDataset(Dataset):
    """
    Builds causal T-slice windows:
        [k-T+1, ..., k] -> velocity at k
    wraps existing v_d_datase_flicker and its voxel_list and v_list
    """
    def __init__(self, base_ds, T=5, target_mode="last"):
        self.base_ds = base_ds
        self.T = int(T)
        self.target_mode = target_mode

        assert self.T >= 1
        assert len(self.base_ds.voxel_list) > 0

    def __len__(self):
        return max(0, len(self.base_ds.voxel_list) - self.T + 1)
    
    def __getitem__(self, idx):
        seq = [self.base_ds.voxel_list[idx + t] for t in range(self.T)]

        if self.target_mode == "last":
            target_idx = idx + self.T - 1
        elif self.target_mode == "center":
            target_idx = idx + self.T // 2
        else:
            raise ValueError("target_mode must be 'last' or 'center'")
        
        y = torch.tensor([self.base_ds.v_list[target_idx]], dtype=torch.float32) # (1,)

        return seq, y


class NormalizedTargetsDataset(Dataset):
    def __init__(self, base_ds, mean, std):
        self.base_ds = base_ds
        self.mean = torch.as_tensor(mean, dtype=torch.float32)  # shape (2,)
        self.std = torch.as_tensor(std, dtype=torch.float32)    # shape (2,)

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        ev4, y = self.base_ds[idx]          # y: (2,) [d, v]
        y_norm = (y - self.mean) / self.std
        return ev4, y_norm
    
class RollingWindowDepthVelocityDataset(Dataset):
    """
    Builds causal T-slice windows:
        [k-T+1, ..., k] -> depth history [d_{k-T+1} ... d_k], velocity at k
    """
    def __init__(self, base_ds, T=5, target_mode="last"):
        self.base_ds = base_ds
        self.T = int(T)
        self.target_mode = target_mode

        assert self.T >= 1
        assert len(self.base_ds.voxel_list) > 0

    def __len__(self):
        return max(0, len(self.base_ds.voxel_list) - self.T + 1)
    
    def __getitem__(self, idx):
        seq = [self.base_ds.voxel_list[idx + t] for t in range(self.T)]  # list of T tensors, each (N_i,4)

        # full depth history over the window
        y_depth = torch.tensor(
            self.base_ds.d_list[idx: idx + self.T],
            dtype=torch.float32
        )  # shape (T,)

        if self.target_mode == "last":
            target_idx = idx + self.T - 1
        elif self.target_mode == "center":
            target_idx = idx + self.T // 2
        else:
            raise ValueError("target_mode must be 'last' or 'center'")
        
        y_vel = torch.tensor([self.base_ds.v_list[target_idx]], dtype=torch.float32)  # shape (1,)
        return seq, y_depth, y_vel

class RollingWindowDepthVelocityDatasetWithBaseline(Dataset):
    """
    Builds T-slice windows:
        [k-T+1,...,k] -> depth history and velocity at k

    Also returns:
        count0: baseline idle event count estimated from first baseline_slices.
    """
    def __init__(self, base_ds, T=5, target_mode="last", baseline_slices=10,baseline_side="auto",):
        self.base_ds = base_ds
        self.T = int(T)
        self.target_mode = target_mode

        # self.baseline_count = estimate_baseline_count_from_event_slices( # uses 10ms after start_time as baseline
        #     self.base_ds.voxel_list,
        #     baseline_slices=baseline_slices,
        # )
        self.baseline_count, self.baseline_side_used = estimate_baseline_count_for_sequence(
            self.base_ds,
            baseline_slices=baseline_slices,
            baseline_side=baseline_side,
            verbose=True,
        )
    def __len__(self):
        return max(0, len(self.base_ds.voxel_list) - self.T + 1)

    def __getitem__(self, idx):
        seq = [self.base_ds.voxel_list[idx + t] for t in range(self.T)]

        y_depth = torch.tensor(
            self.base_ds.d_list[idx: idx + self.T],
            dtype=torch.float32
        )

        if self.target_mode == "last":
            target_idx = idx + self.T - 1
        elif self.target_mode == "center":
            target_idx = idx + self.T // 2
        else:
            raise ValueError("target_mode must be 'last' or 'center'")

        y_vel = torch.tensor([self.base_ds.v_list[target_idx]], dtype=torch.float32)

        count0 = torch.tensor([self.baseline_count], dtype=torch.float32)

        return seq, y_depth, y_vel, count0
    
class RollingWindowDepthDerivedVelocityDataset(Dataset):
    """
    Builds causal T-slice windows:
        [k-T+1, ..., k] -> depth history [d_{k-T+1}...d_k], velocity at k
    where velocity is derived from the depth trajectory itself.
    """
    def __init__(self, base_ds, T=15, target_mode="last",
                 vel_label_window_length=7, vel_label_polyorder=2,
                 vel_label_causal=True):
        self.base_ds = base_ds
        self.T = int(T)
        self.target_mode = target_mode

        assert self.T >= 1
        assert len(self.base_ds.voxel_list) > 0

        # Depth series already exists in the base dataset
        self.depth_series = np.asarray(self.base_ds.d_list, dtype=np.float32)

        # dt from the slice interval (1 ms -> 0.001 s)
        dt = float(self.base_ds.sampling_time) * 1e-3
        
        # Offline label velocity from depth trajectory, not robot TCP speed
        self.vel_series = compute_velocity_from_depth_series(
            self.depth_series,
            dt=dt,
            window_length=vel_label_window_length,
            polyorder=vel_label_polyorder,
            causal=vel_label_causal,
        )

    def __len__(self):
        return max(0, len(self.base_ds.voxel_list) - self.T + 1)
    
    def __getitem__(self, idx):
        seq = [self.base_ds.voxel_list[idx + t] for t in range(self.T)]

        y_depth = torch.tensor(
            self.depth_series[idx: idx + self.T],
            dtype=torch.float32
        )  # (T,)

        if self.target_mode == "last":
            target_idx = idx + self.T - 1
        elif self.target_mode == "center":
            target_idx = idx + self.T // 2
        else:
            raise ValueError("target_mode must be 'last' or 'center'")

        y_vel = torch.tensor([self.vel_series[target_idx]], dtype=torch.float32)  # (1,)
        return seq, y_depth, y_vel


class RollingWindowDepthDerivedVelocityDatasetWithBaseline(Dataset):
    """
    Builds T-slice windows:
        [k-T+1,...,k] -> depth history and velocity at k

    Velocity target is derived from depth trajectory.

    Also returns:
        count0: baseline idle event count estimated from first baseline_slices.
    """
    def __init__(
        self,
        base_ds,
        T=15,
        target_mode="last",
        vel_label_window_length=7,
        vel_label_polyorder=2,
        vel_label_causal=True,
        baseline_slices=10,
        baseline_side="auto",
    ):
        self.base_ds = base_ds
        self.T = int(T)
        self.target_mode = target_mode

        self.depth_series = np.asarray(self.base_ds.d_list, dtype=np.float32)

        dt = float(self.base_ds.sampling_time) * 1e-3

        self.vel_series = compute_velocity_from_depth_series(
            self.depth_series,
            dt=dt,
            window_length=vel_label_window_length,
            polyorder=vel_label_polyorder,
            causal=vel_label_causal,
        )

        # self.baseline_count = estimate_baseline_count_from_event_slices(
        #     self.base_ds.voxel_list,
        #     baseline_slices=baseline_slices,
        # )

        self.baseline_count, self.baseline_side_used = estimate_baseline_count_for_sequence(
            self.base_ds,
            baseline_slices=baseline_slices,
            baseline_side=baseline_side,
            verbose=True,
        )
    def __len__(self):
        return max(0, len(self.base_ds.voxel_list) - self.T + 1)

    def __getitem__(self, idx):
        seq = [self.base_ds.voxel_list[idx + t] for t in range(self.T)]

        y_depth = torch.tensor(
            self.depth_series[idx: idx + self.T],
            dtype=torch.float32
        )

        if self.target_mode == "last":
            target_idx = idx + self.T - 1
        elif self.target_mode == "center":
            target_idx = idx + self.T // 2
        else:
            raise ValueError("target_mode must be 'last' or 'center'")

        y_vel = torch.tensor([self.vel_series[target_idx]], dtype=torch.float32)

        count0 = torch.tensor([self.baseline_count], dtype=torch.float32)

        return seq, y_depth, y_vel, count0


class NormalizedJointTargetsDataset(Dataset):
    def __init__(self, base_ds, depth_mean, depth_std, vel_mean, vel_std):
        self.base_ds = base_ds
        self.depth_mean = torch.as_tensor(depth_mean, dtype=torch.float32)  # scalar
        self.depth_std = torch.as_tensor(depth_std, dtype=torch.float32)    # scalar
        self.vel_mean = torch.as_tensor(vel_mean, dtype=torch.float32)      # scalar
        self.vel_std = torch.as_tensor(vel_std, dtype=torch.float32)        # scalar

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        seq, y_depth, y_vel = self.base_ds[idx]  # y_depth:(T,), y_vel:(1,)
        y_depth_norm = (y_depth - self.depth_mean) / self.depth_std
        y_vel_norm = (y_vel - self.vel_mean) / self.vel_std
        return seq, y_depth_norm, y_vel_norm
    

class NormalizedJointTargetsDatasetWithCount0(Dataset):
    def __init__(self, base_ds, depth_mean, depth_std, vel_mean, vel_std):
        self.base_ds = base_ds
        self.depth_mean = torch.as_tensor(depth_mean, dtype=torch.float32)
        self.depth_std = torch.as_tensor(depth_std, dtype=torch.float32)
        self.vel_mean = torch.as_tensor(vel_mean, dtype=torch.float32)
        self.vel_std = torch.as_tensor(vel_std, dtype=torch.float32)

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        seq, y_depth, y_vel, count0 = self.base_ds[idx]

        y_depth_norm = (y_depth - self.depth_mean) / self.depth_std
        y_vel_norm = (y_vel - self.vel_mean) / self.vel_std

        return seq, y_depth_norm, y_vel_norm, count0


def build_concat_dataset(mother_path, folders, time_window, min_x, min_y, dx, dy, start_times):
    if len(folders) != len(start_times):
        raise ValueError(f"Length mismatch: len(folders)={len(folders)} len(start_times)={len(start_times)}")
    
    datasets = []
    for folder, start_time in zip(folders, start_times):
        folder_path = f"{mother_path}/{folder}"
        ds = v_d_dataset_flicker(
            folder_path, time_window,
            min_x, min_y, dx, dy, start_time
        )
        datasets.append(ds)

    return ConcatDataset(datasets)

def build_concat_velocity_window_dataset(mother_path, folders, time_window,
                                         min_x, min_y, dx, dy, start_times,
                                         T=5, target_mode="last"):
    if len(folders) != len(start_times):
        raise ValueError(f"Length mismatch: len(folders)={len(folders)} len(start_times)={len(start_times)}")

    datasets = []
    for folder, start_time in zip(folders, start_times):
        folder_path = f"{mother_path}/{folder}"
        base_ds = v_d_dataset_flicker(
            folder_path, time_window,
            min_x, min_y, dx, dy, start_time
        )
        win_ds = RollingWindowVelocityDataset(base_ds, T=T, target_mode=target_mode)
        if len(win_ds) > 0:
            datasets.append(win_ds)

    return ConcatDataset(datasets)


def build_concat_depth_velocity_window_dataset(
    mother_path, folders, time_window,
    min_x, min_y, dx, dy, start_times,
    T=5, target_mode="last"):
    """
    Build windows within each folder independently, then concatenate.
    Windows never cross folder boundaries.
    """

    if len(folders) != len(start_times):
        raise ValueError(
            f"Length mismatch: len(folders)={len(folders)} len(start_times)={len(start_times)}"
        )

    datasets = []
    for folder, start_time in zip(folders, start_times):
        folder_path = f"{mother_path}/{folder}"
        base_ds = v_d_dataset_flicker(
            folder_path, time_window,
            min_x, min_y, dx, dy, start_time
        )
        win_ds = RollingWindowDepthVelocityDataset(base_ds, T=T, target_mode=target_mode)
        if len(win_ds) > 0:
            datasets.append(win_ds)

    return ConcatDataset(datasets)


def build_concat_depth_velocity_window_dataset_with_baseline(
    mother_path, folders, time_window,
    min_x, min_y, dx, dy, start_times,
    T=5, target_mode="last", baseline_slices=10,
    baseline_side="auto",
    baseline_side_by_folder=None,
):
    datasets = []

    for folder, start_time in zip(folders, start_times):
        folder_path = f"{mother_path}/{folder}"

        base_ds = v_d_dataset_flicker(
            folder_path, time_window,
            min_x, min_y, dx, dy, start_time
        )

        side = baseline_side
        if baseline_side_by_folder is not None and folder in baseline_side_by_folder:
            side = baseline_side_by_folder[folder]

        win_ds = RollingWindowDepthVelocityDatasetWithBaseline(
            base_ds,
            T=T,
            target_mode=target_mode,
            baseline_slices=baseline_slices,
            baseline_side=side,
        )

        if len(win_ds) > 0:
            datasets.append(win_ds)
        else:
            print(f"[WARN] Empty window dataset for {folder}")

        
    if len(datasets) == 0:
        raise ValueError("No valid datasets were built.")

    return ConcatDataset(datasets)


def build_concat_depth_velocity_from_depth_window_dataset(
    mother_path, folders, time_window,
    min_x, min_y, dx, dy, start_times,
    T=15, target_mode="last",
    vel_label_window_length=7,
    vel_label_polyorder=2,
    vel_label_causal=True,
):
    if len(folders) != len(start_times):
        raise ValueError(
            f"Length mismatch: len(folders)={len(folders)} len(start_times)={len(start_times)}"
        )

    datasets = []
    for folder, start_time in zip(folders, start_times):
        folder_path = f"{mother_path}/{folder}"
        base_ds = v_d_dataset_flicker(
            folder_path, time_window,
            min_x, min_y, dx, dy, start_time
        )
        win_ds = RollingWindowDepthDerivedVelocityDataset(
            base_ds,
            T=T,
            target_mode=target_mode,
            vel_label_window_length=vel_label_window_length,
            vel_label_polyorder=vel_label_polyorder,
            vel_label_causal=vel_label_causal,
        )
        if len(win_ds) > 0:
            datasets.append(win_ds)

    return ConcatDataset(datasets)


def build_concat_depth_velocity_from_depth_window_dataset_with_baseline(
    mother_path, folders, time_window,
    min_x, min_y, dx, dy, start_times,
    T=15, target_mode="last",
    vel_label_window_length=7,
    vel_label_polyorder=2,
    vel_label_causal=True,
    baseline_slices=10,
    baseline_side="auto",
    baseline_side_by_folder=None,
):
    datasets = []

    for folder, start_time in zip(folders, start_times):
        folder_path = f"{mother_path}/{folder}"

        base_ds = v_d_dataset_flicker(
            folder_path, time_window,
            min_x, min_y, dx, dy, start_time
        )

        side = baseline_side
        if baseline_side_by_folder is not None and folder in baseline_side_by_folder:
            side = baseline_side_by_folder[folder]

        win_ds = RollingWindowDepthDerivedVelocityDatasetWithBaseline(
            base_ds,
            T=T,
            target_mode=target_mode,
            vel_label_window_length=vel_label_window_length,
            vel_label_polyorder=vel_label_polyorder,
            vel_label_causal=vel_label_causal,
            baseline_slices=baseline_slices,
            baseline_side=side,
        )

        if len(win_ds) > 0:
            datasets.append(win_ds)
        else:
            print(f"[WARN] Empty from-depth window dataset for {folder}")

    if len(datasets) == 0:
        raise ValueError("No valid from-depth datasets were built.")

    return ConcatDataset(datasets)


def compute_train_label_stats(train_subset):
    """
    train_subset: torch.utils.data.Subset or Dataset returning (ev4, y)
    returns mean, std as (2,) tensors
    """
    ys = []
    for i in range(len(train_subset)):
        _, y = train_subset[i]
        ys.append(y.unsqueeze(0))
    Y = torch.cat(ys, dim=0) # (N, 2)
    mean = Y.mean(dim=0)
    std = Y.std(dim=0, unbiased=False)
    std = torch.clamp(std, min=1e-6)
    return mean, std

def compute_train_joint_label_stats(train_subset):
    """
    train_subset items:
        seq, y_depth(T,), y_vel(1,)
    Returns scalar mean/std for depth and velocity.
    Depth mean/std are computed over all T positions together.
    """
    depth_vals = []
    vel_vals = []

    for i in range(len(train_subset)):
        # _, y_depth, y_vel = train_subset[i]
        item = train_subset[i]

        if len(item) == 4:
            seq, y_depth, y_vel, count0 = item
        else:
            seq, y_depth, y_vel = item
        
        depth_vals.append(y_depth.reshape(-1))
        vel_vals.append(y_vel.reshape(-1))

    depth_vals = torch.cat(depth_vals, dim=0)   # (N_train * T,)
    vel_vals = torch.cat(vel_vals, dim=0)       # (N_train,)

    depth_mean = depth_vals.mean()
    depth_std = depth_vals.std(unbiased=False).clamp(min=1e-6)

    vel_mean = vel_vals.mean()
    vel_std = vel_vals.std(unbiased=False).clamp(min=1e-6)

    return depth_mean, depth_std, vel_mean, vel_std

def compute_train_count_ref(train_raw):
    """
    Compute N_ref as the average baseline count over the training subset.
    Works with Subset or normal Dataset.
    """
    vals = []

    for i in range(len(train_raw)):
        item = train_raw[i]
        count0 = item[3]
        vals.append(float(count0.item()))

    return float(np.mean(vals))
