# Tactile Odometry from Flickering-Illumination Event Streams

Code and data capsule accompanying the manuscript submission. The capsule trains and
evaluates recurrent neural networks that regress **indentation depth** and **sliding
velocity** of a soft tactile sensor directly from raw event-camera output, where the
sensor is illuminated by a flickering (PWM-modulated) light source.

Everything runs from a single entry point, [calib_v_d_learn.py](calib_v_d_learn.py).

---

## 1. Idea in one paragraph

An event camera observes the inside of a soft tactile skin lit by a flickering LED. Each
1 ms slice of the event stream carries two kinds of information: **how many** events fire
(a function of how much the illuminated membrane is compressed) and **how the spatial
pattern moves** (a function of shear/sliding). The models here voxelize each 1 ms slice,
push the slices through a convolutional-recurrent encoder (ConvLSTM/ConvGRU), and read out
depth at every millisecond plus a velocity estimate at the end of the window. Because the
window stride is 1 slice, the output cadence stays at 1 kHz after warm-up.

Event counts are normalized against a per-recording **idle baseline** `N0`, estimated from
the quiescent slices immediately before (compression trials) or after (release trials) the
labeled segment. This makes the depth head robust to per-recording differences in LED
brightness and bias settings.

Two model variants are provided:

| Variant | Velocity supervision | Velocity readout | Trained on |
|---|---|---|---|
| **Joint** (`RecurrentDepthVelocityNet`) | robot-reported TCP speed | MLP head on the final recurrent state + predicted depth history | thin-sensor dataset |
| **From-depth** (`RecurrentDepthVelocityNetFromDepth`) | causal Savitzky–Golay derivative of the ground-truth depth trajectory | causal SG baseline computed from *predicted* depth + a learned residual correction, passed through a motion gate | standard-sensor dataset |

The from-depth variant is the stronger one: it never has to invent velocity from scratch,
only to correct a physically-grounded differentiation of its own depth output.

---

## 2. Repository layout

```
calib_v_d_learn.py                 entry point: training + evaluation drivers
learning_util/
  dataset.py                       .aedat4 loading, event filtering, ROI cropping,
                                   rolling-window datasets, label normalization
  models.py                        voxelization layers, 3D stem, recurrent encoders,
                                   depth/velocity heads, model factories
  loader.py                        collate functions (list-of-slices -> batched [x,y,p,t,b])
  loss.py                          weighted Smooth-L1 + 1D/2D histogram sample weighting
  utils.py                         Savitzky-Golay coefficients, causal FIR, depth->velocity
  submodules.py, unet.py,          ConvLSTM/ConvGRU/residual blocks and encoder plumbing
  base_model.py

event_folder_reindex/var_input/
  flickering_depth/                standard sensor, training set        (81 recordings)
  flickering_depth_test/           standard sensor, held-out test set   (10 recordings)
  flickering_depth_thin/           thin sensor, training set            (90 recordings)
  flickering_depth_thin_test/      thin sensor, held-out test set       (10 recordings)

checkpoints_recurrent_joint_dv_from_depth/   trained from-depth model + training curves
checkpoints_recurrent_joint_dv_thin/         trained joint model + training curves
checkpoints_flicker_model_test/              held-out evaluation, standard sensor
checkpoints_flicker_model_test_thin/         held-out evaluation, thin sensor
```

### Data format

Each recording folder (`testNN/`) contains:

| File | Contents |
|---|---|
| `event_raw.aedat4` | raw event stream from the DV camera |
| `realtime_robot_data.csv` | raw robot log: `timestamp, actual_TCP_speed_0, actual_TCP_pose_0, actual_TCP_force_0` |
| `realtime_robot_data_aug.csv` | resampled labels aligned to 1 ms slices: `speeds_x` (m/s), `depths_x` (m) |

Events are sliced at 1 ms, split by polarity, cropped to the ROI, and passed through
high-pass (50 Hz) and low-pass (1200 Hz) noise filters before being stored as `(N, 4)`
arrays of `[x, y, t_norm, p]` with `t_norm ∈ [0, 1]` inside the slice.

Event slices and robot labels are aligned per recording with a hand-tuned `start_time`
(index of the first labeled 1 ms slice). These offsets are listed inline in the
`__main__` block of [calib_v_d_learn.py](calib_v_d_learn.py) alongside the folder names
and nominal speed labels — they are part of the dataset definition, not tunable
hyperparameters.

---

## 3. Requirements

- Python 3.10+ (a CUDA GPU is strongly recommended; the code falls back to CPU)
- `torch`, `torchvision`
- `dv-processing` (iniVation DV SDK — reads `.aedat4` and provides the event filters)
- `numpy`, `pandas`, `scikit-learn`, `opencv-python`, `matplotlib`, `tqdm`

```bash
pip install torch torchvision dv-processing numpy pandas scikit-learn opencv-python matplotlib tqdm
```

Mixed precision (`torch.amp`) is enabled automatically on CUDA and disabled on CPU.

---

## 4. Reproducing the results

```bash
python calib_v_d_learn.py
```

As shipped, `__main__` runs four stages in order:

1. **Train the from-depth model** on `flickering_depth` →
   `checkpoints_recurrent_joint_dv_from_depth/recurrent_joint_best.pth`
2. **Train the joint model** on `flickering_depth_thin` (`T=7`) →
   `checkpoints_recurrent_joint_dv_thin/recurrent_joint_best.pth`
3. **Evaluate the from-depth checkpoint** on `flickering_depth_test` →
   `checkpoints_flicker_model_test/recurrent_from_depth_eval/`
4. **Evaluate the joint checkpoint** on `flickering_depth_thin_test` →
   `checkpoints_flicker_model_test_thin/recurrent_joint_eval/`

Trained checkpoints and evaluation outputs for all four stages are already included, so
stages 3–4 can be run on their own by commenting out the two `train_*` calls at the bottom
of the file. Each checkpoint stores its own architecture and normalization metadata
(`T`, `L_per_slice`, `depth_mean/std`, `vel_mean/std`, `count_ref`, `collapse_polarity`,
`recurrent_block_type`, SG window settings, …), so evaluation reconstructs the exact model
that was trained without any manual configuration.

### Key drivers

| Function | Role |
|---|---|
| `train_recurrent_joint_dv_model(...)` | trains the joint depth+velocity model against robot-reported speed |
| `train_recurrent_joint_dv_model_from_depth(...)` | trains the SG-baseline + correction model against depth-derived velocity |
| `test_recurrent_joint_dv_model(...)` | evaluates a joint checkpoint, writes metrics/plots/arrays |
| `test_recurrent_joint_dv_model_with_sg(...)` | same for the from-depth model, additionally reporting the raw SG baseline |
| `test_trained_flicker_models_on_new_dataset(...)` | loads checkpoint(s) and runs them on an unseen recording set |

### Validation split

Validation is **folder-level**, not sample-level: whole recordings are held out so that no
window from a validation trial can leak into training. `DEFAULT_VAL_FOLDERS` in
[calib_v_d_learn.py:90](calib_v_d_learn.py#L90) holds out roughly one recording per speed
level to keep the validation set spanning the full velocity range. Pass a different
`val_folder_set=` to change it.

### Class imbalance

Speeds and depths are far from uniformly distributed across recordings. Training uses 2D
histogram sample weighting over (velocity, depth) via
`compute_histogram_bin_weights_2d`, with weights clipped to `[weight_floor, weight_cap]`,
applied inside a weighted Smooth-L1 loss. The total objective is
`lambda_d * L_depth + lambda_v * L_velocity`.

---

## 5. Outputs

Every training run writes to its `checkpoint_dir`:

- `recurrent_joint_best.pth` — best-validation checkpoint plus all metadata above
- `loss_curve.png` — total/depth/velocity train and validation curves

Every evaluation run writes to its save directory:

- `vel_true.npy`, `vel_pred.npy`, (`vel_base.npy` for the from-depth model),
  `depth_true_all.npy`, `depth_pred_all.npy`
- `pred_vs_gt_depth_last.png`, `pred_vs_gt_velocity*.png`, `pred_over_index_*.png`,
  `residual_hist_*.png`
- a text note (`note_validation` / `test_note`) with the full metric dump

### Held-out test metrics (as shipped)

**Standard sensor, from-depth model** — `checkpoints_flicker_model_test/recurrent_from_depth_eval/note_validation`, 577 samples:

| Metric | Depth (last step) | Velocity |
|---|---|---|
| RMSE | 1.43 × 10⁻³ m | 0.0878 m/s |
| MAE | 1.06 × 10⁻³ m | 0.0630 m/s |
| R² | 0.914 (all steps) | 0.869 |

**Thin sensor, joint model** — `checkpoints_flicker_model_test_thin/recurrent_joint_eval/test_note`, 416 samples:

| Metric | Depth (last step) | Velocity |
|---|---|---|
| RMSE | 9.73 × 10⁻⁴ m | 0.0612 m/s |
| MAE | 8.20 × 10⁻⁴ m | 0.0463 m/s |
| R² | 0.871 (all steps) | 0.933 |

---

## 6. Adapting to new recordings

To evaluate a shipped checkpoint on your own data:

1. Lay out each recording as `mother_path/testNN/{event_raw.aedat4, realtime_robot_data_aug.csv}`.
2. Determine the alignment offset `start_time` for each recording (index of the first 1 ms
   slice that corresponds to row 0 of the CSV). Leave at least `baseline_slices` (default
   10) idle slices before the start for compression trials, or after the end for release
   trials — that is what the `N0` baseline is estimated from.
3. Call `test_trained_flicker_models_on_new_dataset(...)` with your `mother_path`,
   folder list, `start_times`, ROI (`min_x`, `min_y`, `dx`, `dy`), and the checkpoint path.

The ROI must match the one the checkpoint was trained with — `dx`/`dy` set the model's
input resolution. All runs here use `min_x=395, min_y=125, dx=40, dy=40` and
`time_window=1` ms.
