# Temporal (2D+T) pipeline – status report before starting

This document describes the state of `temporal_pipeline/` as it was inherited from the
previous student, *before* we made any changes. It lists what works, what is broken, and
what we decided to change. The fixes themselves are tracked in git on the
`19-temporal-pipeline` branch.

## 1. What the pipeline is supposed to do

Instead of predicting landmarks frame-by-frame (the `twod` pipeline), a 3D network
(MONAI 3D U-Net, or a ResNet3D encoder-decoder called `echocoder`) receives a clip of
`N` consecutive frames (default 32, shape `[1, N, 256, 256]`) and outputs one map per
landmark per frame (`[3, N, 256, 256]`). The three landmarks are the same as in `twod`:
free-wall tricuspid annulus, septal tricuspid annulus and RV apex.

Coordinates are extracted from the output maps, and clinical indices (TAPSE, RVFAC, RV
strain, diameters, areas) are computed per heartbeat using the ECG.

```
H5 file (frames, annotations, tissue, ecg)
   │
   ├─ training:   random N-frame clips  ─► 3D U-Net ─► maps ─► loss
   │
   └─ inference:  all N-frame clips     ─► 3D U-Net ─► maps ─► (x, y) per frame
                                                              │
                                          ECG R-peaks ─► per-beat indices ─► Excel
                                                                              │
                                                       statystical_analysis.py (Bland–Altman)
```

### Two training modes

| Mode | Flag | Target the network learns | How coordinates are extracted | Loss |
|------|------|---------------------------|-------------------------------|------|
| **Heatmap** (chosen) | `--heatmap_training` | A "cone" heatmap centred on the annotated point, peak value 100, radius shrinking during training (100 px → 5 px) | `argmax` – the brightest pixel of each map | MSE on heatmaps + motion loss on soft-argmax coordinates |
| Coordinate / center-of-mass | *(default before)* | No explicit target map; the network output is free | Thresholded **center of mass** of each map (weighted average of pixel positions of the brightest ~10 % pixels) | Euclidean distance between center of mass and annotation + motion loss |

In the **center-of-mass mode** the network is never told what the map should look like.
Only the resulting point matters, and the loss is the distance in pixels. This is how the
`twod` pipeline works. In the **heatmap mode** the network is told explicitly what the map
should look like, which according to the previous student gives more stable training. The
inference code was only written for the heatmap mode, so that is the mode we use. The
center-of-mass mode is kept available.

## 2. Smoke test

A CPU test on one patient file from
`/cluster/projects/vc/data/mic/closed/ST_OLAVS_RV/2D/hdf` showed that the core works:
the dataset classes, the 3D U-Net, the coordinate extraction (`center_of_mass_3d`,
`argmax_3d`) and both losses run and produce the right shapes. The raw H5 files already
contain `frames` `(256, 256, T)` and `annotations` `(T, 3, 2)`, which is exactly what the
temporal datasets need. The problems are in the code *around* the core.

## 3. Findings

### Blockers (the pipeline cannot run)

| # | Problem | Where |
|---|---------|-------|
| B1 | Training expects `data/final_reviewed_dataset_for_3d/{train,val,test}/<id>/<file>.h5`, which does not exist. The data and the split (`division.txt`) exist, but in a different form. | `training/temporal_train.py`, `dataloader/data_prep.py` |
| B2 | Index prediction needs a `test_dicom/` folder, only to read patient ID and acquisition date. We have no DICOMs on the cluster; `twod` gets this from `data/patients.xlsx`. | `pipeline_testing/indices_prediction/prediction_utils.py` |
| B3 | Inference only collects coordinates when `--heatmap_method` is set; otherwise `torch.cat([])` crashes. No `torch.no_grad()` → unnecessary GPU memory. | `prediction_utils.py::inference` |
| B4 | No sbatch scripts for the temporal pipeline (root scripts only run `twod`). | – |
| B5 | Heatmap validation crashes: `argmax_3d` returns `(coords, max_values)`, but the whole tuple was passed to the loss. Training with `--heatmap_training` stops after the first epoch. Same bug in `save_predictions.py`. | `trainer.py::_evaluate`, `visual_analysis/save_predictions.py` |
| B6 | Testing scripts expect `test_dicom/` + `test_hdf5/<id>_interpolated.h5` folders that do not exist. `save_predictions.py` also misses `import os`. | `visual_analysis/*.py` |

### Bugs

| # | Problem | Where |
|---|---------|-------|
| G1 | Off-by-one: `randint(0, T - clip_length - 1)` crashes when `T == clip_length` and never samples the last frame. | `data_prep.py::RandomClipDataset` |
| G2 | Validation and inference cut each video in non-overlapping clips (`T // clip_length`) and drop the remaining frames (up to 31 frames, i.e. possibly a whole heartbeat). | `data_prep.py::ValidationDataset`, `SingleFileClipDataset` |
| G3 | In heatmap mode the trainer prints the loss breakdown every batch and logs distance/motion losses as always 0. | `training/trainer.py` |
| G4 | 9 of 51 files have more frames in `tissue/data` than annotated `frames` (e.g. patient 106: 144 vs 63). Inference counted clips from the *annotations*, so only the annotated part of these acquisitions was predicted. (Checked: the inference preprocessing of `tissue/data` reproduces `frames` exactly, so the model sees the same kind of images in training and inference.) | `data_prep.py::SingleFileClipDataset` |
| G5 | `data/patients.xlsx` already contains the twod predictions (the twod inference writes into it). An acquisition that failed in the temporal inference would silently keep the twod values. | `prediction_utils.py` |
| G6 | `statystical_analysis.py` always writes to `data/results/`, so analysing temporal predictions would overwrite the twod results. | `twod/.../statystical_analysis.py` |
| G7 | The 3D U-Net halves the time dimension 4 times: `--window_len` must be a multiple of 16, otherwise an unclear MONAI error. | `temporal_train.py` |
| G8 | Dead/broken code: toy example in `trainer.py` (`loss_fn=` argument that does not exist), `preprocessing.py` calls a non-existent `create_numpy_dataset()`. | – |

### Hardcoded paths (previous student's machines)

| File | Path |
|------|------|
| `utils/manual_labeling.py` | `D:\mmissana\data\RV_PATIENTS\...` |
| `utils/interpolate_annotations.py` | `D:\mmissana\data\RV_PATIENTS\...` |
| `utils/video_creation.py` | `D:\mmissana\results_video.mp4` |
| `pipeline_testing/indices_prediction/predict_indices.py` | `/Users/mmissana/Desktop/...` (usage example) |
| `dataloader/data_prep.py`, `training/temporal_train.py` | `data/final_reviewed_dataset...` |
| `utils/extract_slices*.py` | broken imports (`from utils.plot ...`); also need `cupy`, which is not installed |
| `utils/interpolate_annotations.py` | wrote its output *next to the input files*, i.e. into the shared dataset folder |

### Duplication

`prediction_utils.py` contains its own copy of `RVCalculator` and of the Pan-Tompkins
R-peak detector. `twod` has its own versions. Using two implementations makes the
comparison between pipelines unfair.

## 4. Decisions

| Question | Decision |
|----------|----------|
| How to get the train/val/test split? | Read `DIVISION_TXT_PATH` + `DATASET_PATH` from `.env` directly (same split as `twod`). No copying, no symlink folders. |
| Training mode | Heatmap (default in the sbatch script). Center-of-mass mode kept. |
| Hardcoded paths | Replace with `.env` variables (`DATASET_PATH`, `DIVISION_TXT_PATH`, `GROUND_TRUTH_EXCEL`, …) or CLI arguments. |
| Unused utils (labeling, slices, video) | Keep, but fix their paths/imports. |
| Index calculation | Reuse `twod/pipeline_testing/auto_idx_calculation/indices_calculation.py` and `twod/postprocessing/pan_tompkins.py`. |
| Patient metadata at inference | `data/patients.xlsx` (like `twod`), no DICOM. |
| Tail frames at inference | Sliding window: the last clip is aligned with the end of the video, so every frame gets a prediction. |

## 5. Plan

1. **Training runs** – division-based datasets, off-by-one fix, trainer logging, sbatch script.
2. **Testing** – per-frame landmark distance on the test split.
3. **Indices** – inference over full videos, twod index calculation, Excel with the same
   columns as `twod` so `statystical_analysis.py` works unchanged.
4. **Cleanup** – paths of unused utils, readme.

## 6. Status after the fixes

All runs below were smoke tests on CPU (tiny model, 1–2 epochs), so they show that
the code runs end to end, not that the results are good. A real training run on
Idun is the next step.

| Finding | Fix |
|---------|-----|
| B1 | `files_from_division()` in `dataloader/data_prep.py` reads `DIVISION_TXT_PATH` + `DATASET_PATH`. Verified: 36 train / 5 val files. |
| B2, G5 | `predict_indices.py` reads an Excel with a `path` column (`data/patients.xlsx`, like twod), clears the index columns first and writes to `--output_path` (`data/patients.xlsx` is only read). |
| B3, G2, G4 | `Predictor.predict_coordinates()`: sliding window over every `tissue` frame (last clip aligned with the end), `torch.no_grad()`, heatmap (argmax) and center-of-mass modes, optional confidence threshold with interpolation of discarded frames. |
| B4 | `temporal_pipeline/training.sh`, `testing.sh`, `inference.sh`. |
| B5 | Tuple unpacked in `trainer.py` and `save_predictions.py`. |
| B6 | Testing scripts use `--split test` of `division.txt`. |
| G1 | `randint(0, T - clip_length)`. |
| G3 | No per-batch print; heatmap MSE/motion losses logged. |
| G6 | `--save_path` option (default unchanged `data/results/`); temporal results go to `data/temporal_results/`. |
| G7 | Clear error message. |
| G8 | Removed. |
| Paths | Hardcoded paths replaced by `.env` variables or required CLI arguments. Scripts that write files never write into the dataset folder. |
| Duplication | twod's `predict_indices` was split into model inference + `indices_from_coordinates()`, which the temporal pipeline now calls. Verified: twod output is bit-identical before/after on patient 100 for 3 option combinations. The temporal copy of `RVCalculator`/Pan-Tompkins was removed. |

### Still open

- **Early stopping vs. radius curriculum**: the radius shrinks every 20 epochs (100 → 5
  takes 380 epochs, more than the 300 epochs default) and early stopping patience is 20.
  Validation uses the argmax distance, which should be fairly independent of the radius,
  but check in the first real run that training does not stop too early.
- **Checkpoints do not store the architecture**: `--unet_initial_channels`,
  `--unet_res_units` and `--window_len` must be passed with the same values in
  training, testing and inference (they are in the sbatch scripts).
- `utils/extract_slices*.py` need `cupy` (not in `requirements.txt`); they are only for
  slicing 3D volumes and not needed for the 2D+T pipeline.
- twod (not changed): `twod/.../indices_prediction.py::main` only works with
  `--best_combination --avg_all` (otherwise it unpacks a single array into 3 values).
  `inference.sh` uses these flags, so it does not show up now.
