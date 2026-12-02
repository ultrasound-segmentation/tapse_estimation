import os
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from dotenv import load_dotenv
from torch.utils.data import Dataset

from temporal_pipeline.augmentations.augm_3d import apply_transform
from temporal_pipeline.dataloader.preprocessing import (
    resize_or_crop_image_torch,
    apply_lut,
)

load_dotenv()

# names of the sections in division.txt and the split name used in the code
DIVISION_SECTIONS = {"Training:": "train", "Validation:": "val", "Test:": "test"}


# ----------------------------------------------------------------------
# Dataset split
# ----------------------------------------------------------------------


def files_from_division(split, division_txt=None, data_root=None):
    """Return the list of h5 files belonging to a split of division.txt.

    The same division file is used by the twod pipeline, so both pipelines
    are trained/tested on exactly the same patients. The file looks like:

        Validation:
        106/P4299R84.h5
        Test:
        ...
        Training:
        ...

    split: "train", "val" or "test"
    division_txt: path to division.txt (default: DIVISION_TXT_PATH from .env)
    data_root: directory the relative paths refer to (default: DATASET_PATH from .env)
    """
    if split not in DIVISION_SECTIONS.values():
        raise ValueError(f"split must be one of {list(DIVISION_SECTIONS.values())}")

    division_txt = division_txt or os.getenv("DIVISION_TXT_PATH")
    data_root = data_root or os.getenv("DATASET_PATH", "")
    if not division_txt or not os.path.isfile(division_txt):
        raise FileNotFoundError(
            f"Division file not found: {division_txt!r}. Set DIVISION_TXT_PATH in .env"
        )

    files = []
    current = None
    with open(division_txt, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line in DIVISION_SECTIONS:
                current = DIVISION_SECTIONS[line]
                continue
            if current == split:
                path = Path(line)
                if not path.is_absolute():
                    path = Path(data_root) / path
                if not path.is_file():
                    raise FileNotFoundError(f"H5 file not found: {path}")
                files.append(str(path))

    if not files:
        raise ValueError(f"No files found for split '{split}' in {division_txt}")
    return files


def _collect_files(source):
    """Accept either a list of h5 files or (legacy) a directory organised as
    <dir>/<id>/<file>.h5, and return the list of h5 files."""
    if isinstance(source, (list, tuple)):
        return list(source)

    files = []
    for subfolder in sorted(os.listdir(source)):
        if subfolder.startswith("."):
            continue
        for file in sorted(os.listdir(os.path.join(source, subfolder))):
            if not file.startswith("."):
                files.append(os.path.join(source, subfolder, file))
    return files


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------


def moving_average(annotations, window_size):
    """Moving average smoothing of annotations across time.

    annotations: [T, num_keypoints, 2] tensor
    Returns: smoothed annotations of same shape
    """
    if window_size < 2:
        return annotations

    T = annotations.shape[0]
    smoothed = annotations.clone()
    for i in range(T):
        start_idx = max(0, i - window_size // 2)
        end_idx = min(T, i + window_size // 2 + 1)
        smoothed[i] = annotations[start_idx:end_idx].mean(dim=0)
    return smoothed


def annotations_to_activation_maps(annotations, image_size, radius, peak_value):
    """Create per-landmark cone-shaped heatmaps from point annotations.

    annotations: [T, num_keypoints, 2] (x, y)
    image_size: tuple (H, W)
    radius: radius in pixels where the heatmap becomes 0
    peak_value: value at the landmark position

    Returns: [num_keypoints, T, H, W]
    """
    T, num_keypoints, _ = annotations.shape
    H, W = image_size
    device = annotations.device
    dtype = annotations.dtype

    # broadcastable coordinate grid [H, W, 1, 1]
    y_coords = torch.arange(H, device=device, dtype=dtype).view(H, 1, 1, 1)
    x_coords = torch.arange(W, device=device, dtype=dtype).view(1, W, 1, 1)

    # keypoint coordinates [1, 1, T, num_keypoints]; keep the landmark order
    kp_x = annotations[..., 0].reshape(1, 1, T, num_keypoints)
    kp_y = annotations[..., 1].reshape(1, 1, T, num_keypoints)

    dist = torch.sqrt((x_coords - kp_x) ** 2 + (y_coords - kp_y) ** 2)
    activation_maps = torch.clamp(radius - dist, min=0.0)

    # scale so the center is always the peak value
    activation_maps = activation_maps * (float(peak_value) / float(max(radius, 1)))

    return activation_maps.permute(3, 2, 0, 1).contiguous()


def _load_annotated_clip(file_path, start, end):
    """Load frames[start:end] and annotations[start:end] from an annotated h5,
    normalised to [0, 1] and padded/cropped to 256x256.

    Returns: clip [T, H, W], annotations [T, 3, 2]
    """
    with h5py.File(file_path, "r") as h5_file:
        # only the clip is read from disk, not the whole acquisition
        clip_acq = h5_file["frames"][:, :, start:end]
        clip_ann = h5_file["annotations"][start:end]

    clip_acq = torch.from_numpy(clip_acq).float().permute(2, 0, 1)
    clip_ann = torch.from_numpy(clip_ann).float()

    clip_acq = clip_acq - clip_acq.min()
    clip_acq = clip_acq / (clip_acq.max() + 1e-7)

    return resize_or_crop_image_torch(clip_acq, clip_ann)


def clip_starts(n_frames, clip_length):
    """Start indices of clips of clip_length that cover all n_frames.

    Clips are non-overlapping, except the last one which is aligned with the
    end of the video so that no frame is left out.
    """
    if n_frames < clip_length:
        return []
    starts = list(range(0, n_frames - clip_length + 1, clip_length))
    if starts[-1] + clip_length < n_frames:
        starts.append(n_frames - clip_length)
    return starts


# ----------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------


class RandomClipDataset(Dataset):
    """Selects one random clip of clip_length frames per video, so the model
    learns movement patterns. Returns point coordinates as targets.

    files: list of annotated h5 files (see files_from_division) or a directory
        organised as <dir>/<id>/<file>.h5. Each h5 has "frames" and "annotations".
    clip_length: length of the clips to feed to the model
    transform: augmentation version, see temporal_pipeline/augmentations/augm_3d.py
    """

    def __init__(
        self,
        files,
        clip_length=64,
        transform=None,
        smooth_annotations=False,
        smooth_window=3,
    ):
        self.clip_length = clip_length
        self.transform = transform
        self.smooth_annotations = smooth_annotations
        self.smooth_window = smooth_window

        self.video_files = []
        self.video_lengths = []

        for file_path in _collect_files(files):
            with h5py.File(file_path, "r") as h5_file:
                T = h5_file["annotations"].shape[0]

            # only acquisitions with enough frames for one clip are used
            if T >= self.clip_length:
                self.video_lengths.append(T)
                self.video_files.append(file_path)

    def __len__(self):
        return len(self.video_files)

    def _random_clip(self, idx):
        T = self.video_lengths[idx]
        # randint is inclusive: the last valid start is T - clip_length
        start = random.randint(0, T - self.clip_length)
        clip_acq, clip_ann = _load_annotated_clip(
            self.video_files[idx], start, start + self.clip_length
        )

        if self.smooth_annotations:
            clip_ann = moving_average(clip_ann, self.smooth_window)

        if self.transform:
            clip_acq, clip_ann = apply_transform(
                clip_acq, clip_ann, version=self.transform
            )
        return clip_acq, clip_ann

    def __getitem__(self, idx):
        clip_acq, clip_ann = self._random_clip(idx)
        # add the channel dimension: [1, T, H, W]
        return clip_acq.unsqueeze(0), clip_ann


class RandomClipDatasetForActivationMethod(RandomClipDataset):
    """Like RandomClipDataset, but the targets are heatmaps [3, T, H, W]
    centred on each landmark (heatmap training).

    activation_radius: radius in pixels of the heatmaps. It is reduced during
        training by the Trainer through set_activation_radius.
    peak_value: value of the heatmap at the landmark position
    """

    def __init__(
        self,
        files,
        clip_length=64,
        transform=None,
        smooth_annotations=False,
        smooth_window=3,
        activation_radius=100,
        peak_value=100.0,
    ):
        super().__init__(
            files,
            clip_length=clip_length,
            transform=transform,
            smooth_annotations=smooth_annotations,
            smooth_window=smooth_window,
        )
        self.activation_radius = activation_radius
        self.peak_value = float(peak_value)

    def set_activation_radius(self, radius):
        self.activation_radius = int(radius)

    def set_peak_value(self, peak_value):
        self.peak_value = float(peak_value)

    def __getitem__(self, idx):
        clip_acq, clip_ann = self._random_clip(idx)
        heatmaps = annotations_to_activation_maps(
            clip_ann,
            image_size=clip_acq.shape[1:],
            radius=self.activation_radius,
            peak_value=self.peak_value,
        )
        return clip_acq.unsqueeze(0), heatmaps


class ValidationDataset(Dataset):
    """Returns all clips of clip_length that cover each video (see clip_starts).

    files: list of annotated h5 files or a directory (see RandomClipDataset)
    return_heatmaps: if True, return heatmaps instead of point coordinates
    """

    def __init__(
        self,
        files,
        clip_length=64,
        return_heatmaps=False,
        activation_radius=5,
        peak_value=100.0,
    ):
        self.clip_length = clip_length
        self.return_heatmaps = return_heatmaps
        self.activation_radius = activation_radius
        self.peak_value = float(peak_value)

        self.video_files = _collect_files(files)
        self.clip_indices = []  # list of (video_idx, start_frame)

        for vid_idx, video_path in enumerate(self.video_files):
            with h5py.File(video_path, "r") as h5_file:
                T = h5_file["annotations"].shape[0]
            for start in clip_starts(T, self.clip_length):
                self.clip_indices.append((vid_idx, start))

    def set_activation_radius(self, radius):
        self.activation_radius = int(radius)

    def set_peak_value(self, peak_value):
        self.peak_value = float(peak_value)

    def __len__(self):
        return len(self.clip_indices)

    def __getitem__(self, idx):
        vid_idx, start = self.clip_indices[idx]
        clip_acq, clip_ann = _load_annotated_clip(
            self.video_files[vid_idx], start, start + self.clip_length
        )

        if self.return_heatmaps:
            clip_ann = annotations_to_activation_maps(
                clip_ann,
                image_size=clip_acq.shape[1:],
                radius=self.activation_radius,
                peak_value=self.peak_value,
            )

        return clip_acq.unsqueeze(0), clip_ann


class SingleFileClipDataset(Dataset):
    """Clips of a single h5 file, for testing/inference.

    The clips cover every frame of the acquisition (see clip_starts); the start
    frame of each clip is available in self.starts, so overlapping predictions
    can be stitched back together.

    load_from_annotations:
        True  -> read the annotated "frames" and return the "annotations"
                 (to compare predictions with the manual annotations)
        False -> read the raw "tissue/data" with the same preprocessing used to
                 create "frames". Every frame of the acquisition is used (some
                 files have more tissue frames than annotated frames); the
                 returned annotations are NaN.
    """

    def __init__(
        self,
        file_path,
        clip_length=32,
        load_from_annotations=False,
    ):
        self.file_path = file_path
        self.clip_length = clip_length
        self.load_from_annotations = load_from_annotations

        with h5py.File(file_path, "r") as h5_file:
            if load_from_annotations:
                self.total_frames = h5_file["annotations"].shape[0]
            else:
                self.total_frames = h5_file["tissue"]["data"].shape[2]

        self.starts = clip_starts(self.total_frames, self.clip_length)
        if not self.starts:
            raise ValueError(
                f"{file_path} has {self.total_frames} frames, "
                f"fewer than the clip length ({self.clip_length})"
            )

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        start = self.starts[idx]
        end = start + self.clip_length

        if self.load_from_annotations:
            clip_acq, clip_ann = _load_annotated_clip(self.file_path, start, end)
            return clip_acq.unsqueeze(0), clip_ann

        with h5py.File(self.file_path, "r") as h5_file:
            clip_acq = h5_file["tissue"]["data"][:, :, start:end]

        # same preprocessing used when the annotated "frames" were created
        clip_acq = apply_lut(clip_acq.transpose(2, 1, 0)[:, :, ::-1])
        clip_acq = torch.from_numpy(np.ascontiguousarray(clip_acq)).float()
        clip_ann = torch.full((self.clip_length, 3, 2), float("nan"))

        clip_acq = clip_acq - clip_acq.min()
        clip_acq = clip_acq / (clip_acq.max() + 1e-7)

        clip_acq, clip_ann = resize_or_crop_image_torch(clip_acq, clip_ann)
        return clip_acq.unsqueeze(0), clip_ann


if __name__ == "__main__":
    train_files = files_from_division("train")
    dataset = RandomClipDatasetForActivationMethod(train_files, clip_length=32)
    print(f"Number of videos: {len(dataset)}")
    x, y = dataset[0]
    print(f"Clip shape: {x.shape}, target shape: {y.shape}")
