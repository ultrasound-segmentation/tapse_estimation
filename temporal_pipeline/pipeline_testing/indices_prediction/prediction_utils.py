import os

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from temporal_pipeline.dataloader.data_prep import SingleFileClipDataset
from temporal_pipeline.models.models import UNet3D
from temporal_pipeline.postprocessing.coordinates_from_heatmaps import (
    argmax_3d,
    center_of_mass_3d,
)
from twod.pipeline_testing.auto_idx_calculation.indices_prediction import (
    indices_from_coordinates,
)

# same columns, in the same order, as the twod pipeline, so that
# statystical_analysis.py can be used on the output of both pipelines
INDEX_COLUMNS = [
    "tapsefw",
    "tapsesep",
    "rvfac",
    "rvad",
    "rvas",
    "rvldfw",
    "rvldsep",
    "rvlsfw",
    "rvlssep",
    "tadd",
    "tasd",
    "rvldmid",
    "rvlsmid",
    "rvlsffw",
    "rvlsfglobal",
    "rvlsfsep",
    "rvlsfmid",
]


def interpolate_nan_coordinates(coords):
    """Linearly interpolate (over time) the frames where a landmark is NaN,
    e.g. because the model confidence was below the threshold.

    coords: np.ndarray [T, 3, 2]
    """
    coords = coords.copy()
    t = np.arange(len(coords))
    for lm in range(coords.shape[1]):
        for ax in range(coords.shape[2]):
            values = coords[:, lm, ax]
            valid = ~np.isnan(values)
            if not valid.any():
                raise ValueError(f"No confident prediction for landmark {lm}")
            coords[:, lm, ax] = np.interp(t, t[valid], values[valid])
    return coords


class Predictor:
    """Runs a trained temporal model on full acquisitions and computes the
    clinical indices with the twod index calculation.

    args needs: model_checkpoints, heatmap_method, unet_initial_channels,
    unet_res_units, window_len and, for the indices, the twod options
    (filter, reduction, area_method, best_combination, threshold_avg, avg_all)
    """

    def __init__(self, args):
        self.args = args

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        print("Using device:", self.device)

        self.model = UNet3D(
            device=self.device,
            initial_channels=self.args.unet_initial_channels,
            num_res_units=self.args.unet_res_units,
        )
        self.model.load_state_dict(
            torch.load(self.args.model_checkpoints, map_location=self.device)[
                "model_state_dict"
            ]
        )
        self.model.eval()

    @torch.no_grad()
    def predict_coordinates(self, file_path, load_from_annotations=False):
        """Predict the landmark coordinates for every frame of an h5 file.

        load_from_annotations: use the annotated "frames" and also return the
            manual annotations (for testing). Otherwise every frame of
            "tissue/data" is used.

        Returns (numpy):
            coords [T, 3, 2] pixel coordinates (x, y)
            maxima [T, 3] heatmap maximum per landmark (model confidence);
                   NaN when the model was not trained with heatmaps
            gt     [T, 3, 2] manual annotations (NaN if not loaded)
        """
        dataset = SingleFileClipDataset(
            file_path,
            clip_length=self.args.window_len,
            load_from_annotations=load_from_annotations,
        )
        loader = DataLoader(dataset, batch_size=1, shuffle=False)

        T = dataset.total_frames
        coords = np.full((T, 3, 2), np.nan)
        maxima = np.full((T, 3), np.nan)
        gt = np.full((T, 3, 2), np.nan)
        filled = np.zeros(T, dtype=bool)

        for start, (images, annotations) in zip(dataset.starts, loader):
            outputs = self.model(images.to(self.device))

            if self.args.heatmap_method:
                # brightest pixel of each heatmap; its value is the confidence
                clip_coords, clip_max = argmax_3d(outputs, device=self.device)
                clip_max = clip_max[0].permute(1, 0).cpu().numpy()  # [L, 3]
            else:
                clip_coords = center_of_mass_3d(outputs, device=self.device)
                clip_max = np.full((self.args.window_len, 3), np.nan)
            clip_coords = clip_coords[0].cpu().numpy()  # [L, 3, 2]

            # clips only overlap at the end of the video: keep the frames
            # that were not predicted yet
            frames = np.arange(start, start + self.args.window_len)
            new = ~filled[frames]
            coords[frames[new]] = clip_coords[new]
            maxima[frames[new]] = clip_max[new]
            gt[frames[new]] = annotations[0].numpy()[new]
            filled[frames] = True

        return coords, maxima, gt

    def predict_indices(self, file_path):
        """Predict the clinical indices of one h5 acquisition.

        Returns what twod's indices_from_coordinates returns: an array with the
        17 indices, or (n_heartbeats, n_frames, indices) with --avg_all.
        """
        with h5py.File(file_path, "r") as f:
            images_times = f["tissue"]["times"][()]
            ecg = f["ecg"]["ecg_data"][()]
            ecg_times = f["ecg"]["ecg_times"][()]
            pixelsize = f["tissue"]["pixelsize"][()]

        coords, maxima, _ = self.predict_coordinates(file_path)

        # discard low-confidence predictions and fill them in from the neighbours
        if self.args.thresh is not None and self.args.heatmap_method:
            coords[maxima < self.args.thresh] = np.nan
            coords = interpolate_nan_coordinates(coords)

        return indices_from_coordinates(
            coords,
            images_times,
            ecg,
            ecg_times,
            pixelsize,
            apply_filter=self.args.filter,
            reduction=self.args.reduction,
            area_method=self.args.area_method,
            best_combination=self.args.best_combination,
            threshold_sudden=self.args.threshold_avg,
            avg_all=self.args.avg_all,
        )

    def predict_excel(self, excel_path, h5_dir, output_path=None):
        """Fill the index columns of an Excel file with a "path" column
        (e.g. data/patients.xlsx, same format as the twod pipeline).
        Each path is relative to h5_dir, without the .h5 extension.
        """
        df = pd.read_excel(excel_path)
        if "path" not in df.columns:
            raise ValueError("Excel file must contain a 'path' column.")

        # start from empty columns: the input Excel may already contain values
        # (e.g. data/patients.xlsx is filled in place by the twod inference),
        # which must not end up in the output when a file fails
        for col in INDEX_COLUMNS + ["N heartbeats", "N frames"]:
            df[col] = np.nan

        for row, path in df["path"].dropna().items():
            file_path = os.path.join(h5_dir, str(path) + ".h5")
            print(f"Processing: {file_path}")

            try:
                result = self.predict_indices(file_path)
            except Exception as e:
                print(f"Error processing {path}: {e}")
                continue

            if isinstance(result, tuple):
                n_heartbeats, n_frames, indices = result
                df.at[row, "N heartbeats"] = n_heartbeats
                df.at[row, "N frames"] = n_frames
            else:
                indices = result

            for i, col in enumerate(INDEX_COLUMNS):
                df.at[row, col] = indices[i]

        output_path = output_path or excel_path
        df.to_excel(output_path, index=False)
        print(f"Predictions saved to {output_path}")
        return df
