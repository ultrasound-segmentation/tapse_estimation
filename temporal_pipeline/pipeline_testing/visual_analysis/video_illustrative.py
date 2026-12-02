"""Illustrative videos for the temporal pipeline: echo with predicted landmarks,
predicted vs manual indices, and the ECG with the ED/ES frames that the index
calculation used. One video per acquisition in --excel_path.

The options default to the ones in temporal_pipeline/inference.sh, so the
values in the video are the ones of the temporal inference.

python temporal_pipeline/pipeline_testing/visual_analysis/video_illustrative.py \
    --model_checkpoints temporal_pipeline/runs/<run name>/best.pt \
    --output_dir data/temporal_results/<run name>/illustrated_video
"""

import argparse
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from temporal_pipeline.dataloader.data_prep import SingleFileClipDataset
from temporal_pipeline.pipeline_testing.indices_prediction import prediction_utils
from temporal_pipeline.pipeline_testing.indices_prediction.prediction_utils import (
    Predictor,
)
from twod.pipeline_testing.visual_analysis.video_illustrative_utils import (
    create_video,
    load_manual,
    run_recorded,
    table_values,
)

load_dotenv()


def load_images(h5_path, window_len):
    """Every frame as the temporal model sees it, stitched like
    Predictor.predict_coordinates does."""
    dataset = SingleFileClipDataset(h5_path, clip_length=window_len)
    images = None
    filled = np.zeros(dataset.total_frames, dtype=bool)
    for idx, start in enumerate(dataset.starts):
        clip = dataset[idx][0][0].numpy()  # [L, H, W]
        if images is None:
            images = np.zeros((dataset.total_frames, *clip.shape[1:]), clip.dtype)
        frames = np.arange(start, start + window_len)
        new = ~filled[frames]
        images[frames[new]] = clip[new]
        filled[frames] = True
    return images


def parse_args():
    parser = argparse.ArgumentParser(description="temporal illustrative videos")
    parser.add_argument("--model_checkpoints", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--excel_path", default="data/patients.xlsx")
    parser.add_argument("--h5_dir", default=os.getenv("DATASET_PATH"))
    parser.add_argument("--manual_excel", default=os.getenv("GROUND_TRUTH_EXCEL"))
    parser.add_argument("--title", default="temporal", help="Shown in the video")
    # model options, as in inference.sh
    parser.add_argument("--no_heatmap_method", action="store_true")
    parser.add_argument("--thresh", type=float, default=None)
    parser.add_argument("--window_len", type=int, default=32)
    parser.add_argument("--unet_initial_channels", type=int, default=16)
    parser.add_argument("--unet_res_units", type=int, default=2)
    parser.add_argument("--area_method", default="spline")
    parser.add_argument(
        "--ids", type=int, nargs="*", help="Only these patient ids (default: all)"
    )
    parser.add_argument("--loops", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    predictor = Predictor(
        SimpleNamespace(
            model_checkpoints=args.model_checkpoints,
            heatmap_method=not args.no_heatmap_method,
            thresh=args.thresh,
            window_len=args.window_len,
            unet_initial_channels=args.unet_initial_channels,
            unet_res_units=args.unet_res_units,
            # index calculation, as in inference.sh
            filter="none",
            reduction="max",
            area_method=args.area_method,
            best_combination=True,
            threshold_avg=4,
            avg_all=True,
        )
    )

    manual = load_manual(args.manual_excel)
    acquisitions = pd.read_excel(args.excel_path).dropna(subset=["id", "path"])

    for _, row in acquisitions.iterrows():
        patient = int(row["id"])
        if args.ids and patient not in args.ids:
            continue
        h5_path = os.path.join(args.h5_dir, str(row["path"]) + ".h5")
        print(f"Processing: {h5_path}")

        try:
            record, auto = run_recorded(
                lambda: predictor.predict_indices(h5_path), prediction_utils
            )
            create_video(
                load_images(h5_path, args.window_len),
                record,
                table_values(
                    auto, manual.loc[patient] if patient in manual.index else None
                ),
                os.path.join(args.output_dir, f"{patient}.mp4"),
                title=f"Patient {patient} - {args.title}",
                loops=args.loops,
            )
        except Exception as e:
            print(f"Error processing {patient}: {e}")


if __name__ == "__main__":
    main()
