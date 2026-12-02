"""Illustrative videos for the twod pipeline: echo with predicted landmarks,
predicted vs manual indices, and the ECG with the ED/ES frames that the index
calculation used. One video per acquisition in --excel_path.

The model options default to the ones in inference.sh, so the values in the
video are the ones of the twod inference.

python twod/pipeline_testing/visual_analysis/video_illustrative.py
"""

import argparse
import os

import h5py
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

from twod.dataloader.preprocessing import (
    apply_lut,
    resize_or_crop_image_np_nokeypoints,
)
from twod.models.models import Unet
from twod.pipeline_testing.auto_idx_calculation.indices_prediction import (
    predict_indices,
)
from twod.pipeline_testing.visual_analysis.video_illustrative_utils import (
    create_video,
    load_manual,
    run_recorded,
    table_values,
)

load_dotenv()


def load_images(h5_path):
    """The frames as predict_indices sees them (two_dimensional preprocessing)."""
    with h5py.File(h5_path, "r") as f:
        images = f["tissue"]["data"][()]
    images = apply_lut(images.transpose(2, 1, 0)[:, :, ::-1])
    return resize_or_crop_image_np_nokeypoints(images)


def parse_args():
    parser = argparse.ArgumentParser(description="twod illustrative videos")
    parser.add_argument("--excel_path", default="data/patients.xlsx")
    parser.add_argument("--h5_dir", default=os.getenv("DATASET_PATH"))
    parser.add_argument("--manual_excel", default=os.getenv("GROUND_TRUTH_EXCEL"))
    parser.add_argument("--output_dir", default="data/twod_results/illustrated_video")
    parser.add_argument("--model_path", default="twod/runs/resnet_run/best_model.pth")
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--filters", type=int, default=8)
    parser.add_argument("--residuals", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.875)
    parser.add_argument("--area_method", default="spline")
    parser.add_argument(
        "--ids", type=int, nargs="*", help="Only these patient ids (default: all)"
    )
    parser.add_argument("--loops", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Unet(
        depth=args.depth, start_filts=args.filters, num_residuals=args.residuals
    ).to(device)
    model.load_state_dict(
        torch.load(args.model_path, map_location=device)["model_state_dict"]
    )
    model.eval()

    manual = load_manual(args.manual_excel)
    acquisitions = pd.read_excel(args.excel_path).dropna(subset=["id", "path"])

    for _, row in acquisitions.iterrows():
        patient = int(row["id"])
        if args.ids and patient not in args.ids:
            continue
        h5_path = os.path.join(args.h5_dir, str(row["path"]) + ".h5")
        print(f"Processing: {h5_path}")

        try:
            # same call and options as inference.sh
            with torch.no_grad():
                record, auto = run_recorded(
                    lambda: predict_indices(
                        model,
                        h5_path,
                        device=device,
                        threshold=args.threshold,
                        two_dimensional=True,
                        area_method=args.area_method,
                        best_combination=True,
                        avg_all=True,
                    )
                )
            create_video(
                load_images(h5_path),
                record,
                table_values(
                    auto, manual.loc[patient] if patient in manual.index else None
                ),
                os.path.join(args.output_dir, f"{patient}.mp4"),
                title=f"Patient {patient} - twod",
                loops=args.loops,
            )
        except Exception as e:
            print(f"Error processing {patient}: {e}")


if __name__ == "__main__":
    main()
