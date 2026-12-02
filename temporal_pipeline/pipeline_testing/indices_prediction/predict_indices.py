import argparse
import os

from dotenv import load_dotenv

from temporal_pipeline.pipeline_testing.indices_prediction.prediction_utils import (
    Predictor,
)

load_dotenv()

"""Predict the clinical indices with a trained temporal model.

Works like twod/pipeline_testing/auto_idx_calculation/indices_prediction.py:
the Excel file has a "path" column with the h5 files relative to --h5_dir
(DATASET_PATH in .env), without extension, e.g. "100/P4297P80". The index
columns are filled in and the Excel is saved to --output_path, which can be
analysed with twod/pipeline_testing/auto_idx_calculation/statystical_analysis.py.

Example:

python temporal_pipeline/pipeline_testing/indices_prediction/predict_indices.py \
    --excel_path data/patients.xlsx \
    --output_path data/temporal_results/<run name>/temporal_predictions.xlsx \
    --model_checkpoints temporal_pipeline/runs/<run name>/best.pt \
    --heatmap_method \
    --best_combination --avg_all
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict RV indices from h5 files with a temporal model."
    )
    parser.add_argument(
        "--excel_path",
        type=str,
        required=True,
        help="Excel with a 'path' column listing the acquisitions",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Where to save the Excel with the predictions (default: overwrite --excel_path)",
    )
    parser.add_argument(
        "--h5_dir",
        type=str,
        default=os.getenv("DATASET_PATH"),
        help="Directory with the h5 files (default: DATASET_PATH in .env)",
    )
    parser.add_argument(
        "--model_checkpoints",
        type=str,
        required=True,
        help="Path to the checkpoint (best.pt) of the trained model",
    )
    parser.add_argument(
        "--heatmap_method",
        action="store_true",
        help="The model was trained with --heatmap_training (coordinates from argmax). "
        "Otherwise coordinates are extracted with the center of mass",
    )
    parser.add_argument(
        "--thresh",
        type=float,
        default=None,
        help="Heatmap confidence threshold: predictions with a heatmap maximum "
        "below this value are discarded and interpolated from neighbouring frames",
    )
    parser.add_argument("--unet_initial_channels", type=int, default=16)
    parser.add_argument("--unet_res_units", type=int, default=2)
    parser.add_argument(
        "--window_len",
        type=int,
        default=32,
        help="Number of frames the model receives in input (as in training)",
    )
    # options of the twod index calculation
    parser.add_argument(
        "--filter",
        type=str,
        choices=["kalman", "avg", "none", "both"],
        default="none",
        help="Filter applied to the coordinates before calculating the indices",
    )
    parser.add_argument(
        "--reduction",
        type=str,
        choices=["mean", "max", "min", "median"],
        default="max",
        help="How the indices of multiple heartbeats are combined",
    )
    parser.add_argument(
        "--area_method", type=str, choices=["triangle", "spline"], default="spline"
    )
    parser.add_argument(
        "--best_combination",
        action="store_true",
        help="Use the best filter/reduction per index found for the twod pipeline",
    )
    parser.add_argument(
        "--threshold_avg",
        type=int,
        default=4,
        help="Threshold for the sudden-movement (avg) filter",
    )
    parser.add_argument(
        "--avg_all",
        action="store_true",
        help="With --best_combination: average all heartbeats, and save the "
        "number of heartbeats and frames",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    predictor = Predictor(args)
    predictor.predict_excel(args.excel_path, args.h5_dir, args.output_path)


if __name__ == "__main__":
    main()
