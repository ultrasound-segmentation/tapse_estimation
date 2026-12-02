import argparse
import os

import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader

from temporal_pipeline.dataloader.data_prep import (
    ValidationDataset,
    files_from_division,
)
from temporal_pipeline.models.models import UNet3D
from temporal_pipeline.postprocessing.coordinates_from_heatmaps import (
    center_of_mass_3d,
    argmax_3d,
)
from temporal_pipeline.utils.plot import save_image

load_dotenv()

""" this code is used to save the images from a split of division.txt with the
predictions on them, in a folder. Very useful for fast visualization"""


# TODO: add thresholding to this.
def parse_args():
    parser = argparse.ArgumentParser(
        description="test the trained model and save the images with predictions"
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        required=True,
        help="path to the checkpoints of the model",
    )
    parser.add_argument(
        "--heatmap_method",
        action="store_true",
        help="if the  model was trained with the heatmap method",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        required=True,
        help="path were you want the images to be saved",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="split of division.txt to visualise",
    )
    parser.add_argument(
        "--division_txt",
        type=str,
        default=os.getenv("DIVISION_TXT_PATH"),
        help="division.txt (default: DIVISION_TXT_PATH in .env)",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=os.getenv("DATASET_PATH"),
        help="directory with the h5 files (default: DATASET_PATH in .env)",
    )
    parser.add_argument(
        "--unet_initial_channels",
        type=int,
        default=16,
        help="number of filters in the first layer of the UNet",
    )
    parser.add_argument(
        "--unet_res_units",
        type=int,
        default=2,
        help="number of residual units the UNet",
    )
    parser.add_argument(
        "--window_len",
        type=int,
        default=32,
        help="number of frames the model receives in input",
    )

    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()

    files = files_from_division(args.split, args.division_txt, args.data_root)
    test_dataset = ValidationDataset(
        files, clip_length=args.window_len, return_heatmaps=False
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    os.makedirs(args.save_path, exist_ok=True)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("Using device:", device)

    model = UNet3D(
        device=device,
        initial_channels=args.unet_initial_channels,
        num_res_units=args.unet_res_units,
    )
    model.load_state_dict(
        torch.load(args.checkpoints, map_location=device)["model_state_dict"]
    )
    model.eval()

    for images, masks in test_loader:
        images = images.to(device)
        outputs = model(images)

        if args.heatmap_method:
            com_tensor, _ = argmax_3d(outputs, device=device)
        else:
            com_tensor = center_of_mass_3d(outputs, device=device, normalize=False)

        for i, im in enumerate(images[0, 0]):
            points = [tuple(com_tensor[0, i, lm].cpu().tolist()) for lm in range(3)]
            # TODO: add the ground truth coordinates too
            save_image(im.cpu().numpy(), points=points, save_folder=args.save_path)


if __name__ == "__main__":
    main()
