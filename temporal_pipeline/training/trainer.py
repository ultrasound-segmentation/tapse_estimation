import csv
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import wandb

from temporal_pipeline.postprocessing.coordinates_from_heatmaps import (
    center_of_mass_3d,
    argmax_3d,
)

"""class with all the helpers for training"""


def log(message: str) -> None:
    """Print a timestamped line, flushed immediately so it shows up in the
    Slurm log (logs/temporal_training.txt) while the job is running."""
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loss_fn: nn.Module,
        val_loss_fn: nn.Module,
        device: str | torch.device = "cpu",
        scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
        checkpoint_dir: str = "checkpoints",
        model_type: str = "3D_UNet",  # just to understand how outputs should be processed
        wandb: bool = False,
        heatmap_training: bool = False,
        train_dataset=None,
        val_dataset=None,
        heatmap_initial_radius: int | None = None,
        heatmap_radius_step: int = 0,
        heatmap_radius_step_epochs: int = 0,
        heatmap_radius_min: int = 1,
    ):
        self.model = model.to(device)
        self.model_type = model_type
        self.optimizer = optimizer
        self.train_loss_fn = train_loss_fn
        self.val_loss_fn = val_loss_fn
        self.device = device
        self.scheduler = scheduler
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.wandb = wandb
        self.heatmap_training = heatmap_training
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.heatmap_initial_radius = heatmap_initial_radius
        self.heatmap_radius_step = heatmap_radius_step
        self.heatmap_radius_step_epochs = heatmap_radius_step_epochs
        self.heatmap_radius_min = heatmap_radius_min
        self.current_heatmap_radius = heatmap_initial_radius

        self.best_val_loss = float("inf")

        # define the parameters to keep track of during training
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
            "train_distance_loss": [],
            "train_motion_loss": [],
            "val_motion_loss": [],
        }

    # ------------------------------------------------------------------
    # Core loop
    # ------------------------------------------------------------------

    def _adjust_heatmap_radius(self, epoch: int) -> None:
        if not self.heatmap_training:
            return

        if self.train_dataset is None or self.heatmap_initial_radius is None:
            return

        if self.heatmap_radius_step_epochs <= 0:
            return

        steps = (epoch - 1) // self.heatmap_radius_step_epochs
        new_radius = max(
            self.heatmap_radius_min,
            self.heatmap_initial_radius - steps * self.heatmap_radius_step,
        )

        if new_radius != self.current_heatmap_radius:
            self.current_heatmap_radius = new_radius
            if hasattr(self.train_dataset, "set_activation_radius"):
                self.train_dataset.set_activation_radius(new_radius)
            elif hasattr(self.train_dataset, "activation_radius"):
                self.train_dataset.activation_radius = int(new_radius)
            log(f"Heatmap radius adjusted to {new_radius} at epoch {epoch}")

    def _radius_still_shrinking(self) -> bool:
        """True while the heatmap radius curriculum has not reached its minimum."""
        return (
            self.heatmap_training
            and self.heatmap_initial_radius is not None
            and self.heatmap_radius_step > 0
            and self.heatmap_radius_step_epochs > 0
            and self.current_heatmap_radius > self.heatmap_radius_min
        )

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        early_stopping_patience: int | None = None,
    ) -> dict:
        patience_counter = 0
        checkpoint_saved = False

        log(
            f"Start training: {epochs} epochs, {len(train_loader)} train batches, "
            f"{len(val_loader)} val batches, checkpoints in {self.checkpoint_dir}"
        )

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            if self.heatmap_training:
                self._adjust_heatmap_radius(epoch)

            # calculate losses with a progress bar inside the training loop
            train_losses = self._train_one_epoch(
                train_loader, epoch=epoch, total_epochs=epochs
            )

            val_loss = self._evaluate(val_loader)

            # While the heatmap radius is still shrinking the targets change every
            # few epochs, so the validation distance is not comparable across
            # epochs yet. Until the minimum radius is reached:
            #   - the learning rate is not reduced (otherwise it decays to ~0
            #     before the model ever trains on narrow, separable heatmaps)
            #   - no checkpoint is saved and early stopping does not count
            curriculum_running = self._radius_still_shrinking()

            if self.scheduler and not curriculum_running:
                # ReduceLROnPlateau expects a metric; others don't
                if isinstance(
                    self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # save losses on history
            self.history["train_loss"].append(train_losses["loss"])
            self.history["train_distance_loss"].append(train_losses["dist"])
            self.history["train_motion_loss"].append(train_losses["motion"])
            self.history["val_loss"].append(val_loss)

            # best checkpoint and early stopping: only at the final radius
            improved = not curriculum_running and val_loss < self.best_val_loss
            if improved:
                self.best_val_loss = val_loss
                self._save_checkpoint(epoch, val_loss)
                checkpoint_saved = True
                patience_counter = 0
            elif not curriculum_running:
                patience_counter += 1

            # calculate learning rete
            lr = self.optimizer.param_groups[0]["lr"]
            # save lr in history
            self.history["learning_rate"].append(lr)

            # save logs on wandb when enabled
            if self.wandb and wandb.run is not None:
                wandb.log(
                    {
                        "epoch": epoch,
                        "train_loss": train_losses["loss"],
                        "val_loss": val_loss,
                        "learning_rate": lr,
                        "train_distance_loss": train_losses["dist"],
                        "train_motion_loss": train_losses["motion"],
                    }
                )

            # one line per epoch in the log
            epoch_time = time.time() - epoch_start
            gpu_mem = (
                f" | gpu {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
                if torch.cuda.is_available()
                else ""
            )
            radius = (
                f" | radius {self.current_heatmap_radius}"
                if self.heatmap_training
                else ""
            )
            if improved:
                flag = " | best, saved"
            elif curriculum_running:
                flag = " | radius still shrinking (lr fixed, no checkpoint)"
            else:
                flag = f" | no improvement ({patience_counter})"
            log(
                f"Epoch {epoch:>3}/{epochs} | "
                f"train {train_losses['loss']:.4f} "
                f"(dist/mse {train_losses['dist']:.4f}, motion {train_losses['motion']:.4f}) | "
                f"val dist {val_loss:.4f} px | lr {lr:.2e}{radius} | "
                f"{epoch_time:.0f} s{gpu_mem}{flag}"
            )
            self._write_history_csv(epoch, epoch_time)

            # stop if patience is exhausted
            if early_stopping_patience and patience_counter >= early_stopping_patience:
                log(f"Early stopping triggered after {epoch} epochs")
                break

        # training ended before the minimum radius was reached (too few
        # epochs): keep the last model, but say so
        if not checkpoint_saved:
            log(
                f"WARNING: the minimum heatmap radius ({self.heatmap_radius_min}) was "
                f"never reached (radius {self.current_heatmap_radius} at epoch {epoch}). "
                "Saving the last epoch as best.pt; increase --epochs."
            )
            self._save_checkpoint(epoch, val_loss)

        # load the best model after training
        self._load_best_checkpoint()
        return self.history

    # ------------------------------------------------------------------
    # Train / eval steps
    # ------------------------------------------------------------------

    def _train_one_epoch(
        self, loader: DataLoader, epoch: int, total_epochs: int
    ) -> dict:
        self.model.train()
        # total loss
        running_loss = 0.0
        # distance only loss
        train_dist = 0.0
        # motion only loss (difference between frame-by-frame movements)
        train_motion = 0.0

        desc = f"Training Epoch {epoch}/{total_epochs}"
        # the progress bar is only shown in an interactive terminal: in a
        # Slurm log it would fill the file with carriage returns
        with tqdm(
            loader,
            desc=desc,
            unit="batch",
            leave=False,
            disable=not sys.stderr.isatty(),
        ) as pbar:
            for images, masks in pbar:
                images, masks = images.to(self.device), masks.to(self.device)
                self.optimizer.zero_grad()

                # for i in range(32):
                #     print(masks.shape)
                #     img = images[0, 0, i].cpu().numpy()
                #     mask = masks[0, 1, i].cpu().numpy()
                #     visualize_image(img + mask)

                # Forward pass
                outputs = self.model(images)

                if (
                    self.model_type in ["3D_UNet", "echocoder"]
                    and not self.heatmap_training
                ):
                    # Compute center of mass for output masks
                    com_tensor = center_of_mass_3d(
                        outputs, device=self.device, normalize=False
                    ).to(self.device)
                    # Compute the loss
                    loss, loss_breakdown = self.train_loss_fn(com_tensor, masks)
                elif self.heatmap_training:
                    # For heatmap training, use mean squared error plus distance error loss
                    loss, loss_breakdown = self.train_loss_fn(outputs, masks)
                else:
                    raise Exception(
                        "you found a bug? This should never happen, signal it to the developers please"
                    )  # this should never happen

                # Backward pass
                loss.backward()
                self.optimizer.step()
                running_loss += loss.item()

                # save total decomposed loss so as to log it into wandb.
                # In heatmap training the "distance" part is the heatmap MSE
                train_dist += loss_breakdown["mse" if self.heatmap_training else "dist"]
                train_motion += loss_breakdown["motion"]

                pbar.set_postfix(loss=loss.item(), refresh=True)

            # mask = masks[0, 0, 0].detach().cpu().numpy()
            # visualize_image(mask)

            # mask = outputs[0, 0, 0].detach().cpu().numpy()
            # visualize_image(mask)

        # calculate avg decomposed loss
        avg_loss = running_loss / len(loader)
        avg_train_dist = train_dist / len(loader)
        avg_train_motion = train_motion / len(loader)

        losses = {"loss": avg_loss, "dist": avg_train_dist, "motion": avg_train_motion}

        return losses

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0

        for images, masks in loader:

            # put on device
            images, masks = images.to(self.device), masks.to(self.device)

            # for i in range(32):
            #         print(masks.shape)
            #         img = images[0, 0, i].cpu().numpy()
            #         mask = masks[0, 1, i].cpu().numpy()
            #         visualize_image(img + mask)

            # compute outputs
            outputs = self.model(images)

            if (
                self.model_type in ["3D_UNet", "echocoder"]
                and not self.heatmap_training
            ):
                # Compute center of mass for output masks
                com_tensor = center_of_mass_3d(
                    outputs, device=self.device, normalize=False
                ).to(self.device)
                # calculate the loss: for the validation I use the distance loss, that's
                # what I want to minimize
                loss, _ = self.val_loss_fn(com_tensor, masks)
            elif self.heatmap_training:
                # For validation, I prefer using the classic euclidean distance metric
                outputs, _ = argmax_3d(outputs, device=self.device)
                loss, _ = self.val_loss_fn(outputs, masks)
            else:
                raise Exception(
                    "you found a bug? This should never happen, signal it to the developers please"
                )  # this should never happen

            total_loss += loss.item()

        return total_loss / len(loader)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, epoch: int, val_loss: float) -> None:
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
        }
        if self.scheduler:
            state["scheduler_state_dict"] = self.scheduler.state_dict()

        path = self.checkpoint_dir / "best.pt"
        torch.save(state, path)

    def _write_history_csv(self, epoch: int, epoch_time: float) -> None:
        """Append the metrics of this epoch to <checkpoint_dir>/history.csv."""
        path = self.checkpoint_dir / "history.csv"
        new_file = epoch == 1 or not path.exists()
        with open(path, "w" if epoch == 1 else "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(
                    [
                        "epoch",
                        "train_loss",
                        "train_dist_or_mse",
                        "train_motion",
                        "val_dist",
                        "learning_rate",
                        "heatmap_radius",
                        "epoch_seconds",
                    ]
                )
            writer.writerow(
                [
                    epoch,
                    self.history["train_loss"][-1],
                    self.history["train_distance_loss"][-1],
                    self.history["train_motion_loss"][-1],
                    self.history["val_loss"][-1],
                    self.history["learning_rate"][-1],
                    self.current_heatmap_radius if self.heatmap_training else "",
                    round(epoch_time, 1),
                ]
            )

    def _load_best_checkpoint(self) -> None:
        path = self.checkpoint_dir / "best.pt"
        if path.exists():
            state = torch.load(path, map_location=self.device)
            self.model.load_state_dict(state["model_state_dict"])
            log(
                f"Loaded best checkpoint (epoch {state['epoch']}, val loss {state['val_loss']:.4f})"
            )
