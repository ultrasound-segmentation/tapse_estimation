"""
Foundation-model backbones for 2D landmark heatmap prediction.

EchoCLIPUNet
------------
Encoder: the image tower of EchoCLIP (Christensen et al., "Vision-language
foundation model for echocardiogram interpretation", Nature Medicine 2024),
a ConvNeXt-Base trained contrastively on ~1M echocardiography videos paired
with cardiologist reports. Weights: https://huggingface.co/mkaichristensen/echo-clip
(MIT license).

Decoder: a U-Net style decoder with skip connections from the four ConvNeXt
stages (strides 4, 8, 16, 32) plus two shallow full/half-resolution skips
computed directly from the input image, which recover the precise spatial
detail that is lost in the stride-4 ConvNeXt stem.

The model has the same interface as ``models.models.Unet``:
    input  (B, 1, H, W) grayscale in [0, 1], H and W divisible by 32
    output (B, 3, H, W) one un-normalised heatmap per landmark
so the existing center_of_mass + OrderedDistanceLoss pipeline works unchanged.
Grayscale -> 3 channels and CLIP mean/std normalisation happen inside forward().
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

ECHOCLIP_REPO = "mkaichristensen/echo-clip"
ECHOCLIP_FILE = "open_clip_pytorch_model.bin"
ECHOCLIP_TIMM_NAME = "convnext_base"
# open_clip preprocess_cfg of echo-clip (standard CLIP constants)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def load_echoclip_visual_state_dict(weights_path=None):
    """
    Return the state dict of EchoCLIP's timm ConvNeXt trunk.

    Resolution order for the checkpoint file:
      1. ``weights_path`` argument
      2. ``ECHOCLIP_WEIGHTS`` environment variable
      3. Hugging Face hub cache / download (honours HF_HUB_OFFLINE=1)
    """
    weights_path = weights_path or os.getenv("ECHOCLIP_WEIGHTS")
    if not weights_path:
        from huggingface_hub import hf_hub_download

        weights_path = hf_hub_download(ECHOCLIP_REPO, ECHOCLIP_FILE)

    print(f"Loading EchoCLIP weights from {weights_path}")
    full_sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    if "state_dict" in full_sd:
        full_sd = full_sd["state_dict"]

    prefix = "visual.trunk."
    trunk_sd = {k[len(prefix) :]: v for k, v in full_sd.items() if k.startswith(prefix)}
    if not trunk_sd:
        raise RuntimeError(
            f"No '{prefix}*' keys found in {weights_path}; "
            f"first keys: {list(full_sd)[:5]}"
        )
    return trunk_sd


class ConvBlock(nn.Sequential):
    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    """Bilinear x2 upsample, concatenate skip, ConvBlock."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class EchoCLIPUNet(nn.Module):
    def __init__(
        self,
        out_channels=3,
        pretrained=True,
        freeze_encoder=False,
        weights_path=None,
        drop_path_rate=0.1,
    ):
        super().__init__()
        import timm

        # Same architecture open_clip builds for echo-clip's vision tower, so the
        # 'visual.trunk.*' weights map 1:1 onto this module.
        self.encoder = timm.create_model(
            ECHOCLIP_TIMM_NAME,
            pretrained=False,
            num_classes=0,
            drop_path_rate=drop_path_rate,
        )
        if pretrained:
            trunk_sd = load_echoclip_visual_state_dict(weights_path)
            result = self.encoder.load_state_dict(trunk_sd, strict=False)
            # Only the (unused) classifier head may be missing/unexpected; every
            # stem/stage weight must have been loaded, otherwise fail loudly.
            bad_missing = [k for k in result.missing_keys if not k.startswith("head")]
            if bad_missing:
                raise RuntimeError(f"EchoCLIP weights missing for: {bad_missing[:10]}")
            print(
                f"EchoCLIP encoder loaded: {len(trunk_sd)} tensors, "
                f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
            )

        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        enc_ch = [
            f["num_chs"]
            for f in self.encoder.feature_info
            if f["module"].startswith("stages")
        ]  # convnext_base -> [128, 256, 512, 1024]
        assert len(enc_ch) == 4, f"Unexpected ConvNeXt feature_info: {enc_ch}"

        # shallow skips straight from the image (full and half resolution)
        self.skip_full = ConvBlock(1, 16)
        self.skip_half = nn.Sequential(nn.MaxPool2d(2), ConvBlock(16, 32))

        self.up3 = UpBlock(enc_ch[3], enc_ch[2], 256)  # 1/32 -> 1/16
        self.up2 = UpBlock(256, enc_ch[1], 128)  # 1/16 -> 1/8
        self.up1 = UpBlock(128, enc_ch[0], 64)  # 1/8  -> 1/4
        self.up0 = UpBlock(64, 32, 32)  # 1/4  -> 1/2
        self.upf = UpBlock(32, 16, 16)  # 1/2  -> 1/1
        self.head = nn.Conv2d(16, out_channels, kernel_size=1)

        self.register_buffer(
            "clip_mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "clip_std", torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False
        )

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()  # no stochastic depth on a frozen encoder
        return self

    def encode(self, x):
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.clip_mean) / self.clip_std
        x = self.encoder.stem(x)
        feats = []
        for stage in self.encoder.stages:
            x = stage(x)
            feats.append(x)
        return feats

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected input shape (B, 1, H, W), got {tuple(x.shape)}")
        if x.shape[-1] % 32 or x.shape[-2] % 32:
            raise ValueError(f"H and W must be divisible by 32, got {tuple(x.shape)}")

        s_full = self.skip_full(x)
        s_half = self.skip_half(s_full)
        f0, f1, f2, f3 = self.encode(x)

        d = self.up3(f3, f2)
        d = self.up2(d, f1)
        d = self.up1(d, f0)
        d = self.up0(d, s_half)
        d = self.upf(d, s_full)
        return self.head(d)


SUPPORTED_MODELS = ("monai_U-Net", "echoclip_unet")


def build_model(name, depth=6, start_filts=8, num_residuals=0, dropout=0.0, **kwargs):
    """
    Construct a landmark heatmap model by name. Used by training, testing and
    inference so they always build the same architecture.

    For inference/testing pass pretrained=False for echoclip_unet: all encoder
    weights come from the fine-tuned checkpoint, so no download is needed.
    """
    if name == "monai_U-Net":
        from twod.models.models import Unet

        return Unet(
            depth=depth,
            start_filts=start_filts,
            num_residuals=num_residuals,
            dropout=dropout,
        )
    if name == "echoclip_unet":
        return EchoCLIPUNet(**kwargs)
    raise ValueError(f"Unknown model '{name}'. Supported: {SUPPORTED_MODELS}")
