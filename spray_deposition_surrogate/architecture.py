"""Selected CAE, parameter network, density transform, and legacy preview palette."""

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

PHYSICAL_FEATURE_NAMES = [
    "flight_height_m",
    "flight_speed_mps",
    "wind_speed_mps",
    "wind_direction_sin",
    "wind_direction_cos",
    "droplet_dv50_um",
    "droplet_geometric_sigma",
    "initial_droplet_speed_mps",
    "nozzle_flow_m3_s_each",
]


def norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class CAE(nn.Module):
    def __init__(self, latent_channels: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1),
            norm(16),
            nn.SiLU(),
            nn.Conv2d(16, 32, 4, 2, 1),
            norm(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            norm(64),
            nn.SiLU(),
            nn.Conv2d(64, 96, 4, 2, 1),
            norm(96),
            nn.SiLU(),
            nn.Conv2d(96, 128, 4, 2, 1),
            norm(128),
            nn.SiLU(),
            nn.Conv2d(128, latent_channels, 3, 1, 1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 128, 4, 2, 1),
            norm(128),
            nn.SiLU(),
            nn.ConvTranspose2d(128, 96, 4, 2, 1),
            norm(96),
            nn.SiLU(),
            nn.ConvTranspose2d(96, 64, 4, 2, 1),
            norm(64),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            norm(32),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            norm(16),
            nn.SiLU(),
            nn.Conv2d(16, 1, 3, 1, 1),
        )

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(inputs)
        return self.decoder(latent), latent


class ParameterToLatent(nn.Module):
    def __init__(self, input_size: int, latent_size: int):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(256, 256),
            nn.SiLU(),
        )
        self.latent_head = nn.Linear(256, latent_size)
        self.mass_head = nn.Linear(256, 1)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(inputs)
        return self.latent_head(hidden), self.mass_head(hidden)[:, 0]


def transformed_to_pdf(transformed: np.ndarray, scale: float, log_norm: float, cell_area: float) -> np.ndarray:
    density = scale * np.expm1(np.clip(transformed * log_norm, 0.0, 30.0))
    total = float(np.sum(density) * cell_area)
    if total > 0:
        density = density / total
    return density.astype(np.float32)


def colorize(values: np.ndarray) -> Image.Image:
    arr = np.asarray(values, dtype=np.float32)
    vmax = float(np.percentile(arr[arr > 0], 99.5)) if np.any(arr > 0) else 1.0
    scaled = np.clip(arr / max(vmax, 1e-30), 0.0, 1.0)
    stops = np.array(
        [
            [68, 1, 84],
            [59, 82, 139],
            [33, 145, 140],
            [94, 201, 98],
            [253, 231, 37],
        ],
        dtype=np.float32,
    )
    x = scaled * (len(stops) - 1)
    lo = np.floor(x).astype(np.int32)
    hi = np.clip(lo + 1, 0, len(stops) - 1)
    frac = (x - lo)[..., None]
    rgb = stops[lo] * (1.0 - frac) + stops[hi] * frac
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 255)), mode="RGB")
