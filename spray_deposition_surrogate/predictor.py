"""Parameter network and frozen CAE inference on CPU."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math

import numpy as np
import torch

from .architecture import CAE, ParameterToLatent, PHYSICAL_FEATURE_NAMES, transformed_to_pdf
from .inputs import notices, validate


@dataclass(frozen=True)
class Prediction:
    mass_per_area_kg_m2: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    metadata: dict


class Predictor:
    def __init__(self, release: dict, files: dict[str, bytes]) -> None:
        metadata = json.loads(files["inference.json"])
        self.ranges = metadata["parameter_ranges"]
        self.wind_speeds = metadata["sampled_wind_speeds_mps"]
        self.example = metadata["example_inputs"]
        self.model_id = release["model_id"]
        self.info = metadata["grid"]
        self.cell_area = self.info["cell_size_m"] ** 2
        self.coords = np.linspace(
            -self.info["snapshot_size_m"] / 2 + self.info["cell_size_m"] / 2,
            self.info["snapshot_size_m"] / 2 - self.info["cell_size_m"] / 2,
            self.info["grid_resolution"][0],
        )
        if metadata["feature_order"] != PHYSICAL_FEATURE_NAMES:
            raise ValueError("Private model feature order does not match the predictor.")
        self.scale, self.log_norm = (metadata["input_transform"][key] for key in ("scale", "log_norm"))
        self.mass_mean, self.mass_std = metadata["mass_mean"], metadata["mass_std"]
        with np.load(io.BytesIO(files["normalization.npz"]), allow_pickle=False) as arrays:
            self.feature_mean = arrays["feature_mean"]
            self.feature_std = arrays["feature_std"]
            self.latent_mean = torch.from_numpy(arrays["latent_mean"])
            self.latent_std = torch.from_numpy(arrays["latent_std"])

        cae = torch.load(io.BytesIO(files["best_checkpoint.pt"]), map_location="cpu", weights_only=True)
        self.cae = CAE(latent_channels=int(cae.get("latent_channels", 8)))
        self.cae.load_state_dict(cae["model_state_dict"], strict=True)
        self.cae.eval()
        mlp = torch.load(io.BytesIO(files["best_parameter_to_latent.pt"]), map_location="cpu", weights_only=True)
        self.parameter_model = ParameterToLatent(len(PHYSICAL_FEATURE_NAMES), 512)
        self.parameter_model.load_state_dict(mlp["model_state_dict"], strict=True)
        self.parameter_model.eval()

    def predict(self, payload: object) -> Prediction:
        values = validate(payload)
        wind_rad = math.radians(values["wind_direction_deg"])
        ordered_values = {
            **values, "wind_direction_sin": math.sin(wind_rad), "wind_direction_cos": math.cos(wind_rad),
        }
        with np.errstate(over="ignore", invalid="ignore"):
            features = np.asarray([ordered_values[name] for name in PHYSICAL_FEATURE_NAMES], dtype=np.float32)
            normalized = (features - self.feature_mean) / self.feature_std
        if not np.isfinite(normalized).all():
            raise ValueError("Inputs are too large for the model.")
        with torch.no_grad():
            normalized_latent, normalized_mass = self.parameter_model(torch.from_numpy(normalized[None]))
            latent = normalized_latent * self.latent_std + self.latent_mean
            transformed = self.cae.decoder(latent.reshape(-1, 8, 8, 8))[:, 0]
            inside_mass = torch.exp(normalized_mass * self.mass_std + self.mass_mean)

        transformed_np = transformed.numpy()[0]
        if not np.isfinite(transformed_np).all() or not torch.isfinite(inside_mass).all():
            raise ValueError("The model produced a nonfinite result for these inputs.")
        pdf = transformed_to_pdf(transformed_np, self.scale, self.log_norm, self.cell_area)
        mass_map = pdf * float(inside_mass.numpy()[0])
        total = float(np.sum(mass_map))
        if not math.isfinite(total):
            raise ValueError("The model produced a nonfinite result for these inputs.")
        centroid_x = centroid_y = None
        if total > 0:
            # The legacy app casts grid indices to int64 before multiplying by the cell centers.
            y, x = np.indices(mass_map.shape)
            centroid_x = float(np.sum(mass_map * self.coords[x]) / total)
            centroid_y = float(np.sum(mass_map * self.coords[y]) / total)

        summary = {
            "total_inside_snapshot_mass_mg": float(np.sum(mass_map) * self.cell_area * 1e6),
            "peak_mass_per_area_mg_m2": float(np.max(mass_map) * 1e6),
            "centroid_x_m": centroid_x,
            "centroid_y_m": centroid_y,
        }
        metadata = {
            "model_id": self.model_id,
            "inputs": values,
            "grid": {**self.info, "array_order": "[y, x]", "raster_units": "kg/m^2"},
            "summary": summary,
            "warnings": notices(values, self.ranges, self.wind_speeds),
        }
        if total == 0:
            metadata["warnings"].append("The map has zero deposited mass and no defined centroid.")
        return Prediction(mass_map, self.coords, self.coords, metadata)
