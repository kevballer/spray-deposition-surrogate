"""Shared numeric and image exports for browser and CLI predictions."""

from __future__ import annotations

import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from .architecture import colorize
from .predictor import Prediction


def render_png(prediction: Prediction) -> bytes:
    image = colorize(prediction.mass_per_area_kg_m2).resize((768, 768), Image.Resampling.NEAREST)
    with io.BytesIO() as output:
        image.save(output, format="PNG", optimize=True)
        return output.getvalue()


def prediction_zip(prediction: Prediction) -> bytes:
    with io.BytesIO() as raster, io.BytesIO() as output:
        np.savez(
            raster, mass_per_area_kg_m2=prediction.mass_per_area_kg_m2, x_m=prediction.x_m, y_m=prediction.y_m,
        )
        with ZipFile(output, "w", ZIP_DEFLATED) as archive:
            archive.writestr("deposition.png", render_png(prediction))
            archive.writestr("deposition.npz", raster.getvalue())
            archive.writestr("prediction.json", json.dumps(prediction.metadata, indent=2, allow_nan=False) + "\n")
        return output.getvalue()
