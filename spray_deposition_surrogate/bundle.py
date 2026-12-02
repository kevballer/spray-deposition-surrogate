"""Verify the selected private files against the manifest shipped with the source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


class BundleError(ValueError):
    """The selected version of the private model bundle could not be loaded."""


def read_bundle(model_dir: Path) -> tuple[dict, dict[str, bytes]]:
    release = json.loads((PACKAGE / "model_release.json").read_text(encoding="utf-8"))
    files = {}
    for name, expected in release["files"].items():
        try:
            with (model_dir / name).open("rb") as handle:
                content = handle.read(expected["bytes"] + 1)
        except OSError as exc:
            raise BundleError(
                f"Cannot read {name}. Extract the authorized {release['bundle_name']} "
                "and pass its directory with --model-dir."
            ) from exc
        if len(content) != expected["bytes"] or hashlib.sha256(content).hexdigest() != expected["sha256"]:
            raise BundleError(f"{name} does not match the selected model. Obtain the authorized {release['bundle_name']}.")
        files[name] = content
    return release, files
