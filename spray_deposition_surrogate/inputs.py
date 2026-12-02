"""Input validation and notices about the CFD conditions used to fit the model."""

from __future__ import annotations

import math

FIELDS = {
    "flight_height_m": ("Flight height", "m"),
    "flight_speed_mps": ("Flight speed", "m/s"),
    "wind_speed_mps": ("Wind speed", "m/s"),
    "wind_direction_deg": ("CFD-relative wind angle", "°"),
    "droplet_dv50_um": ("Droplet Dv50", "µm"),
    "droplet_geometric_sigma": ("Droplet geometric standard deviation", ""),
    "initial_droplet_speed_mps": ("Initial droplet speed", "m/s"),
    "nozzle_flow_m3_s_each": ("Flow per nozzle", "m³/s"),
}

POSITIVE = (
    "flight_height_m", "flight_speed_mps", "droplet_dv50_um", "nozzle_flow_m3_s_each",
)


def validate(payload: object) -> dict[str, float]:
    if not isinstance(payload, dict):
        raise ValueError("Inputs must be a JSON object.")
    extra = sorted(payload.keys() - FIELDS.keys())
    if extra:
        raise ValueError("Unrecognized inputs: " + ", ".join(extra))
    values = {}
    for key, (label, _) in FIELDS.items():
        value = payload.get(key)
        if type(value) not in (int, float):
            raise ValueError(f"{label} must be a finite number.")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"{label} must be a finite number.") from exc
        if not math.isfinite(value):
            raise ValueError(f"{label} must be a finite number.")
        values[key] = value
    for key in POSITIVE:
        if values[key] <= 0:
            raise ValueError(f"{FIELDS[key][0]} must be greater than zero.")
    for key in ("wind_speed_mps", "initial_droplet_speed_mps"):
        if values[key] < 0:
            raise ValueError(f"{FIELDS[key][0]} must be nonnegative.")
    if values["droplet_geometric_sigma"] < 1:
        raise ValueError("Droplet geometric standard deviation must be at least 1.")
    if not 0 <= values["wind_direction_deg"] < 360:
        raise ValueError("CFD-relative wind angle must be in [0, 360) degrees.")
    return values


def notices(values: dict, ranges: dict, wind_speeds: list[float]) -> list[str]:
    messages = []
    for key, bounds in ranges.items():
        value = values[key]
        low, high = bounds["min"], bounds["max"]
        below = value < low and not math.isclose(value, low, rel_tol=1e-6)
        above = value > high and not math.isclose(value, high, rel_tol=1e-6)
        if below or above:
            label, unit = FIELDS[key]
            messages.append(f"{label} is outside the observed range ({low:.6g}–{high:.6g} {unit}).")
    speed = values["wind_speed_mps"]
    angle = values["wind_direction_deg"]
    if not any(math.isclose(speed, seen, rel_tol=1e-6) for seen in wind_speeds):
        messages.append("This wind speed was not sampled in the CFD dataset.")
    if speed > 0 and angle not in (0, 90, 180, 270):
        messages.append("The CFD dataset used 0°, 90°, 180° and 270° for nonzero wind.")
    if speed >= 6.7056 - 1e-5 and values["flight_height_m"] >= 3 and angle in (90, 270):
        messages.append("The 3 m, 15 mph crosswind cases showed weak CFD agreement and possible footprint truncation.")
    return messages
