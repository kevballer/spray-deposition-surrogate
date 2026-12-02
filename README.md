# Spray Deposition Surrogate

This research predictor estimates deposited spray mass on a 40 m × 40 m ground snapshot from eight flight, wind, and spray parameters. A multilayer perceptron predicts a latent footprint and the deposited mass inside the snapshot. A frozen convolutional autoencoder decoder reconstructs the footprint, which is normalized and scaled by that mass.

```mermaid
flowchart LR
  A[Flight, wind, and spray parameters] --> B[Parameter network]
  B --> C[Latent footprint]
  B --> D[Inside-snapshot mass]
  C --> E[Frozen decoder and density normalization]
  E --> F[Mass per area on 256 × 256 cells]
  D --> F
```

## Example predictions

These maps show predicted spray deposition for two held-out CFD cases.

| Calm wind | 10 mph crosswind (270° relative to flight) |
| --- | --- |
| ![Predicted deposition concentrated near the flight centerline in calm wind](examples/predicted_deposition_calm.png) | ![Predicted deposition footprint displaced to the left of the flight centerline in a 10 mph crosswind](examples/predicted_deposition_crosswind.png) |

Both maps use the same 40 m × 40 m window and color scale. The dashed line marks the flight centerline. Flight heights were 3.0 m in calm wind and 2.5 m in the crosswind case.

### Worked example

This precomputed map uses the inputs in [input.json](examples/input.json), selected from the held-out CFD groups at 5 mph. Colors show the predicted mass per area within the snapshot.

![Predicted spray deposition footprint for the 5 mph example](examples/predicted_deposition.png)

## Run locally with an authorized model bundle

Use Python 3.12 on x64 Windows or Linux. Download the source and open a terminal in its directory. Create an isolated environment and install the pinned CPU dependencies.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

**Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.txt
```

The trained weights and normalization values are available through private access. If you have the authorized `spray-model-v0.1.0-seed20260631.zip`, extract its four files into `model/`. The software verifies each file against the release manifest before loading it. Use the virtual environment's Python executable in place of `python` below.

```sh
python -m spray_deposition_surrogate serve --model-dir model
python -m spray_deposition_surrogate predict examples/input.json --model-dir model --output prediction.zip
```

The first command serves the browser form at `http://127.0.0.1:8765`. Run the second command from a separate terminal or after stopping the server. The browser download and CLI both produce a ZIP with three files.

| File | Contents |
| --- | --- |
| `deposition.png` | Preview colored relative to this prediction |
| `deposition.npz` | `mass_per_area_kg_m2[y, x]` and the `x_m` and `y_m` arrays of cell centers |
| `prediction.json` | Exact input values, model ID, applicability notices, grid, and summary statistics |

The cells are 0.15625 m wide. The exported axes use local cross-track `x` and along-track `y`. The preview preserves array order, with `x` increasing to the right and `y` increasing down the image. Total mass in the JSON is reported in mg, peak density in mg/m², and centroid in m. To obtain mass in kg from the raster, sum the cells and multiply by the cell area.

## Inputs and applicability

Use the units indicated in the JSON key names and the browser form. `droplet_geometric_sigma` is dimensionless, and `droplet_dv50_um` is the volume median diameter in micrometers. Nozzle flow is per nozzle. Supply `wind_direction_deg` in the original CFD-relative convention, where 0° and 180° are opposite along-track directions and 90° and 270° are crosswinds. The model expects this relative angle in degrees.

The CFD dataset sampled 0, 5, 10, and 15 mph winds and four directions for nonzero wind. The CLI and browser flag values outside the observed ranges, wind speeds or angles between sampled conditions, and strong crosswind at 3 m or higher. Observed feature bounds describe the data span. Accuracy can vary with combinations of inputs, especially at high-altitude crosswind where the finite snapshot can truncate deposition.

This release packages the selected `seed20260631` model. On 80 held-out CFD snapshots from separate airflow groups, mean spatial overlap was 0.721, mean centroid error was 0.397 m, and mean absolute relative error in inside-snapshot mass was 2.56%. These comparisons measure CFD emulation. Independent field validation remains unestablished.
