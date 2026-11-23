# Bench2Drive-Plan: scene preprocessing and planner adapters

This repository contains the shared scene preprocessing pipeline and the five
privileged planner adapters used in Bench2Drive-Plan: PLUTO, Diffusion Planner,
InstructDriver, BEV-Mask, and BEV-RGB.

The pipeline reads Bench2Drive annotations, associates actor histories, builds
map geometry and spatial indexes, and supplies per-frame scene records. Adapters
convert the shared records into each planner's native numerical or text format.
Model networks, pretrained weights, CARLA, and the official evaluation harness
are not bundled in this staging release.

## Installation

Use Python 3.9 or newer for preprocessing:

```bash
python -m pip install -e .
```

The preprocessing package does not require PyTorch or nuPlan. Install each
upstream planner separately for training and inference. Its CARLA agent can run
in its original environment; the shared records and adapter output use NumPy
arrays and standard Python data.

## Data

Use the extracted Bench2Drive Base route directories, for example:

```text
data/
  routes/HardBreakRoute_Town01_Route32_Weather6/anno/00000.json.gz
  maps/Town01_HD_map.npz
  speed_limits/Town01_speed_limits.npy
  raster_maps/Town01.h5
```

Our experiments use the HD maps distributed with Bench2Drive **v0.0.3**, including
a separately corrected Town15. Do not silently replace these maps with v0.0.4
when reproducing the experiments. See [map versions](docs/map_versions.md).
Speed-limit files contain `locations` in CARLA world coordinates and
`speed_limits` in km/h; the pipeline converts limits to m/s. If omitted, the
speed-limit availability mask is false.

## Preprocess a frame

```bash
b2d-plan-preprocess \
  --route data/routes/HardBreakRoute_Town01_Route32_Weather6 \
  --maps data/maps --speed-limits data/speed_limits \
  --legacy-map-repairs --cache-dir cache/maps \
  --adapter scene --include-targets --frame 25 --output outputs/scene
```

Select `pluto`, `diffusion`, `instructdriver`, `bev_mask`, or `bev_rgb` for
model-specific output. Omit `--frame` to process the route; use `--stride` to
subsample. Each output PKL has `inputs`, `targets`, and `format` fields, and the
output directory includes a manifest. These PKLs are the new shared interface,
not a drop-in replacement for every historical on-disk training cache.

The two raster adapters also require `--raster-map data/raster_maps/Town01.h5`.
For exact offline raster preprocessing, add `--stationary-policy full_log` with
`--include-targets`; see the training/inference distinction below.

An existing `AAmap_cache/*_processed.pkl` can be used explicitly via
`--map-cache path/to/Town01_HD_map_processed.pkl` instead of `--maps`. It bypasses
raw-map reconstruction and must already match the desired map version.

## Python interface

```python
from b2d_plan.scene_pipeline import MapStore, ScenePipeline
from b2d_plan.adapters import PlutoAdapter, DiffusionPlannerAdapter

maps = MapStore.from_npz(
    "data/maps/Town01_HD_map.npz", legacy_repairs=True,
    speed_limits="data/speed_limits", cache_dir="cache/maps",
)
scene = ScenePipeline.from_directory(
    "data/routes/HardBreakRoute_Town01_Route32_Weather6", maps,
)
record = scene.frame(25, include_targets=True)
pluto_sample = PlutoAdapter()(record)
diffusion_sample = DiffusionPlannerAdapter()(record)
```

`ScenePipeline` also accepts a sequence of in-memory dictionaries with the
Bench2Drive annotation schema. This is the interface for synchronized simulator
snapshots from an agent. For inference, supply the planned route explicitly as
`route_world` in right-handed world coordinates and use `include_targets=False`.
An implicit route extracted from future recorded ego poses is allowed only for
offline training. Future actor observations are never returned in `inputs`.

See [adapter contracts](docs/adapters.md) for shapes, normalization, original
training-cache exports, and trajectory conversion.

## Repository layout

```text
b2d_plan/scene_pipeline/   shared records, map conversion, spatial queries
b2d_plan/adapters/         five planner adapters and output-coordinate conversion
b2d_plan/_native/          extracted model-specific feature algorithms
configs/                  Diffusion Planner and LlamaFactory baseline settings
scripts/                  static raster map and training-data export commands
docs/                     data contracts, provenance, versions, validation
```

The `_native` algorithms are extracted from the actual local baseline
adaptations, with annotation I/O redirected to the common pipeline. They do not
import the original local projects. Their sampling, feature conventions, and
prompt templates are preserved rather than replaced with generic stand-ins.

## Verification and release scope

On one real Town01 frame, PLUTO, Diffusion Planner, and InstructDriver outputs
match the original feature builders; both raster outputs are pixel-identical.
Reprocessing the raw Town01 map with legacy repairs reproduces all 124 lane
geometries in the existing map cache. This is a preprocessing compatibility
check, not a retraining or closed-loop score reproduction. Details:
[verification](docs/verification.json).

Before attaching paper scores to released weights, resolve the checkpoint-to-run
mapping described in [source selection](docs/source_selection.md). Third-party
network implementations remain subject to their own licenses; see
[third-party notices](THIRD_PARTY_NOTICES.md).
