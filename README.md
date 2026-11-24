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
output directory includes a manifest. These PKLs contain only model features and supervision, without a copy of the town map, raw annotations, or the live ScenePipeline. The included training readers consume them directly.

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
`route_world` in CARLA left-handed world coordinates and use `include_targets=False`.
An implicit route extracted from future recorded ego poses is allowed only for
offline training. Future actor observations are never returned in `inputs`.

See [training](docs/training.md) for the complete cached training workflow.

See [adapter contracts](docs/adapters.md) for shapes, normalization, original
training-cache exports, and trajectory conversion.

## Repository layout

```text
b2d_plan/scene_pipeline/   shared records, map conversion, spatial queries
b2d_plan/adapters/         five planner adapters and output-coordinate conversion
b2d_plan/training/         cache readers and upstream training launchers
configs/                  Diffusion Planner and LlamaFactory baseline settings
scripts/                  static raster map and training-data export commands
docs/                     data contracts, provenance, versions, validation
```

Model-specific feature algorithms live inside their adapter directories. Shared map algorithms live in scene_pipeline. The five adapters consume parsed scene fields, not raw annotations; their sampling, category encodings, geometry recipes, and prompts remain model-specific.

## Verification and release scope

After the structured-record refactor, PLUTO, Diffusion Planner, and InstructDriver outputs match their original feature builders on one real Town01 frame. Both raster outputs passed a pixel-parity check before this refactor. All five current training paths passed an actual one-step forward/backward/optimizer/checkpoint check.
Reprocessing the raw Town01 map with legacy repairs reproduces all 124 lane
geometries in the existing map cache. These are preprocessing and training-integration checks, not full retraining or closed-loop score reproduction. Details:
[verification](docs/verification.json).

Before attaching paper scores to released weights, resolve the checkpoint-to-run
mapping described in [source selection](docs/source_selection.md). Third-party
network implementations remain subject to their own licenses; see
[third-party notices](THIRD_PARTY_NOTICES.md).

Shared scene coordinates remain CARLA world left-handed. Coordinate and yaw conversion belongs to each adapter. Actor counts and cache behavior are documented in [adapter contracts](docs/adapters.md).

## Add a preprocessing adapter

An adapter is a callable taking SceneRecord and returning a dictionary with
`inputs`, `targets`, and `format`. Register its factory in an importable module:

```python
from b2d_plan.adapters import register_adapter

@register_adapter("my_planner")
def build_adapter(context):
    return MyPlannerAdapter()  # implements __call__(record)
```

Load it with `python -m b2d_plan.preprocess --adapter-module my_package.adapter
--planners my_planner ...` (plus the normal data/map/output arguments).
The module must be installed or on PYTHONPATH. Installed packages may instead
expose factories through the `b2d_plan.adapters` entry-point group. The pipeline
then handles frame iteration, PKL writing and train/val file lists. Adapter
options and shared map/cache context are available through AdapterContext.
An optional `close()` releases adapter resources after each route. Registering
an adapter enables preprocessing; model training requires its own cache reader
and training entry point and is not automatically supplied by registration.
