# Bench2Drive-Plan

Bench2Drive-Plan evaluates privileged planners on Bench2Drive. It provides a
shared scene preprocessing pipeline, planner-specific adapters, and five
baselines: **PLUTO, Diffusion Planner, InstructDriver, BEV-Mask, and BEV-RGB**.

The pipeline extracts shared ground-truth scene information. Each adapter
converts it into its model's inputs and training targets.

## Install and prepare data

Clone this repository and install the preprocessing package (Python 3.9+):

```bash
python -m pip install -e .
```

Download the Base routes using the [official dataset instructions](https://github.com/Thinklab-SJTU/Bench2Drive/tree/0.0.3#dataset)
and the [HD maps](https://huggingface.co/datasets/rethinklab/Bench2Drive-Map).
The [speed-limit files](https://github.com/autonomousvision/carla_garage/tree/leaderboard_2/Bench2Drive/leaderboard/team_code/speed_limits)
are available separately in CARLA Garage. Arrange the extracted files as follows:

```text
data/
  routes/HardBreakRoute_Town01_Route32_Weather6/anno/00000.json.gz
  maps/Town01_HD_map.npz
  speed_limits/Town01_speed_limits.npy
```

Our experiments use Bench2Drive v0.0.3, and we provide map repairs for duplicate
and overlapping lane polylines in these maps. Bench2Drive v0.0.4 fixes duplicated
lane points; if you use the older data, enable `--legacy-map-repairs`.

## Generate training caches

```bash
python -m b2d_plan.preprocess \
  --data-root data/routes --maps data/maps \
  --speed-limits data/speed_limits --legacy-map-repairs \
  --map-cache-dir cache/maps --planners pluto \
  --split splits/bench2drive_base_train_val_split.json --output cache/planners
```

- `--planners`: select one or more registered adapters, separated by commas:
  `pluto,diffusion,instructdriver,bev_mask,bev_rgb`.
- `--map-cache-dir`: save processed town maps here and reuse them on later runs.
- `--split`: select the training/validation route split. The provided
  [split file](splits/bench2drive_base_train_val_split.json) holds out 50 validation
  routes; all remaining routes are used for training. Without this option, all
  routes are used for training.

Use `--frame` for a single frame per route, or `--stride` to subsample.

```text
cache/planners/pluto/
  train_manifest.json
  val_manifest.json
  HardBreakRoute_Town01_Route32_Weather6/00025.pkl
```

The manifests list the generated training/validation cache files. Each PKL stores
model inputs, targets and sample metadata, without copying town maps or raw
annotations. Training reads these caches without rerunning scene preprocessing.

## Train a baseline

Each baseline has its own model code, configuration and training entry point
under `baselines/`:

| Baseline | Training entry | Configuration |
|---|---|---|
| PLUTO | `baselines/pluto/train.py` | `baselines/pluto/pluto_training.json` |
| Diffusion Planner | `baselines/diffusion/train.py` | `baselines/diffusion/diffusion_training_args.json` |
| BEV-Mask | `baselines/bev_mask/train.py` | arguments shown by `--help` |
| BEV-RGB | `baselines/bev_rgb/train.py` | arguments shown by `--help` |
| InstructDriver | `baselines/instructdriver/train.py` | `baselines/instructdriver/instructdriver_sft.yaml` |

Run an entry point with `--help` to see its training arguments.

## Add a new planner

Create `b2d_plan/adapters/my_planner.py`. Its adapter takes a `SceneRecord`
and converts the shared scene information into the model's inputs and targets:

```python
from b2d_plan.adapters.registry import register_adapter

class MyPlannerAdapter:
    def __call__(self, record):
        # Build the model's inputs and targets from record.
        return {"inputs": ..., "targets": ..., "format": "my_planner"}

@register_adapter("my_planner")
def build_adapter(context):
    return MyPlannerAdapter()
```

Add this import to `b2d_plan/adapters/__init__.py` so the adapter is registered
when preprocessing starts:

```python
from . import my_planner
```

Then select it with `--planners my_planner`:

```bash
python -m b2d_plan.preprocess \
  --planners my_planner \
  --data-root data/routes --maps data/maps \
  --map-cache-dir cache/maps --output cache/planners
```

The preprocessing script calls the adapter for each frame, saves the samples,
and writes the training/validation cache file lists. The adapter only needs to
construct the model-specific data from the shared scene record.

For training, the cached data can be fed directly into the method's existing
training pipeline. The five included baselines provide examples.

Source provenance and local verification records are under `docs/`.
See [third-party notices](THIRD_PARTY_NOTICES.md) for bundled source attribution.
