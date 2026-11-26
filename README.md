# Bench2Drive-Plan

**Bench2Drive-Plan brings privileged planning and end-to-end driving into a common
benchmark for training and closed-loop evaluation.** It enables privileged
planners to be trained on Bench2Drive and evaluated under the same scenarios,
simulation environment, controller, and metrics as sensor-based end-to-end
methods. We provide five planner baselines, and you can integrate additional
privileged planners by following the guide below.

![Overview of Bench2Drive-Plan](assets/overview.png)

[Benchmark results](#benchmark-results) · [Integrate-a-planner guide](#integrate-a-planner)

## Benchmark results

The benchmark includes [PLUTO](https://arxiv.org/abs/2404.14327),
[Diffusion Planner](https://arxiv.org/abs/2501.15564), and
[InstructDriver](https://arxiv.org/abs/2406.07296), alongside two raster baselines
developed for Bench2Drive-Plan: **BEV-RGB** and **BEV-Mask**. Together, these
baselines cover vectorized, text-based, and raster input representations.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/baseline_results_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/baseline_results.svg">
  <img src="assets/baseline_results.svg" alt="Five planner baselines: overall performance and driving abilities" width="740">
</picture>
</p>

## Integrate a planner

Install the preprocessing package from this repository (Python 3.9+):

```bash
pip install -e .
```

### 1. Download data

Download the routes and maps for your Bench2Drive version:

| Version | Routes | Maps |
|---|---|---|
| v0.0.3 | [Download](https://huggingface.co/datasets/rethinklab/Bench2Drive) | [Download](https://huggingface.co/datasets/rethinklab/Bench2Drive-Map) |
| v0.0.4 | [Download](https://huggingface.co/datasets/rethinklab/Bench2Drive-V0.0.4) | [Download](https://huggingface.co/datasets/rethinklab/Bench2Drive-Map-V0.0.4) |

The [speed-limit files](https://github.com/autonomousvision/carla_garage/tree/leaderboard_2/Bench2Drive/leaderboard/team_code/speed_limits)
are available separately in CARLA Garage. Arrange the files as follows:

```text
data/
  routes/HardBreakRoute_Town01_Route32_Weather6/anno/00000.json.gz
  maps/Town01_HD_map.npz
  speed_limits/Town01_speed_limits.npy
```

### 2. Add an adapter

We provide a shared scene preprocessing pipeline to extract ground-truth scene
information. See the [scene pipeline documentation](docs/scene_pipeline.md) for
usage, data formats, and field descriptions. A planner-specific adapter is then
needed to select and organize this information into the inputs and training
targets required by the planner.

Create the adapter directory:

```text
b2d_plan/adapters/my_planner/
├── __init__.py
└── adapter.py
```

Implement and register the adapter in `my_planner/adapter.py`:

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

In `my_planner/__init__.py`, import the adapter and its registration function:

```python
from .adapter import MyPlannerAdapter, build_adapter
```

Finally, add this import to `b2d_plan/adapters/__init__.py` so preprocessing can
find the new adapter:

```python
from . import my_planner
```

The [included adapters](b2d_plan/adapters) provide examples of our baseline adapters.

### 3. Preprocess data

Select your registered adapter with `--planners my_planner`. For example, to
prepare data for the included PLUTO baseline:

```bash
python -m b2d_plan.preprocess \
  --data-root data/routes --maps data/maps \
  --speed-limits data/speed_limits --legacy-map-repairs \
  --map-cache-dir cache/maps --planners pluto \
  --split splits/bench2drive_base_train_val_split.json --output cache/planners
```

- `--planners`: select one or more adapters, separated by commas. The included
  names now are `pluto,diffusion,instructdriver,bev_mask,bev_rgb`.
- `--map-cache-dir`: save processed town maps here and reuse them on later runs.
- `--legacy-map-repairs`: enable repairs for duplicate and overlapping lane
  polylines in older maps. Our experiments use Bench2Drive v0.0.3 with these
  repairs; v0.0.4 fixes these problems.
- `--split`: use the standard [route_split](splits/bench2drive_base_train_val_split.json)
  to hold out 50 validation routes from the v0.0.3 Base set; the remaining routes
  are used for training.
  Without this option, all routes are used for training.

The script calls the adapter for each frame, saves its outputs, and lists the
training and validation samples:

```text
cache/planners/pluto/
  train_manifest.json
  val_manifest.json
  HardBreakRoute_Town01_Route32_Weather6/00025.pkl
```

Each cache contains model inputs, targets and sample metadata. BEV adapters save
compressed uint8 NPZ files and convert pixels to float32 when loading for training;
the other adapters save PKL files. The manifests list
the cache files for each split. Use `--frame` to process a single frame per route,
or `--stride` to subsample.

Regenerate older BEV caches in a fresh output directory to use the compact format.

### 4. Train

Then you can feed the cached data into your method's existing training pipeline
(with minor changes, such as switching the data source to our preprocessed caches).

The five included baselines have their model code, configurations and training
entry points under `baselines/`:

Follow the [installation guide](docs/installation.md) to set up the environment
for the selected baseline and run training.

| Baseline | Training entry | Configuration |
|---|---|---|
| PLUTO | [train.py](baselines/pluto/train.py) | [pluto_training.json](baselines/pluto/pluto_training.json) |
| Diffusion Planner | [train.py](baselines/diffusion/train.py) | [diffusion_training_args.json](baselines/diffusion/diffusion_training_args.json) |
| InstructDriver | [train.py](baselines/instructdriver/train.py) | [instructdriver_sft.yaml](baselines/instructdriver/instructdriver_sft.yaml) |
| BEV-RGB | [train.py](baselines/bev_rgb/train.py) | arguments shown by `--help` |
| BEV-Mask | [train.py](baselines/bev_mask/train.py) | arguments shown by `--help` |

Run an entry point with `--help` to see its training arguments.

### 5. Evaluation

Closed-loop evaluation follows the [official Bench2Drive protocol](https://github.com/Thinklab-SJTU/Bench2Drive/tree/0.0.3#benchmark).
We provide agents and configuration templates for all five baselines
in [`evaluation/bench2drive`](evaluation/bench2drive).

| Baseline | Agent | Configuration |
| --- | --- | --- |
| PLUTO | [agent.py](evaluation/bench2drive/pluto/agent.py) | [YAML](evaluation/bench2drive/configs/pluto.yaml) |
| Diffusion Planner | [agent.py](evaluation/bench2drive/diffusion/agent.py) | [JSON](evaluation/bench2drive/configs/diffusion.json) |
| InstructDriver | [agent.py](evaluation/bench2drive/instructdriver/agent.py) | [Environment template](evaluation/bench2drive/configs/instructdriver.env.example) |
| BEV-RGB | [agent.py](evaluation/bench2drive/bev_rgb/agent.py) | [YAML](evaluation/bench2drive/configs/bev_rgb.yaml) |
| BEV-Mask | [agent.py](evaluation/bench2drive/bev_mask/agent.py) | [YAML](evaluation/bench2drive/configs/bev_mask.yaml) |

Assemble an agent and its shared utilities into a `team_code` directory:

```bash
python scripts/build_bench2drive_team_code.py pluto /tmp/team_code_pluto
```

Use the generated `agent.py` as `TEAM_AGENT` and add the matching
`baselines/<planner>/model` directory to `PYTHONPATH`. Set `TEAM_CONFIG` to
`CONFIG+CHECKPOINT` with absolute paths; InstructDriver instead uses the
environment template above. Model weights and map caches are supplied separately.

## Acknowledgements

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party code attribution.
