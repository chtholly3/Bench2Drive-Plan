# Bench2Drive-Plan

**Bench2Drive-Plan brings privileged planning and end-to-end driving into a common
benchmark for training and closed-loop evaluation.** It enables privileged
planners to be trained on Bench2Drive and evaluated under the same scenarios,
simulation environment, controller, and metrics as sensor-based end-to-end
methods. This shared setting supports comparisons across input paradigms and
the study of planning designs across the two communities.

![Overview of Bench2Drive-Plan](assets/overview.png)

To bring a privileged planner into the benchmark, implement an adapter that
converts shared ground-truth scene information into the model's inputs. The
resulting samples feed into the method's existing training pipeline; at
evaluation time, its predicted trajectories are executed and scored under the
official Bench2Drive protocol.

[Benchmark results](#benchmark-results) · [Integrate-a-planner guide](#integrate-a-planner)

## Benchmark results

We provide five privileged-planner baselines spanning different architectures
and scene representations: **PLUTO, Diffusion Planner, InstructDriver, BEV-RGB,
and BEV-Mask**. They are trained on 950 Bench2Drive scenes and evaluated on the
official 220-route evaluation set.

![Five planner baselines: Driving Score, Success Rate and five driving abilities](assets/baseline_results.png)

DS denotes Driving Score and SR denotes Success Rate. The table also reports
Overtaking, Merging, Emergency Brake, Give Way and Traffic Signs scores, and
their unweighted mean. [Download the results as CSV](assets/baseline_results.csv).

## Integrate a planner

The workflow is **prepare data → implement an adapter → generate training caches
→ train the planner → evaluate in closed loop**. If you are using one of the five
included baselines, its adapter is already available; skip Step 2 and select
its name in Step 3.

### 1. Prepare the code and data

Install the preprocessing package from this repository (Python 3.9+):

```bash
python -m pip install -e .
```

Download the Base routes using the [official dataset instructions](https://github.com/Thinklab-SJTU/Bench2Drive/tree/0.0.3#dataset)
and the [HD maps](https://huggingface.co/datasets/rethinklab/Bench2Drive-Map).
The [speed-limit files](https://github.com/autonomousvision/carla_garage/tree/leaderboard_2/Bench2Drive/leaderboard/team_code/speed_limits)
are available separately in CARLA Garage. Arrange the files as follows:

```text
data/
  routes/HardBreakRoute_Town01_Route32_Weather6/anno/00000.json.gz
  maps/Town01_HD_map.npz
  speed_limits/Town01_speed_limits.npy
```

Our experiments use Bench2Drive v0.0.3, and we provide map repairs for duplicate
and overlapping lane polylines in these maps. Bench2Drive v0.0.4 fixes duplicated
lane points; if you use the older data, enable `--legacy-map-repairs` in Step 3.

### 2. Implement the planner adapter

The shared scene preprocessing pipeline extracts ground-truth scene information
into a `SceneRecord`. Your adapter selects and organizes this information into
the inputs and training targets required by your planner.

Create `b2d_plan/adapters/my_planner.py`:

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

Add this import to `b2d_plan/adapters/__init__.py` so preprocessing can find it:

```python
from . import my_planner
```

The [included adapters](b2d_plan/adapters) provide examples for vector, text and
raster representations.

### 3. Generate the training caches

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
  names are `pluto,diffusion,instructdriver,bev_mask,bev_rgb`.
- `--map-cache-dir`: save processed town maps here and reuse them on later runs.
- `--split`: use the provided [route split](splits/bench2drive_base_train_val_split.json)
  to hold out 50 validation routes; the remaining routes are used for training.
  Without this option, all routes are used for training.

The script calls the adapter for each frame, saves its outputs, and lists the
training and validation samples:

```text
cache/planners/pluto/
  train_manifest.json
  val_manifest.json
  HardBreakRoute_Town01_Route32_Weather6/00025.pkl
```

Each PKL contains model inputs, targets and sample metadata. The manifests list
the cache files for each split. Use `--frame` to process a single frame per route,
or `--stride` to subsample.

### 4. Train the planner

The cached data can be fed directly into the method's existing training
pipeline. Scene preprocessing is performed offline and does not run again at
each training step.

The five included baselines have their model code, configurations and training
entry points under `baselines/`:

| Baseline | Training entry | Configuration |
|---|---|---|
| PLUTO | [train.py](baselines/pluto/train.py) | [pluto_training.json](baselines/pluto/pluto_training.json) |
| Diffusion Planner | [train.py](baselines/diffusion/train.py) | [diffusion_training_args.json](baselines/diffusion/diffusion_training_args.json) |
| InstructDriver | [train.py](baselines/instructdriver/train.py) | [instructdriver_sft.yaml](baselines/instructdriver/instructdriver_sft.yaml) |
| BEV-RGB | [train.py](baselines/bev_rgb/train.py) | arguments shown by `--help` |
| BEV-Mask | [train.py](baselines/bev_mask/train.py) | arguments shown by `--help` |

Run an entry point with `--help` to see its training arguments.

### 5. Evaluate on Bench2Drive

Closed-loop evaluation follows the [official Bench2Drive protocol](https://github.com/Thinklab-SJTU/Bench2Drive/tree/0.0.3#benchmark)
with CARLA 0.9.15 and the 220 evaluation routes. Deploy the trained planner as a
CARLA Leaderboard agent:

1. Construct the scene record from current and past observations, map data and
   the planned route, and call the planner's adapter to build its inputs.
2. Run the planner to predict the future ego trajectory.
3. Pass the trajectory to the official Bench2Drive trajectory-tracking
   controller, which produces throttle, brake and steering commands.
4. Execute the routes and use the official scoring tools to obtain DS, SR and
   driving-ability scores.

The planner-specific evaluation agents and launch scripts have not yet been
packaged in this repository.

## Acknowledgements

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party code attribution.
