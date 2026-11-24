# Bench2Drive-Plan

Bench2Drive-Plan evaluates privileged planners on Bench2Drive. It provides a
shared scene preprocessing pipeline, planner-specific adapters, and five
baselines: **PLUTO, Diffusion Planner, InstructDriver, BEV-Mask, and BEV-RGB**.

The pipeline extracts actor states and histories, static objects, map geometry,
traffic lights, speed limits, and navigation information. Each adapter converts
these records into its model's inputs and training targets. Scene records use
CARLA world coordinates; adapters handle model-specific coordinate conversion.

## Install and prepare data

Clone this repository and install the preprocessing package (Python 3.9+):

```bash
python -m pip install -e .
```

Extract the Bench2Drive routes and maps into the following layout:

```text
data/
  routes/HardBreakRoute_Town01_Route32_Weather6/anno/00000.json.gz
  maps/Town01_HD_map.npz
  speed_limits/Town01_speed_limits.npy
```

The experiments use Bench2Drive v0.0.3 maps, including our corrected Town15
input. Enable `--legacy-map-repairs` when processing these older maps. Newer map
versions can be used without this option, but may change the experimental input.
Speed-limit files are optional; absent limits are marked unavailable.

## Generate training caches

```bash
python -m b2d_plan.preprocess \
  --data-root data/routes --maps data/maps \
  --speed-limits data/speed_limits --legacy-map-repairs \
  --map-cache-dir cache/maps --planners pluto \
  --split split.json --output cache/planners
```

`--planners` selects one or more registered adapters, separated by commas:
`pluto,diffusion,instructdriver,bev_mask,bev_rgb`. Town maps are processed once
and cached automatically. The BEV adapters also generate and reuse their static
raster maps inside the same cache directory; no separate H5 preparation is needed.
Use `--frame 25` for a single frame per route, or `--stride 5` to subsample.

The optional split file lists route names:

```json
{"train": ["TrainingRouteName"], "val": ["ValidationRouteName"]}
```

Routes listed in `val` are held out; all other discovered routes are training
routes. Without `--split`, all routes are used for training.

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

Model code, configurations and training entry points are included under
`baselines/`. Each method retains its own network, loss and training procedure.
Use a separate environment when the methods require different dependencies.
Install a CUDA-compatible PyTorch/torchvision pair, then the selected baseline's
requirements; for example:

```bash
python -m pip install -r baselines/pluto/requirements.txt
CUDA_VISIBLE_DEVICES=0 python baselines/pluto/train.py \
  --train-manifest cache/planners/pluto/train_manifest.json \
  --val-manifest cache/planners/pluto/val_manifest.json \
  --output outputs/pluto --batch-size 8 --workers 4 --epochs 25
```

PLUTO requires the NATTEN build matching PyTorch/CUDA. The checked PLUTO/BEV
environment uses Python 3.9, PyTorch 2.0.1 and torchvision 0.15.2. No additional
PLUTO, Diffusion Planner or BEV source checkout is required.

| Baseline | Training entry | Configuration |
|---|---|---|
| PLUTO | `baselines/pluto/train.py` | `baselines/pluto/pluto_training.json` |
| Diffusion Planner | `baselines/diffusion/train.py` | `baselines/diffusion/diffusion_training_args.json` |
| BEV-Mask | `baselines/bev_mask/train.py` | arguments shown by `--help` |
| BEV-RGB | `baselines/bev_rgb/train.py` | arguments shown by `--help` |
| InstructDriver | `baselines/instructdriver/train.py` | `baselines/instructdriver/instructdriver_sft.yaml` |

For Diffusion or BEV training, use the corresponding script and manifest path.
Each entry point's `--help` lists only its method's options. Omit
`--val-manifest` if there are no validation samples; Diffusion follows its
original training-only loop. Model-specific initialization and resume options
are documented in the entry points' help.

InstructDriver includes its LlamaFactory training implementation and uses a
language-model checkpoint supplied locally or downloaded from Hugging Face:

```bash
# In its Python 3.11+ environment:
python -m pip install -e baselines/instructdriver/model
python -m pip install -e .
CUDA_VISIBLE_DEVICES=0 python baselines/instructdriver/train.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-manifest cache/planners/instructdriver/train_manifest.json \
  --output outputs/instructdriver --batch-size 4 --epochs 3
```

## Add a new planner

Implement an adapter that accepts a `SceneRecord` and returns `inputs`,
`targets`, and a `format` name. Register its factory in an importable module:

```python
from b2d_plan.adapters import register_adapter

@register_adapter("my_planner")
def build_adapter(context):
    return MyPlannerAdapter()  # implements __call__(record)
```

```bash
python -m b2d_plan.preprocess \
  --adapter-module my_package.adapter --planners my_planner \
  --data-root data/routes --maps data/maps \
  --map-cache-dir cache/maps --output cache/planners
```

The module must be installed or available on PYTHONPATH. The shared command
handles frame iteration, adapter invocation, cache writing and train/validation
file lists. Adapter-specific settings can be supplied with `--adapter-config`,
a JSON object mapping adapter names to option dictionaries, accessible through
`context.options`. Installed packages can also register factories through the
`b2d_plan.adapters` entry-point group.

Connect the generated samples to the new method's own Dataset and training
code. A new planner does not need to adopt a Bench2Drive-Plan training framework.
The five included baselines provide working examples.

Source provenance and local verification records are under `docs/`.
See [third-party notices](THIRD_PARTY_NOTICES.md) for bundled source attribution.
