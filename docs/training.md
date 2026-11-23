# Offline caches to training

All five training paths consume adapter caches. No town map, annotation JSON,
scene construction, raster rendering, or prompt geometry runs in a training
Dataset. The cache format is PKL for vector/raster samples; InstructDriver's
launcher exports its cached text to Alpaca JSON before LlamaFactory training.

Install this repository editable in the environment required by the selected
upstream model. Install its original dependencies separately (including natten
for PLUTO). `--upstream` selects an existing source checkout; model networks are
not copied or rewritten here. The local B2D baseline adaptations are the source
of feature conventions; pristine upstream checkouts have not been verified.
See source_selection.md and source_manifest.json for provenance.

## 1. Prepare the dataset once

```bash
python -m b2d_plan.preprocess \
  --data-root data/routes --maps data/maps \
  --speed-limits data/speed_limits --raster-map-dir data/raster_maps \
  --map-cache-dir cache/maps --legacy-map-repairs \
  --split configs/split.json --output cache/planners
```

The split file is JSON with `train`/`val` route-name lists; validation routes are
held out consistently across all adapters. Without it, all routes are training
routes. Use `--planners pluto` (or a comma-separated subset) to build only what
you need. Existing processed maps can be selected using
`--legacy-map-cache-dir cache/AAmap_cache` instead of `--maps`.
Map repairs are optional for old v0.0.3 data; see map_versions.md.

Each planner directory has train_manifest.json and val_manifest.json. Each
sample stores inputs, supervision, format/schema, route and frame ID only.
An empty validation manifest should be omitted from training arguments.
`--pluto-radius` defaults to 120 metres; use 100 explicitly if reproducing the
old B2D loader's smaller normalization radius. Keep preprocessing/model radius
consistent using a matching training JSON config.

## 2. Train

```bash
CUDA_VISIBLE_DEVICES=0 python -m b2d_plan.train \
  --planner pluto --upstream /path/to/pluto \
  --train-manifest cache/planners/pluto/train_manifest.json \
  --val-manifest cache/planners/pluto/val_manifest.json \
  --output outputs/pluto --batch-size 8 --workers 4 --epochs 25
```

Replace planner/upstream/manifests for `bev_mask`, `bev_rgb`, or `diffusion`.
Each uses its upstream network and objective. PLUTO restores future fields in
PlutoFeature and uses its original collate/trainer. Raster uses nuPlan Raster,
Trajectory, availability-mask features and the baseline imitation objective;
Mask remains CHW, RGB remains HWC. `--no-pretrained` skips ResNet image weights.
Lightning saves an epoch checkpoint and last.ckpt, with optimizer/scheduler
state. Resume with `--resume outputs/pluto/checkpoints/last.ckpt`.

Diffusion uses the original train_epoch, normalizers, optimizer, scheduler and
EMA. `DiffusionCacheDataset` returns its original 13-item batch tuple. Defaults
are in configs/diffusion_training_args.json and diffusion_normalization.json;
replace with `--config` / `--normalization` if needed. `--pretrained-checkpoint`
is initialization, whereas `--resume` follows the original resume-directory
format and saves into that run directory. It does not use a validation loader.
Use `--save-every` for the epoch interval. For multiple GPUs, launch via torchrun
and set `--devices` to the process count, following the upstream DDP workflow.

```bash
CUDA_VISIBLE_DEVICES=0 python -m b2d_plan.train \
  --planner instructdriver --upstream /path/to/LlamaFactory \
  --model /path/to/Qwen2.5-1.5B-Instruct \
  --train-manifest cache/planners/instructdriver/train_manifest.json \
  --output outputs/instructdriver --batch-size 4 --epochs 3
```

This exports the dataset and registration, then calls the original LlamaFactory
SFT trainer with LoRA. The resolved config is saved in the output directory.
The trajectory padding marker is retained and padding tokens are ignored by
loss. A source installation already supporting this marker is used unchanged;
an optional data-processing bridge is available for other compatible releases.
Multi-GPU LlamaFactory follows its torchrun launch requirements. Expose only
one GPU for a single-GPU run. If an installed DeepSpeed probes CUDA, configure
CUDA_HOME to your actual CUDA toolkit, even when not using DeepSpeed training.

## Minimal verification

`--max-steps 1 --batch-size 1 --workers 0` performs one actual optimizer step;
it is not a full training run or score reproduction. Use the appropriate model
environment. The local check uses one real Town01 frame and randomly initialized
PLUTO/Diffusion/raster models (raster image pretraining disabled), plus the local
Qwen base model for LoRA. See training_verification.json for results.
