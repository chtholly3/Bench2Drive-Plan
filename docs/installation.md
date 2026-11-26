# Baseline installation and training

Run these commands from the repository root on Linux. Use a separate virtual
environment for each training stack; the preprocessing package can also be
installed separately with `pip install -e .` on Python 3.9+.

The recipes below use CUDA 11.8 PyTorch wheels and require a compatible NVIDIA
driver. The wheels include the CUDA runtime; a local CUDA toolkit is not needed
for these prebuilt packages.

## PLUTO, BEV-Mask and BEV-RGB

Use Python 3.9:

```bash
python3.9 -m venv .venv-lightning
source .venv-lightning/bin/activate
pip install --upgrade pip
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -e . -r baselines/pluto/requirements.txt
```

For BEV-Mask or BEV-RGB alone, replace the last requirements path with
`baselines/bev_mask/requirements.txt` or `baselines/bev_rgb/requirements.txt`.
PLUTO's requirements install the matching Python 3.9 NATTEN wheel from its
official GitHub release. The BEV planners do not require NATTEN.

The requirements install nuPlan from a fixed official source commit, since
version 1.2.2 is not available on PyPI, along with the dependencies needed by
the training imports. Git must be installed.

After preprocessing, select a baseline name:

```bash
planner=pluto  # or bev_mask / bev_rgb
python baselines/$planner/train.py \
  --train-manifest cache/planners/$planner/train_manifest.json \
  --val-manifest cache/planners/$planner/val_manifest.json \
  --output outputs/$planner --batch-size 8 --workers 4 --epochs 25
```

The BEV models download their ResNet initialization weights on first use.
Checkpoints are saved under `outputs/<planner>/checkpoints/` after each epoch.

## Diffusion Planner

Use a separate Python 3.9 environment:

```bash
python3.9 -m venv .venv-diffusion
source .venv-diffusion/bin/activate
pip install --upgrade pip
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -e . -r baselines/diffusion/requirements.txt
python baselines/diffusion/train.py \
  --train-manifest cache/planners/diffusion/train_manifest.json \
  --output outputs/diffusion --batch-size 8 --workers 4
```

This uses the bundled training configuration, including its epoch count and
warmup schedule. Weights are saved every 20 epochs by default; set
`--save-every` to change the interval. Run directories are under
`outputs/diffusion/training_log/` and contain `latest.pth` when saved.

## InstructDriver

Use Python 3.11 and install the bundled LlamaFactory together with the pinned
dependencies in the same command:

```bash
python3.11 -m venv .venv-instructdriver
source .venv-instructdriver/bin/activate
pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
pip install -e . -e baselines/instructdriver/model -r baselines/instructdriver/requirements.txt
python baselines/instructdriver/train.py \
  --train-manifest cache/planners/instructdriver/train_manifest.json \
  --output outputs/instructdriver --batch-size 4 --workers 4
```

The default model is `Qwen/Qwen2.5-1.5B-Instruct`, downloaded on first use.
Use `--model /path/to/model` for a downloaded model directory. LoRA weights
are saved under `outputs/instructdriver/model/`.

## Small data subsets

If the validation manifest contains no files, omit `--val-manifest`.
For a brief training check, reduce `--epochs` or use `--max-steps` as shown
by each entry point's `--help`. Diffusion's epoch count must be at least its
configured warmup length; a one-epoch check requires a separate configuration
with `warm_up_epoch` set to zero and `--save-every 1`.
