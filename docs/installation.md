# Baseline installation and training

Run these commands from the repository root on Linux. Use a separate virtual
environment for each training stack; the preprocessing package can also be
installed separately with `pip install -e .` on Python 3.9+.

The recipes below use CUDA 11.8 PyTorch wheels and require a compatible NVIDIA
driver. The wheels include the CUDA runtime; a local CUDA toolkit is not needed
for these prebuilt packages.

The PLUTO, BEV and Diffusion requirements install nuPlan from a fixed official
source commit, since version 1.2.2 is not available on PyPI. Git must be installed.

## PLUTO

Use Python 3.9:

```bash
python3.9 -m venv .venv-pluto
source .venv-pluto/bin/activate
pip install --upgrade pip
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -e . -r baselines/pluto/requirements.txt
python baselines/pluto/train.py \
  --train-manifest cache/planners/pluto/train_manifest.json \
  --val-manifest cache/planners/pluto/val_manifest.json \
  --output outputs/pluto --batch-size 8 --workers 4 --epochs 25
```

The requirements install the matching Python 3.9 NATTEN wheel from its
official GitHub release.

Checkpoints are saved under `outputs/pluto/checkpoints/` after each epoch.

## BEV-Mask

Use Python 3.9:

```bash
python3.9 -m venv .venv-bev_mask
source .venv-bev_mask/bin/activate
pip install --upgrade pip
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -e . -r baselines/bev_mask/requirements.txt
python baselines/bev_mask/train.py \
  --train-manifest cache/planners/bev_mask/train_manifest.json \
  --val-manifest cache/planners/bev_mask/val_manifest.json \
  --output outputs/bev_mask --batch-size 8 --workers 4 --epochs 25
```

ResNet initialization weights are downloaded on first use.

Checkpoints are saved under `outputs/bev_mask/checkpoints/` after each epoch.

## BEV-RGB

Use Python 3.9:

```bash
python3.9 -m venv .venv-bev_rgb
source .venv-bev_rgb/bin/activate
pip install --upgrade pip
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -e . -r baselines/bev_rgb/requirements.txt
python baselines/bev_rgb/train.py \
  --train-manifest cache/planners/bev_rgb/train_manifest.json \
  --val-manifest cache/planners/bev_rgb/val_manifest.json \
  --output outputs/bev_rgb --batch-size 8 --workers 4 --epochs 25
```

ResNet initialization weights are downloaded on first use.

Checkpoints are saved under `outputs/bev_rgb/checkpoints/` after each epoch.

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
