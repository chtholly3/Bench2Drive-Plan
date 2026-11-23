# Source selection and reproduction status

This file records implementation evidence, not a guess based on folder names.
Source-file hashes are in `source_manifest.json`; the original projects are not
needed at runtime by this package.

## PLUTO

Source: `swyl/pluto-b2d/pluto-main/src/custom_training/dummy_dataset2.py` and
`src/features/pluto_feature.py`. Shared map construction follows that dataset.
The published adapter preserves its category encoding, reference generation,
cost map, and normalization recipe. Map repairs are explicitly selectable.

## Diffusion Planner

The B2D baseline uses these components:

- Model/trainer: `wsz/Diffusion-Planner`.
- B2D data adapter: `wsz/b2d_diifusion/data_process/diffusion_dataset.py`.
- CARLA agent: `wsz/b2d_diifusion/team_code_diffusion`.
- Training configuration: `Diffusion-Planner/torch_run.sh` points to
  `b2d_processed_data6_1/processed_data`, the B2D train list, and four GPUs.
- Both June 6 and July 8 B2D runs have args pointing to `b2d_processed_data6_1`.
  The included configuration is the July 8 run, with machine paths made relative.

Other directories are distinct experiments:

- `Diffusion-Planner-old` contains only a July 15 training run whose args point
  to a **nuPlan mini_train_10k cache**, not the B2D baseline.
- `workspace/Diffusion-Planner` is another nuPlan-oriented source tree.
- `Diffusion-Planner-camera-new`, `-camera`, and `-camera-residual` belong to
  camera augmentation experiments, not the five privileged-only baselines.
- `ckpt_new/args.json` points to `b2d_processed_data/processed_data`, not
  `b2d_processed_data6_1/processed_data`. Its folder name is insufficient proof
  that its checkpoint is the final 58.78-DS model.

`ckpt7_8` contains `model_epoch_340_trainloss_0.0267.pth` with the same B2D
processed-data path. `open_eval_ckpt7_8.py` explicitly selects this checkpoint and
identifies it as the backbone frozen by the camera-residual experiment. This is
a stronger baseline candidate than `ckpt_new`, but it is still not a closed-loop
score-to-checkpoint record.

The B2D source family is identified, but the exact evaluation-result-to-checkpoint
mapping for the 58.78 paper score is **not yet established**. Do not label a
checkpoint as the paper checkpoint solely because its filename says `new` or
`epoch_400`. Resolve this against the evaluation launch config/results before
publishing weights.

## BEV-Mask / BEV-RGB

Sources: `swyl/b2d_bevmask/data2mask.py` and
`swyl/b2d_bevrgb/data2rgb.py`, with the native datasets in each project's
`src/custom_training/dummy_dataset.py`. These are two different input encodings;
38-channel masks are CHW and RGB inputs are HWC. The shared backbone alone does
not make their preprocessing interchangeable.

Static map H5 generation follows `b2d_bevmask/map_h5.py`. The adapter lazily crops
H5 datasets rather than reading the entire town into memory; crop/warp arithmetic
is retained.

## InstructDriver / LlamaFactory

Prompt and label source: `swyl/InstructDriver/data_utils.py`, with the original
instruction template. `cache2json.py` gives the exported Alpaca format, sequence
padding marker, and split construction. Training uses
`swyl/LlamaFactory/examples/train_lora/qwen3_lora_sft_b2d_base.yaml`; the configured
base model is actually Qwen2.5-1.5B-Instruct. The original scripts' filenames do
not define the base model version.

The launcher calls the LlamaFactory trainer, preserves the trajectory padding marker, and uses existing native support when present. An optional marker bridge is included for compatible installations; it does not change the language model.

## Explicit boundaries

This repository is a prepared local release candidate for the scene pipeline
and five adapters. It does not yet bundle trained model weights, final
checkpoint provenance, full third-party networks,
or CARLA Leaderboard agents. The preprocessing verification is not a claim that
all paper scores have been reproduced from this newly organized repository.

The cache readers and launchers now cover all five training paths. A one-step forward/backward/optimizer/checkpoint check is recorded in training_verification.json. This does not resolve checkpoint-to-paper-score provenance.
