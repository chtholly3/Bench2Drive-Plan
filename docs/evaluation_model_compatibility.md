# Evaluation model/config compatibility audit

This audit compares the evaluation sources found on the workstation with the
training code currently committed in this repository. It deliberately does not
choose between incompatible experiment variants.

## Planner identification

`/data/wangshengzhe/b2d/Bench2Drive/leaderboard/team_code_gt` is Diffusion
Planner code. Its active local launcher uses the vector-only `diffusion_agent.py`
with `Diffusion-Planner/ckpt_6_6/args.json`. A second
`diffusion_agent_camera.py` is a distinct camera-fusion experiment and is not
the default fifth adapter in this import.

## Items requiring manual confirmation

### Pluto

- The evaluation directory contains four agent variants (`pluto_agent.py`,
  `pluto_agent2.py`, `pluto_agent3.py`, and `pluto_agent_C.py`). The compact
  adapter currently imports `pluto_agent.py`; confirm that this is the result
  variant intended for publication.
- The scalar model settings in local `leaderboard/pluto_model.yaml` match the
  repository's `pluto_training.json` model block.
- Model implementations are not identical. Local `pluto-main` differs in
  `agent_encoder.py`, `planning_decoder.py`, `pluto_model.py`, and
  `pluto_trainer.py`. The repository also has experiment-only decoder files
  `planning_decoder_A.py`, `_B.py`, and `_D.py`. A checkpoint should be tested
  with `strict=True` (or its missing/unexpected keys recorded) before release.

### BEV Mask and BEV RGB

- The active evaluation config is `leaderboard/raster_model.yaml`: ResNet-50,
  38 input channels, 80 poses over 8 seconds, and `pretrained: false`.
- The checked-in BEV training constructor uses 38 channels for Mask and 3 for
  RGB, so one YAML cannot represent both. Publish separate evaluation configs.
- Local Mask model code (`b2d_bevmask`) differs from the checked-in Mask model
  in model construction, device transfer, first-convolution initialization,
  objective, and metrics. This is checkpoint-sensitive.
- The local leaderboard has both `raster_model.py` and
  `raster_camera_model.py`; `team_code_mask/raster_agent_cam.py` is a separate
  camera experiment and is not imported as the BEV Mask baseline.
- Both agents require prebuilt town rasters. The former hard-coded
  `/data/swyl/b2d_map_h5` is now the `B2D_RASTER_MAPS` environment variable.

### InstructDriver

- The evaluation agent ignores its `CONFIG+CHECKPOINT` fields and loads a Qwen
  base plus a PEFT adapter. The former machine paths are now explicit
  `B2D_INSTRUCT_BASE_MODEL` and `B2D_INSTRUCT_ADAPTER` variables.
- The repository training default names `Qwen/Qwen2.5-1.5B-Instruct`, matching
  the local base model family, but the evaluated adapter was local
  `checkpoint-22017`. Confirm that this adapter corresponds to the committed
  SFT configuration/dataset revision.
- The evaluation wrapper merges the LoRA adapter before inference; training
  artifacts may instead be an unmerged PEFT checkpoint.

### Diffusion

- The vector model implementation is code-identical to the repository baseline
  after ignoring caches and a local-only `control/` directory.
- Vector args differ only in paths/output fields and pretrained initialization:
  local evaluation args use no `pretrained_model_path`, while the repository
  template names `checkpoints/model.pth`.
- The camera checkpoint is incompatible with the current repository template
  unless its camera branch is added. Its args add `use_camera`, image/token
  sizes, camera backbone/gating/dropout settings, and use batch size 256,
  learning rate `1e-4`, 60 epochs, no data augmentation, and weight decay
  `0.01` (repository defaults: 2048, `5e-4`, 400, augmentation enabled, no
  camera fields).
- Camera model files differ across encoder, decoder, mixer, sampling, guidance,
  loss, dataset, augmentation, and training utilities. Do not load the camera
  checkpoint with the vector-only model.

## Release checks

For each selected checkpoint, record the exact config, model-source commit,
normalization file, checkpoint SHA-256, and `load_state_dict` missing/unexpected
keys. Run one short Bench2Drive route before claiming reproducibility.
