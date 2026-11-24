# Third-party source attribution

Bench2Drive-Plan includes model and feature code adapted from:

- PLUTO: https://github.com/jchengai/pluto
- Diffusion Planner: https://github.com/ZhengYinan-AIR/Diffusion-Planner
- InstructDriver: the local baseline prompt/label implementation; training uses
  the included LlamaFactory source, https://github.com/hiyouga/LLaMA-Factory
- BEV-Mask / BEV-RGB: nuPlan raster-model and training APIs,
  https://github.com/motional/nuplan-devkit
- Bench2Drive annotations and map conventions:
  https://github.com/Thinklab-SJTU/Bench2Drive

Model source is under `baselines/<method>/model`. Original source headers are
preserved. LlamaFactory's Apache-2.0 license and the nuPlan license notice are
included beside their sources. The local PLUTO and Diffusion source directories
did not contain license files; their attribution is recorded here without
assigning a new license to those portions. No blanket license is assigned by
this local release candidate.

Original feature-source hashes are in `docs/source_manifest.json`. Bundled
model-source hashes and local source locations are in `docs/bundled_sources.json`.
Weights, Bench2Drive data, CARLA and simulator/evaluation assets are not included.
