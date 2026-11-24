# Third-party source attribution

Bench2Drive-Plan includes model and feature code adapted from:

- PLUTO: https://github.com/jchengai/pluto
- Diffusion Planner: https://github.com/ZhengYinan-AIR/Diffusion-Planner
- InstructDriver: prompt and trajectory-label preparation; training uses
  the included LlamaFactory source, https://github.com/hiyouga/LLaMA-Factory
- BEV-Mask / BEV-RGB: nuPlan raster-model and training APIs,
  https://github.com/motional/nuplan-devkit
- Bench2Drive annotations and map conventions:
  https://github.com/Thinklab-SJTU/Bench2Drive

Model source is under `baselines/<method>/model`. Original source headers and
available upstream license notices are retained alongside the code.

Weights, Bench2Drive data, CARLA and simulator/evaluation assets are not included.
