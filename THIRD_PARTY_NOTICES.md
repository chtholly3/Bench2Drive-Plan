# Third-party provenance

The numerical and text feature recipes in `b2d_plan/adapters/` and `b2d_plan/scene_pipeline/` were extracted from
the local Bench2Drive-Plan adaptations of the following projects:

- PLUTO: https://github.com/jchengai/pluto
- Diffusion Planner: https://github.com/ZhengYinan-AIR/Diffusion-Planner
- InstructDriver: see the original project README and paper citation.
- Bench2Drive / CARLA data conventions:
  https://github.com/Thinklab-SJTU/Bench2Drive
- nuPlan feature/traffic-light conventions:
  https://github.com/motional/nuplan-devkit

Their original algorithm provenance is retained in `docs/source_manifest.json`.
Only feature preparation code is included here; network implementations and
third-party pretrained parameters are not redistributed by this package.

This local release candidate has not been assigned a new blanket license.
Before public publication, verify the applicable upstream licenses and retain
required copyright/license notices for copied portions. Original project URLs
and license files must be pinned alongside any subsequently bundled networks.
