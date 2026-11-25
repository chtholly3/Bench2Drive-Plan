# Bench2Drive evaluation adapters

This directory contains only the planner-specific evaluation bridge. It does
not vendor Bench2Drive, checkpoints, generated results, or map caches.

## Layout

- `common/`: one parameterized PID controller and one privileged route planner.
  All agents share the raster variant's route tracking and traffic-light lookup;
  BEV agents use its near/far points at offsets 20/200. The other agents consume
  the traffic-light result and do not use these two points for control.
- `pluto/`, `bev_mask/`, `bev_rgb/`, `instructdriver/`, `diffusion/`: one
  evaluation agent and its planner-specific feature/tool code.
- `scripts/build_bench2drive_team_code.py`: assembles the selected adapter into
  a new Bench2Drive `team_code` directory.

Example:

```bash
python scripts/build_bench2drive_team_code.py pluto /tmp/team_code_pluto
```

Use `/tmp/team_code_pluto/agent.py` as `TEAM_AGENT`.

## Evaluation configs

The `configs/` directory supplies model configurations, not training configs.
For Pluto, BEV Mask, BEV RGB and Diffusion, set `TEAM_CONFIG` to
`/absolute/path/to/CONFIG+/absolute/path/to/CHECKPOINT`. If the launcher appends
a run name, use `CONFIG+CHECKPOINT+RUN_NAME`.

| Planner | Config | Model code on `PYTHONPATH` |
| --- | --- | --- |
| Pluto | `configs/pluto.yaml` | `baselines/pluto/model` |
| BEV Mask | `configs/bev_mask.yaml` | `baselines/bev_mask/model` |
| BEV RGB | `configs/bev_rgb.yaml` | `baselines/bev_rgb/model` |
| Diffusion | `configs/diffusion.json` | `baselines/diffusion/model` |
| InstructDriver | `configs/instructdriver.env.example` | Not required |

Use absolute paths and select only the matching baseline model directory:
Pluto and the BEV models share the Python package name `src`. Configs remain
in this repository; the team-code assembly script does not copy them.

The BEV configs use 38 Mask channels and 3 RGB channels, with 80 output poses
over 8 seconds. Both disable backbone pretrained initialization because the
agent loads an evaluation checkpoint. Features are built by the agent, not a
nuPlan raster feature builder.

Diffusion reads JSON, not YAML. Its config includes the vector model settings
and embedded normalizers matching the local `ckpt_6_6/args.json`; training-only
settings and machine-specific paths are omitted. Use the normalizers belonging
to the selected checkpoint if evaluating a different training run.

InstructDriver does not read a model YAML. Edit and source its environment
template to select the base model and LoRA adapter; `unused+unused` preserves
the agent's two-field argument format. Map-cache paths for all planners remain
environment variables, listed below. These templates do not validate checkpoint
compatibility or launch Bench2Drive.

Runtime model code comes from the corresponding `baselines/<planner>/model`
directory by adding it to `PYTHONPATH`; weights are intentionally external.

Required environment variables:

| Planner | Variables |
| --- | --- |
| Pluto | `B2D_MAP_CACHE` |
| BEV Mask / BEV RGB | `B2D_RASTER_MAPS` |
| InstructDriver | `B2D_MAP_CACHE`, `B2D_INSTRUCT_BASE_MODEL`, `B2D_INSTRUCT_ADAPTER` |
| Diffusion | `B2D_MAP_CACHE`, `B2D_SPEED_LIMITS` |

Set `SAVE_PATH` to enable each agent's `save(tick_data)`: available raw camera
and BEV images, per-frame `meta/*.json`, and accumulated `metric_info.json`.
Images are saved without custom overlays. Frame filenames use the simulation
step so successive saves cannot overwrite each other. Sensors absent from an
agent's input are skipped. InstructDriver currently supplies metadata only.

The route planner's in-memory `save()` / `load()` snapshot the route index and
are retained separately from agent output saving.

PID uses predicted waypoints and measured speed only; it has no target argument.
The speed multiplier remains 10 for the other baselines and 2 for InstructDriver.
Ordinary RoutePlanner instances and unused navigation calculations were removed.
These adapters are maintained directly; the old destructive importer was retired.
