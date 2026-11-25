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

Use `/tmp/team_code_pluto/agent.py` as `TEAM_AGENT`. The agent configuration is
`CONFIG+CHECKPOINT`, matching the existing Bench2Drive launcher convention.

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
