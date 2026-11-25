# Bench2Drive evaluation adapters

This directory contains only the planner-specific evaluation bridge. It does
not vendor Bench2Drive, checkpoints, generated results, or map caches.

## Layout

- `common/`: one parameterized PID controller plus the two route-planning
  implementations found across the evaluated agents (`vector_*` and
  `raster_*`). They remain separate because their behavior is not identical.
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

The imported agents omit frame dumps, metric JSON dumps, and plotting helpers.
The route planner's in-memory `save()` / `load()` operations are retained:
those snapshot a route index for forecasting and are part of planner behavior.

The two route variants were identified by comparing every `planner.py` under
the local evaluated `team_code*` directories. After normalizing line endings,
there are exactly two implementations. The raster implementation is bundled
in seven directories and the vector implementation in five; two of the seven
raster copies (InstructDriver variants) are imported but never instantiated.

## Maintainer import

`scripts/import_bench2drive_evaluation.py` records the local provenance and
repeatable cleanup. Run it with Python 3.9+ after intentionally updating the
source agents, then review the resulting diff.
