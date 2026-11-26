# Reference evaluation agents

Reference agents and configuration templates for integrating our five baselines
with Bench2Drive. These handle planner inputs, inference and vehicle controls;
simulator setup, scenario execution and scoring follow
[Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) and its CARLA environment.

| Baseline | Agent | Configuration |
| --- | --- | --- |
| PLUTO | [agent.py](pluto/agent.py) | [pluto.yaml](configs/pluto.yaml) |
| BEV-Mask | [agent.py](bev_mask/agent.py) | [bev_mask.yaml](configs/bev_mask.yaml) |
| BEV-RGB | [agent.py](bev_rgb/agent.py) | [bev_rgb.yaml](configs/bev_rgb.yaml) |
| InstructDriver | [agent.py](instructdriver/agent.py) | [environment template](configs/instructdriver.env.example) |
| Diffusion Planner | [agent.py](diffusion/agent.py) | [diffusion.json](configs/diffusion.json) |

`common/` contains shared control and route-planning utilities. Model code is
reused from `baselines/<planner>/model`; checkpoints, map caches and the simulator
are not included.

The [assembly helper](../../scripts/build_bench2drive_team_code.py) copies one
agent and its utilities into a new `team_code` directory:

```bash
python scripts/build_bench2drive_team_code.py pluto /tmp/team_code_pluto
```

Use the resulting `agent.py` as `TEAM_AGENT` and add only the corresponding model
directory to `PYTHONPATH`. PLUTO, BEV-Mask, BEV-RGB and Diffusion accept
`CONFIG+CHECKPOINT` as `TEAM_CONFIG` (optionally followed by `+RUN_NAME`), using
absolute paths. Configs remain in this repository. InstructDriver reads its
base model and LoRA adapter paths from the environment template instead.

Map paths use `B2D_MAP_CACHE` for PLUTO, InstructDriver and Diffusion,
`B2D_RASTER_MAPS` for the BEV agents, and additionally `B2D_SPEED_LIMITS` for
Diffusion. Set `SAVE_PATH` only when agent output saving is needed.
