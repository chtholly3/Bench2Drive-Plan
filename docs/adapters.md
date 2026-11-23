# Scene and adapter contracts

## Shared scene record

Public scene geometry uses CARLA world left-handed coordinates, in metres. Yaw
is CARLA yaw in radians; velocity and acceleration follow the same world axes.
Adapters convert both position/vector axes and yaw to their model conventions.
Full box size is `[length,width,height]`, not half extent.

`ScenePipeline` loads a town map and builds its geometry/indexes once. Route
initialization reads ego poses and associates the route with lanes. `frame(i)`
associates the current dynamic actor IDs with 21 observations at 10 Hz. There is
no distance or top-K cap in the shared history. Actors no longer present at i
are not added merely because they existed earlier. Missing observations have a
false validity mask. Acceleration is a backward velocity difference, with zero
for invalid adjacent observations.

Decompressed annotations and parsed observations each have a route-local
128-frame LRU cache. Overlapping history windows reuse parsed frames and match
actors by ID; final history arrays are built for each requested frame. The LRU
is a preprocessing optimization, not the on-disk training cache.

`SceneFrame` stores ego, dynamic actors, static objects, lights/signs, ego state,
and navigation. `lane_rules` associates nearby lane IDs with traffic-light
state/ID and speed-limit value/validity. Light association follows the baseline
trigger-volume containment and affects-ego conventions; it is not a new traffic
rule engine. Unassociated lights remain UNKNOWN and missing limits are invalid.
MapStore retains town-level centerlines, boundaries, successors and crosswalks,
with STRtrees for containment/intersection. SceneRecord references this map;
it does not copy it per frame. Its map_elements field contains nearby IDs.

`raw_annotation()` is an explicit escape hatch for additional planners. None of
the five included adapters calls it. Native category encodings, sorting,
sampling, and feature construction operate on the shared structured data.
Future labels are built only when requested for offline training; shared
`targets()` returns world-LH ego poses with validity, and adapters convert them.
Do not use labels as inference inputs.

Full-data statistics: 1,000 routes and 247,656 frames; current dynamic actors
including ego have mean 12.99, median 11, P95 27, P99 38 and maximum 55. See
[complete statistics](actor_statistics.json) and `scripts/actor_statistics.py`.

## Five native formats

| Adapter | Main input | Convention |
|---|---|---|
| PLUTO | agent/map/static/reference dictionaries and ego state | 21 actor history steps; 20 samples per map edge; candidate route reference lines; ego-local positions |
| Diffusion Planner | ego state, neighbor history, static objects, lanes and route lanes | ego `[10]`; neighbors `[32,21,13]`; static `[5,10]`; lanes `[70,20,14]`; route lanes `[25,20,12]` |
| InstructDriver | `instruction`, `input` text | Original prompt; up to 10 agents; optional SFT output and `traj_pad_start_char`; 16 poses over 8 seconds |
| BEV-Mask | `raster` | float32 `[38,300,300]`, no `/255`; 3 static channels plus 7 groups x 5 history samples |
| BEV-RGB | `raster` | float32 RGB `[300,300,3]` in `[0,1]`; original colors and 21-frame history tinting |

PLUTO supervision contains agent future fields/targets/masks, reference-line future
projections, and cost maps used by the training loss. Cost maps depend on full-log
stationary classification and are therefore kept in targets, not model inputs. Diffusion supervision contains its four original future arrays and
masks. Raster supervision is local `[80,3]` trajectory plus a validity mask.
Adapters return `{'inputs': ..., 'targets': ..., 'format': ...}`.

Diffusion lane cropping and route ordering are preserved in its native recipe.
PLUTO's native map token construction retains its own full-lane sampling. These
are model-specific choices, not a global change to every model's map input.

## Training integration

The ready-to-run cache readers and launchers are documented in [training.md](training.md). They preserve the upstream model/loss APIs while replacing raw-data loading.


PLUTO: wrap tensor-converted inputs in the upstream `PlutoFeature`. For the
original training objective, restore `agent.target`, append the future validity
mask to the history validity mask, and restore reference `future_projection`.
A helper is provided as `PlutoAdapter.training_features(sample)`.
Do not run the upstream coordinate normalizer a second time.

Diffusion Planner: apply the upstream observation/state normalizers exactly as
in its trainer. The adapter produces local **unnormalized** values. Export the
native NPZ layout with:

```bash
python scripts/export_diffusion.py --samples outputs/diffusion/ROUTE --output data/diffusion
```

InstructDriver: optional SFT labels come from the original trajectory-to-text
recipe and preserve the padding marker. Export Alpaca-style JSON with:

```bash
python scripts/export_llamafactory.py --samples outputs/instructdriver/ROUTE --output data/b2d_base/train.json
```

The model actually configured in the provided LlamaFactory settings is
`Qwen/Qwen2.5-1.5B-Instruct`, despite the historical YAML filename containing
`qwen3`. Register the exported JSON in LlamaFactory's `dataset_info.json`, then
use `configs/instructdriver_sft.yaml`. Existing custom trajectory/padding loss
changes in LlamaFactory are not replaced by preprocessing; see source selection.

Raster: wrap the adapter's float32 `raster` in the upstream nuPlan `Raster`
feature container; preserve the CHW/HWC distinction. Use `valid_mask` as the
trajectory availability mask.

## Raster map and stationary-vehicle policy

Both raster adapters use the original H5 road/lane map. Recreate it from a
processed town cache with:

```bash
python scripts/build_raster_map.py --map-cache Town01_HD_map_processed.pkl --output Town01.h5
```

The original offline raster builder classifies parked vehicles by comparing
their first and last positions over the full recorded route. Use
`stationary_policy='full_log'` **only for offline training compatibility**.
The default `observed` policy uses observations through the current frame;
this avoids future leakage but may classify a newly observed car differently.
An online implementation can use simulator static flags instead. Do not claim
pixel parity between these different policies.

BEV-Mask samples five history frames and prepends startup padding. BEV-RGB
retains all 21 frames and its original trailing startup padding. The difference
is preserved, not silently harmonized.

## Inference and trajectory outputs

Create records with `include_targets=False` and an explicit planned
`route_world`. Actor histories use only observations at or before the current frame.
The package accepts Bench2Drive-format simulator snapshots; CARLA collection,
synchronization, actor filtering policy, and control execution remain in the
agent wrapper. This package does not supply an alternate simulator protocol.

Planner outputs must be local position trajectories, not displacement increments.
`b2d_plan.adapters.trajectory.to_carla_world()` converts local RH XY positions to
CARLA world XY. Pass the result to the official Bench2Drive trajectory controller;
do not replace its control/scoring logic when reporting benchmark scores.
