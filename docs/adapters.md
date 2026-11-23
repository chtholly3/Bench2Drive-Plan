# Scene and adapter contracts

## Shared scene record

- Right-handed world coordinates: `(CARLA x, -CARLA y)`; yaw is negated and
  converted to radians. Actor arrays are further transformed into the current
  ego frame. `actors.size` is full `[length,width]` in metres.
- Persistent actor IDs associate 21 observations at 10 Hz. Missing observations
  are zero padded and have a false validity mask. No negative frame wraparound.
- Actor histories expose position, yaw, velocity, acceleration, size, category,
  and original type IDs. Native adapters preserve their own category encodings.
- MapStore contains centerlines, left/right boundaries, successor topology,
  crosswalks, per-lane speed limits and validity. Geometry stays in world RH
  coordinates. STRtrees implement polygon intersection and containment queries.
- Traffic signs/lights, static props, and near/far navigation fields are retained
  from the annotation records. The native recipes implement their original
  traffic-light association and one-hot/enum conventions.
- `SceneRecord.targets()` returns 80 future local `[x,y,yaw]` poses plus validity;
  padded tail poses repeat the last valid pose. Labels are never input fields.

Native algorithms consume the same shared map context and annotation accessor.
They intentionally retain distinct temporal sampling, categories, and native
normalization rather than silently forcing all five models to use one encoding.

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
`route_world`. Native actor histories are limited to the current observation.
The package accepts Bench2Drive-format simulator snapshots; CARLA collection,
synchronization, actor filtering policy, and control execution remain in the
agent wrapper. This package does not supply an alternate simulator protocol.

Planner outputs must be local position trajectories, not displacement increments.
`b2d_plan.adapters.trajectory.to_carla_world()` converts local RH XY positions to
CARLA world XY. Pass the result to the official Bench2Drive trajectory controller;
do not replace its control/scoring logic when reporting benchmark scores.
