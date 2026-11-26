# Scene pipeline reference

The scene pipeline extracts shared ground-truth information from Bench2Drive
annotations and maps. For each frame it returns a `SceneRecord`, which an
adapter converts into model inputs and training targets.

## Use the pipeline

```python
from b2d_plan.scene_pipeline import MapStore, ScenePipeline

maps = MapStore.from_npz(
    "data/maps/Town01_HD_map.npz",
    speed_limits="data/speed_limits",
    cache_dir="cache/maps",
    legacy_repairs=True,  # For the older v0.0.3 maps.
)
scene = ScenePipeline.from_directory(
    "data/routes/HardBreakRoute_Town01_Route32_Weather6", maps,
)
record = scene.frame(25, include_targets=True)

history = record.actors
nearby_lane_ids = record.map_elements["lane_ids"]
future_ego = record.targets()
```

Load a town's `MapStore` once and reuse it across routes. `ScenePipeline` manages
one route; `frame(i)` constructs the scene for zero-based frame index `i`.
The defaults are 21 history observations at 0.1-second intervals and a
120-metre map query radius. Set `history_steps`, `frame_interval`, or `radius`
in `ScenePipeline.from_directory(...)` when needed. Nearby map elements are
selected by intersection with the square centred at the ego position, extending
`radius` metres along each world XY axis.

The default future horizon is 80 observations. Reading future labels requires
`include_targets=True`. During offline training, the recorded ego trajectory
also supplies the route when `route_world` is omitted.

For inference, supply the planned route explicitly and disable future labels:

```python
scene = ScenePipeline.from_directory(
    route_directory, maps, route_world=planned_route_world,
)
record = scene.frame(i, include_targets=False)
```

`planned_route_world` is a NumPy array `[R, 2]` of world XY points, optionally
`[R, 3]` with yaw. For an agent holding observed annotation dictionaries in
memory, use `ScenePipeline(observed_frames, maps, scenario_name="route_name",
route_world=planned_route_world)` and request the latest observed frame.

## Coordinates and units

Positions, map geometry, route/navigation XY, actor velocity and derived actor
acceleration use CARLA's **left-handed world axes**. Positions and box sizes
are in metres, speed is in m/s, and actor yaw is CARLA yaw in radians.
`rotation_degrees` retains the original degree-valued rotation vector.

The adapter performs any handedness change, transformation into the current
ego frame, angle conversion, and normalization required by its model. The
`ego_state` sensor fields retain their annotation conventions; do not assume
that its acceleration or angular velocity is expressed in world axes.

## SceneRecord fields

| Field | Format | Meaning |
|---|---|---|
| `index` | integer | Current frame index. |
| `ego_pose` | NumPy `[3]` | Current ego world `[x, y, yaw]`. |
| `ego_state` | dictionary | Ego speed, sensor values and steering; detailed below. |
| `actors` | dictionary of arrays/lists | Dynamic actor histories, including ego. |
| `frame_data` | `SceneFrame` | Parsed current-frame actor and control-facility records. |
| `static_objects` | list of `ActorState` | Current static objects. |
| `navigation` | dictionary | Near/far commands and target positions. |
| `map_elements` | dictionary of ID lists | Nearby `lane_ids` and `crosswalk_ids`. |
| `maps` | shared `MapStore` | Town geometry, topology, speed limits and spatial indexes. |
| `route_lane_ids` | list of lane IDs | Route-associated lane sequence. |
| `lane_rules` | dictionary indexed by lane ID | Associated light state and speed limit. |
| `traffic_controls` | dictionary | Traffic lights, signs and `lane_rules`. |

`SceneRecord` references its map and route context; it does not copy the full
town map into each frame. The preprocessing command saves adapter outputs,
not the `SceneRecord` itself.

### Dynamic actor histories

`record.actors` contains the following fields. `N` is the number of dynamic
actors currently present, including ego; `H` is the history length. The default
`H=21` includes the current observation as the last entry. Numerical history
arrays currently use `float64`, validity masks use `bool`, and frame indices
are integers. The adapter can cast features to its model's required dtype.

| Key | Format | Meaning |
|---|---|---|
| `ids` | list, length `N` | Persistent actor IDs used for association. |
| `position` | NumPy `[N, H, 3]` | World `[x, y, z]` actor locations. |
| `heading` | NumPy `[N, H]` | World yaw in radians. |
| `velocity` | NumPy `[N, H, 3]` | Planar velocity derived from annotated speed and yaw; z is zero. |
| `speed` | NumPy `[N, H]` | Annotated scalar speed. |
| `acceleration` | NumPy `[N, H, 3]` | Backward velocity differences between adjacent valid observations. |
| `size` | NumPy `[N, H, 3]` | Full box dimensions `[length, width, height]`, twice the annotated extent. |
| `valid_mask` | boolean NumPy `[N, H]` | Whether the actor exists at each history index. |
| `category` | list, length `N` | Current semantic categories. |
| `actor_class` | list, length `N` | Current annotation classes. |
| `type_id` | list, length `N` | Current original simulator type IDs. |
| `frame_indices` | NumPy `[H]` | History indices in chronological order. |
| `coordinate_frame` | string | `carla_world_lh`. |
| `heading_unit` | string | `radians`. |

The shared pipeline does not apply a distance or actor-count cap. It associates
all currently present dynamic actor IDs across history. Previously observed
actors that have disappeared from the current frame are not added to this
array. Missing and out-of-range observations are zero-filled with a false
`valid_mask`; adapters must use the mask rather than interpret those zeros as
valid positions. Acceleration is zero when an adjacent valid velocity pair is
unavailable, including at the first history entry.

`record.history` exposes the same history as an `ActorSequence`, with additional
`current` and `observations` fields. `current[j]` is the current `ActorState`;
`observations[j][t]` is its historical `ActorState`, or `None` when missing.
Its array attributes use the same shapes as the dictionary above.

Semantic categories are `ego_vehicle`, `vehicle`, `pedestrian`, `two_wheeler`,
`emergency_vehicle`, `open_door_vehicle`, and `static_object`. Static objects
are supplied separately. Model-specific class IDs, filtering, ordering and
capacity limits belong in the adapter.

### Current actors and static objects

`record.frame_data` contains `ego`, `actors`, `static_objects`, `traffic_lights`,
`traffic_signs`, `ego_state`, `navigation`, `index`, and `by_id`.
`actors` includes ego; `by_id` maps dynamic actor IDs to current `ActorState`s.

An `ActorState` exposes:

| Field | Format | Meaning |
|---|---|---|
| `id`, `actor_class`, `type_id`, `semantic_category` | scalar/string | Identity and classification. |
| `position` | NumPy `[3]` | Original actor location. |
| `center` | NumPy `[3]` | Annotated box centre; falls back to location if missing. |
| `yaw` | float | Yaw in radians. |
| `rotation_degrees` | NumPy `[3]` | Original rotation vector in degrees. |
| `speed`, `velocity` | float, NumPy `[3]` | Annotated speed and derived world velocity. |
| `size` | NumPy `[3]` | Full box dimensions `[length, width, height]`. |
| `vertices` | NumPy `[V, 3]` or empty array | Original world box vertices, normally eight. |
| `distance` | float | Annotated distance, or distance from ego if missing. |
| `is_static` | boolean | Whether the annotation state explicitly equals `static`. |

`is_static` reflects that annotation field; it is not inferred from zero speed.

### Ego state and navigation

`record.ego_state` has `speed` (scalar), `acceleration` (`[3]`), `steer` (scalar),
`angular_velocity` (`[3]`), and `theta` (scalar). Sensor fields are copied from
the annotation without coordinate conversion. Missing fields are filled with
zeros; speed falls back to the current ego actor's annotated speed.

`record.navigation` retains the available annotation fields:

- `command_near`, `command_far`: original navigation command IDs.
- `x_command_near`, `y_command_near`: near target in world XY.
- `x_command_far`, `y_command_far`: far target in world XY.

Absent navigation fields are omitted. Command remapping, embedding and route
feature construction are handled by the adapter.

### Maps and route

Lane IDs are `(road_id, lane_id)` tuples. Crosswalk IDs are
`(road_id, "Trigger_Volumes", section_id)` tuples.

| MapStore field | Format | Meaning |
|---|---|---|
| `lane_info[id]` | list of three Shapely `LineString`s | Centreline, left boundary and right boundary. |
| `next_lane[id]` | list of lane IDs | Successor topology. |
| `crs_info[id]` | Shapely `Polygon` | Crosswalk geometry. |
| `lane_polygons[id]` | Shapely polygon geometry | Lane area constructed from its boundaries. |
| `speed_limit[id]` | float | Lane speed limit in m/s. |
| `has_speed_limit[id]` | boolean | Whether the lane has a valid speed-limit value. |

Use `record.map_elements` to select nearby IDs, then retrieve geometry from
`record.maps`. For example:

```python
for lane_id in record.map_elements["lane_ids"]:
    centerline, left_boundary, right_boundary = record.maps.lane_info[lane_id]
    center_points = list(centerline.coords)
    successors = record.maps.next_lane.get(lane_id, [])
```

`maps.query(xy, radius)` returns nearby lane/crosswalk IDs;
`maps.containing_lanes(xy)` returns lane IDs containing a world XY point.
STRtrees provide the spatial queries. Cropping, resampling and any conversion
to model map tokens remain adapter-specific.

### Traffic lights, signs and lane information

`record.traffic_controls` contains `traffic_lights`, `traffic_signs`, and
`lane_rules`. Lights/signs are lists of `TrafficControl` objects with these fields:

| Field | Format | Meaning |
|---|---|---|
| `id`, `kind`, `type_id` | scalar/string | Facility identity and type. |
| `position`, `yaw`, `vertices` | `[3]`, float, `[V, 3]` | World location, yaw in radians and box vertices. |
| `trigger_center`, `trigger_yaw`, `trigger_extent` | `[3]`, float, `[3]` | Trigger volume centre, yaw in radians and half-dimensions. |
| `affects_ego` | boolean | Original annotation flag. |
| `light_state` | string | `RED`, `GREEN`, `YELLOW`, or `UNKNOWN`. |
| `raw_state` | integer | Original light-state code: 0 red, 1 green, 2 yellow, 3 unknown. |
| `lane_ids` | tuple of lane IDs | Lanes containing the light's trigger centre. |

Sign records use the default unknown light state. `record.lane_rules[lane_id]`
contains:

```python
{
    "traffic_light_state": "RED",  # UNKNOWN if not associated
    "traffic_light_id": 123,       # None if not associated
    "speed_limit_mps": 8.33,       # 0.0 if unavailable
    "has_speed_limit": True,
}
```

The light association uses trigger-centre containment and the `affects_ego`
flag. It does not infer right-of-way. Speed limits are associated once during
map processing; light states are updated for each frame.

## Future supervision

`record.targets(steps=80)` returns the ego future in world coordinates:

| Key | Format | Meaning |
|---|---|---|
| `trajectory` | NumPy `[T, 3]` | Future `[x, y, yaw]`, starting one observation after the current frame. |
| `valid_mask` | boolean NumPy `[T]` | Whether each future observation exists. |
| `coordinate_frame` | string | `carla_world_lh`. |

`T` is the requested number of steps. Missing tail positions repeat the last
valid pose; the mask remains false. With no valid future observations, values
are zero. The adapter converts these poses to its model's output convention.

For other actors, `record.actor_future(steps=80)` returns an `ActorSequence`
with the same IDs as the current dynamic actors and arrays shaped `[N, T, ...]`.
Both future methods require `include_targets=True`.

## Adapter outputs

The registered adapter receives a `SceneRecord` and returns:

```python
{
    "inputs": model_inputs,
    "targets": training_targets,
    "format": "my_planner",
}
```

The dictionary contents are model-specific. Put observations in `inputs` and
future supervision in `targets`. For inference, return an empty `targets`
dictionary and do not read future observations. The preprocessing command
adds the route name, frame index and cache-format version before saving. By
default, samples are saved as PKL. An adapter may implement
`save_sample(sample, path)` and return the actual saved path to select its own
storage format. The BEV adapters use this hook to save compressed uint8 NPZ
rasters and targets; training restores the original float32 model inputs.

For fields outside this reference, `record.raw_annotation()` returns the
current original annotation through the pipeline's cached reader. The five
included adapters use the structured fields described above.
