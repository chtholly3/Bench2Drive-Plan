# Scene pipeline reference

The scene pipeline extracts shared ground-truth information from Bench2Drive
annotations and maps. Each `SceneRecord` contains the actor states, map element
IDs, navigation information and traffic controls for one frame.

## Usage

### Read a recorded route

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

actors = record.actors
nearby_lane_ids = record.map_elements["lane_ids"]
future_ego = record.targets()
```

`MapStore` holds one town's geometry and spatial indexes and can be reused
across routes. `ScenePipeline.from_directory()` reads the `anno/*.json.gz`
files under a single route directory, sorted by frame number. `frame(i)` uses
a zero-based index into this sequence.

| Setting | Default | Meaning |
|---|---|---|
| `history_steps` | 21 | Current observation and 20 preceding observations. |
| `frame_interval` | 0.1 seconds | Time between recorded observations. |
| `radius` | 120 metres | Half-width of the square used to query nearby map elements. |

These settings are arguments to `ScenePipeline.from_directory()` and
`ScenePipeline()`.

`route_world` supplies the planned route as world XY points, with shape
`[R, 2]`, or `[R, 3]` when yaw is included. During offline preprocessing,
omitting it uses the recorded ego trajectory to identify the route's lanes.

### Use observations held in memory

For an online agent, supply its observed annotation dictionaries and planned
route:

```python
scene = ScenePipeline(
    observed_frames, maps,
    scenario_name="route_name",
    route_world=planned_route_world,
)
record = scene.frame(len(observed_frames) - 1, include_targets=False)
```

`observed_frames` is a chronological list of annotation dictionaries through
the current frame. `planned_route_world` uses the world-coordinate route
format described above.

## Coordinates and units

Scene positions, bounding-box vertices, map geometry and navigation targets
use CARLA's **left-handed world coordinates**, in metres. Actor heading is
world yaw in radians; `rotation_degrees` is `[pitch, roll, yaw]` in degrees.
Actor velocity and velocity-derived acceleration use world axes, in m/s and
m/s² respectively. Box dimensions are `[length, width, height]`, in metres.

The IMU measurements in `ego_state` use sensor axes aligned with the ego
vehicle: X forward, Y right, Z up. Its compass angle is measured clockwise
from north, which CARLA defines as negative world Y.

## SceneRecord fields

| Field | Format | Meaning |
|---|---|---|
| `index` | integer | Current frame index. |
| `ego_pose` | NumPy `[3]` | Current ego world `[x, y, yaw]`. |
| `ego_state` | dictionary | Ego speed, IMU measurements and steering. |
| `actors` | dictionary of arrays/lists | Dynamic actor histories, including ego. |
| `static_objects` | list of `ActorState` | Current static objects. |
| `navigation` | dictionary | Near/far navigation commands and target positions. |
| `map_elements` | dictionary of ID lists | Nearby `lane_ids` and `crosswalk_ids`. |
| `maps` | shared `MapStore` | Town geometry, topology, speed limits and spatial indexes. |
| `route_lane_ids` | list of lane IDs | Ordered lane sequence along the route. |
| `traffic_controls` | dictionary | `traffic_lights`, `traffic_signs` and `lane_rules`. |
| `lane_rules` | dictionary indexed by lane ID | Per-frame traffic-light and speed-limit information. |

### Ego pose

`record.ego_pose` is `[x, y, yaw]`: the current world position and heading of
the ego actor. XY is in metres and yaw is in radians.

### Ego state

`record.ego_state` provides these current-frame values:

| Key | Format | Source and meaning |
|---|---|---|
| `speed` | scalar, m/s | Forward speed reported by the Bench2Drive speedometer. |
| `acceleration` | NumPy `[3]`, m/s² | IMU accelerometer reading along sensor X, Y and Z, including gravity. |
| `angular_velocity` | NumPy `[3]`, rad/s | IMU gyroscope reading about sensor X, Y and Z. |
| `theta` | scalar, radians | IMU compass angle: 0 at north (negative world Y), π/2 at east (positive world X). |
| `steer` | scalar in `[-1, 1]` | Normalized vehicle steering command; positive values steer right. |

Bench2Drive mounts the IMU with zero roll, pitch and yaw relative to the
vehicle, so its axes align with the vehicle's forward/right/up axes. The
accelerometer reports approximately `[0, 0, 9.81]` when level and stationary.

### Actors

`record.actors` contains `N` dynamic actors present in the current frame,
including ego. Their histories are aligned by actor ID over `H` observations;
the default `H=21` includes the current observation at time index `-1`.
Actor IDs and class labels are stored once per actor.

| Key | Format | Meaning |
|---|---|---|
| `ids` | list, length `N` | Persistent actor IDs used for association. |
| `ego_index` | integer | Row index of ego in these arrays. |
| `position` | NumPy `[N, H, 3]` | World `[x, y, z]` locations. |
| `center` | NumPy `[N, H, 3]` | World bounding-box centres. |
| `heading` | NumPy `[N, H]` | World yaw in radians. |
| `rotation_degrees` | NumPy `[N, H, 3]` | Annotation rotations `[pitch, roll, yaw]` in degrees. |
| `velocity` | NumPy `[N, H, 3]` | Planar velocity constructed from annotated speed and yaw, with Z set to zero. |
| `speed` | NumPy `[N, H]` | Annotated scalar speed in m/s. |
| `acceleration` | NumPy `[N, H, 3]` | Adjacent world-velocity differences divided by the observation interval. |
| `size` | NumPy `[N, H, 3]` | Full box dimensions `[length, width, height]`, twice the annotated extent. |
| `vertices` | nested list `[N][H]` | Each valid entry is a world-coordinate NumPy `[V, 3]` box, normally eight vertices. |
| `distance` | NumPy `[N, H]` | Distance from the ego vehicle at that observation, in metres. |
| `is_static` | boolean NumPy `[N, H]` | Whether the annotation state equals `static`. |
| `valid_mask` | boolean NumPy `[N, H]` | Whether the actor is present at each history index. |
| `category` | list, length `N` | Semantic labels such as `vehicle`, `pedestrian` and `two_wheeler`. |
| `actor_class` | list, length `N` | Original annotation classes, such as `vehicle` and `walker`. |
| `type_id` | list, length `N` | Original simulator type IDs, such as a vehicle blueprint name. |
| `frame_indices` | NumPy `[H]` | History indices in chronological order. |
| `coordinate_frame` | string | `carla_world_lh`. |
| `heading_unit` | string | `radians`. |

Numerical arrays use `float64`, masks and flags use `bool`, and frame indices
are integers. Missing history entries have zero numeric values, `None` box
vertices and a false `valid_mask`. Acceleration is zero where an adjacent
valid velocity pair is unavailable, including the first history entry.

Semantic categories for dynamic actors are `ego_vehicle`, `vehicle`,
`pedestrian`, `two_wheeler`, `emergency_vehicle` and `open_door_vehicle`.
For example, an actor with annotation class `walker` has category
`pedestrian`; an ambulance has class `vehicle` and category `emergency_vehicle`.

### Static objects

`record.static_objects` contains current `ActorState` objects with these fields:

| Field | Format | Meaning |
|---|---|---|
| `id` | scalar | Actor identifier. |
| `actor_class` | string | Original annotation class. |
| `type_id` | string | Simulator type ID. |
| `semantic_category` | string | Semantic category, `static_object`. |
| `position`, `center` | NumPy `[3]` | World location and annotated box centre. |
| `yaw` | float | World yaw in radians. |
| `rotation_degrees` | NumPy `[3]` | Annotation rotation `[pitch, roll, yaw]` in degrees. |
| `speed`, `velocity` | scalar, NumPy `[3]` | Speed and world velocity in m/s; zero for stationary props whose annotations omit speed. |
| `size` | NumPy `[3]` | Full box dimensions `[length, width, height]`. |
| `vertices` | NumPy `[V, 3]` | World box vertices, normally eight. |
| `distance` | scalar | Distance from ego, in metres. |
| `is_static` | boolean | Whether the annotation state equals `static`. |

### Navigation

`record.navigation` contains the near and far navigation targets and their
associated command IDs:

| Key | Format | Meaning |
|---|---|---|
| `command_near` | integer | Navigation command at the near target. |
| `command_far` | integer | Navigation command at the far target. |
| `x_command_near`, `y_command_near` | scalars | Near target in world XY, in metres. |
| `x_command_far`, `y_command_far` | scalars | Far target in world XY, in metres. |

### Map

`record.maps` references the shared `MapStore` instance holding the processed
map for the whole town. Each frame accesses the same map object. Lane IDs are
`(road_id, lane_id)` tuples; crosswalk IDs are
`(road_id, "Trigger_Volumes", section_id)` tuples.

| MapStore field | Format | Meaning |
|---|---|---|
| `lane_info[id]` | three Shapely `LineString`s | Centreline, left boundary and right boundary. |
| `next_lane[id]` | list of lane IDs | Successor topology. |
| `crs_info[id]` | Shapely `Polygon` | Crosswalk geometry. |
| `lane_polygons[id]` | Shapely polygon geometry | Lane area constructed from its boundaries. |
| `speed_limit[id]` | scalar, m/s | Lane speed limit. |
| `has_speed_limit[id]` | boolean | Whether a speed-limit value is available. |

`record.map_elements` contains nearby `lane_ids` and `crosswalk_ids`. These
are the IDs of polygons intersecting the world-axis-aligned square centred
at ego, with half-width `radius`.

```python
for lane_id in record.map_elements["lane_ids"]:
    centerline, left_boundary, right_boundary = record.maps.lane_info[lane_id]
    center_points = list(centerline.coords)
    successors = record.maps.next_lane.get(lane_id, [])
```

`maps.query(xy, radius)` queries nearby IDs using the spatial indexes.
`maps.containing_lanes(xy)` returns the IDs of lane polygons containing a point.

### Route lane sequence

`record.route_lane_ids` is the ordered lane-ID sequence associated with
`route_world`. The pipeline identifies these lanes by matching route points
to lane polygons and their successor topology.

### Traffic lights

`record.traffic_controls["traffic_lights"]` is a list of `TrafficControl`
objects:

| Field | Format | Meaning |
|---|---|---|
| `id`, `kind`, `type_id` | scalar/string | Identifier, `traffic_light`, and simulator type ID. |
| `position`, `yaw`, `vertices` | `[3]`, float, `[V, 3]` | World position, yaw in radians and box vertices. |
| `trigger_center`, `trigger_yaw`, `trigger_extent` | `[3]`, float, `[3]` | World trigger centre, yaw in radians, and half-dimensions in metres. |
| `affects_ego` | boolean | Annotation flag indicating relevance to ego. |
| `light_state` | string | `RED`, `GREEN`, `YELLOW` or `UNKNOWN`. |
| `raw_state` | integer | Annotation code: 0 red, 1 green, 2 yellow, 3 unknown. |
| `lane_ids` | tuple of lane IDs | Lane polygons containing the trigger centre. |

### Traffic signs

`record.traffic_controls["traffic_signs"]` is a list of `TrafficControl`
objects for stop signs (`traffic.stop`), yield signs (`traffic.yield`) and
speed-limit signs (`traffic.speed_limit.*`). Cones, debris and warning boards
with `static.prop.*` type IDs belong to `record.static_objects`.
The geometric fields have the same formats as the light records:

| Field | Meaning |
|---|---|
| `id`, `kind`, `type_id` | Identifier, `traffic_sign`, and simulator type ID. |
| `position`, `yaw`, `vertices` | World position, yaw in radians and box vertices. |
| `trigger_center`, `trigger_yaw`, `trigger_extent` | Trigger geometry in world coordinates. |
| `affects_ego` | Annotation relevance flag. |

### Lane rules

`record.lane_rules[lane_id]` contains the current light association and speed
limit for each lane in `record.map_elements["lane_ids"]`, using the same
`radius` query. The same dictionary is available as
`record.traffic_controls["lane_rules"]`.

```python
{
    "traffic_light_state": "RED",  # RED / GREEN / YELLOW / UNKNOWN
    "traffic_light_id": 123,       # None when unassociated
    "speed_limit_mps": 8.33,
    "has_speed_limit": True,
}
```

Light associations use the trigger centre's lane containment and the
`affects_ego` flag. Speed limits come from the town's speed-limit records.

## Future supervision

Set `include_targets=True` when constructing the frame to access future labels.
The default horizon is 80 observations, or 8 seconds at the default interval.

### Ego trajectory

`record.targets(steps=80)` returns:

| Key | Format | Meaning |
|---|---|---|
| `trajectory` | NumPy `[T, 3]` | World `[x, y, yaw]`, starting one observation after the current frame. |
| `valid_mask` | boolean NumPy `[T]` | Whether each future observation exists. |
| `coordinate_frame` | string | `carla_world_lh`. |

Missing tail positions repeat the last valid pose and retain a false mask.
When the whole horizon is unavailable, positions and headings are zero.

### Actor trajectories

`record.actor_future(steps=80)` returns a dictionary with the same fields and
actor order as `record.actors`. Temporal arrays use shape `[N, T, ...]`; IDs
and class labels remain per-actor lists. Missing observations have zero
numeric fields, `None` vertices and a false mask.

## Original annotation

`record.raw_annotation()` returns the current frame's original annotation
dictionary, including fields beyond the structured interface described above.
