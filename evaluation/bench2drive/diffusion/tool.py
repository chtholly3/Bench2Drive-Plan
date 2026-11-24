import torch
import warnings
import joblib
from typing import Any, Dict, List, Tuple, Set
from collections import Counter, deque
import logging
import pickle
import math
import os
from pathlib import Path
import matplotlib.pyplot as plt
from os.path import join
import gzip, json, pickle
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon, LineString, MultiLineString, Point, MultiPoint, box
from srunner.scenariomanager.carla_data_provider import *
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from shapely.ops import snap, linemerge
from shapely.strtree import STRtree
import cv2
import carla
from scipy import ndimage
from scipy.spatial import cKDTree
CACHE_PATH = os.environ['B2D_MAP_CACHE']
SPEED_LIMIT_PATH = os.environ['B2D_SPEED_LIMITS']
SPEED_LIMIT_TREE = None
SPEED_LIMIT_VALUES = None
SPEED_LIMIT_MAX_DIST = 3.0
SPEED_LIMIT_BY_LANE: Dict[Any, Tuple[float, bool]] = {}
SPEED_LIMIT_MAP_NAME = None

def _lane_speed_cache_file(map_name: str) -> Path:
    return Path(SPEED_LIMIT_PATH) / f'{map_name}_lane_speed_cache.pkl'

def _load_lane_speed_cache(map_name: str) -> bool:
    global SPEED_LIMIT_BY_LANE
    cache_file = _lane_speed_cache_file(map_name)
    if not cache_file.exists():
        return False
    try:
        with open(cache_file, 'rb') as f:
            data = pickle.load(f)
        if not isinstance(data, dict):
            return False
        SPEED_LIMIT_BY_LANE = data
        pass
        return True
    except Exception as e:
        warnings.warn(f'[speed_limit] failed to load lane cache {cache_file}: {e}')
        return False

def _save_lane_speed_cache(map_name: str) -> None:
    cache_file = _lane_speed_cache_file(map_name)
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump(SPEED_LIMIT_BY_LANE, f, protocol=pickle.HIGHEST_PROTOCOL)
        pass
    except Exception as e:
        warnings.warn(f'[speed_limit] failed to save lane cache {cache_file}: {e}')

def _build_or_update_lane_speed_cache(map_name: str, lane_info: Dict[Any, Any]) -> None:
    if not lane_info:
        return
    if SPEED_LIMIT_TREE is None or SPEED_LIMIT_VALUES is None:
        return
    missing_lane_keys = [k for k in lane_info.keys() if k not in SPEED_LIMIT_BY_LANE]
    if not missing_lane_keys:
        return
    for lane_key in missing_lane_keys:
        centerline_world = np.asarray(lane_info[lane_key][0].coords, dtype=np.float32)
        speed, has = _lookup_lane_speed_limit(centerline_world_rh=centerline_world, lane_key=None)
        SPEED_LIMIT_BY_LANE[lane_key] = (float(speed), bool(has))
    _save_lane_speed_cache(map_name)

def init_speed_limit_lookup(map_name: str, lane_info: Dict[Any, Any]=None) -> bool:
    """Load speed-limit points once and precompute/cache lane_key -> (speed, has_speed_limit)."""
    global SPEED_LIMIT_TREE, SPEED_LIMIT_VALUES, SPEED_LIMIT_BY_LANE, SPEED_LIMIT_MAP_NAME
    SPEED_LIMIT_MAP_NAME = map_name
    SPEED_LIMIT_BY_LANE = {}
    cache_loaded = False
    if not SPEED_LIMIT_PATH:
        warnings.warn('[speed_limit] SPEED_LIMIT_PATH is empty, speed limit lookup disabled.')
        SPEED_LIMIT_TREE, SPEED_LIMIT_VALUES = (None, None)
        return False
    cache_loaded = _load_lane_speed_cache(map_name)
    speed_file = Path(SPEED_LIMIT_PATH) / f'{map_name}_speed_limits.npy'
    if not speed_file.exists():
        if cache_loaded:
            SPEED_LIMIT_TREE, SPEED_LIMIT_VALUES = (None, None)
            return True
        warnings.warn(f'[speed_limit] missing file: {speed_file}')
        SPEED_LIMIT_TREE, SPEED_LIMIT_VALUES = (None, None)
        return False
    try:
        map_data = np.load(str(speed_file), allow_pickle=True).item()
        locations = np.asarray(map_data.get('locations'), dtype=np.float32)
        speed_limits = np.asarray(map_data.get('speed_limits'), dtype=np.float32)
        if locations.ndim != 2 or locations.shape[0] == 0:
            raise ValueError('locations must be non-empty [N, D]')
        if speed_limits.shape[0] != locations.shape[0]:
            raise ValueError('locations and speed_limits length mismatch')
        locations_rh = locations[:, :2].copy()
        locations_rh[:, 1] = -locations_rh[:, 1]
        SPEED_LIMIT_TREE = cKDTree(locations_rh)
        SPEED_LIMIT_VALUES = speed_limits / 3.6
        pass
        if lane_info is not None:
            _build_or_update_lane_speed_cache(map_name, lane_info)
        return True
    except Exception as e:
        warnings.warn(f'[speed_limit] failed to load: {speed_file}, error={e}')
        SPEED_LIMIT_TREE, SPEED_LIMIT_VALUES = (None, None)
        return cache_loaded

def _lookup_lane_speed_limit(centerline_world_rh: np.ndarray, lane_key: Any=None) -> Tuple[float, bool]:
    """Query lane speed limit, with lane-level cache priority."""
    if lane_key is not None and lane_key in SPEED_LIMIT_BY_LANE:
        speed, has_speed = SPEED_LIMIT_BY_LANE[lane_key]
        return (float(speed), bool(has_speed))
    if SPEED_LIMIT_TREE is None or SPEED_LIMIT_VALUES is None:
        return (0.0, False)
    if centerline_world_rh.ndim != 2 or centerline_world_rh.shape[0] == 0:
        return (0.0, False)
    distances, indices = SPEED_LIMIT_TREE.query(centerline_world_rh, k=1)
    distances = np.asarray(distances)
    indices = np.asarray(indices)
    valid = distances <= SPEED_LIMIT_MAX_DIST
    if not np.any(valid):
        if lane_key is not None:
            SPEED_LIMIT_BY_LANE[lane_key] = (0.0, False)
        return (0.0, False)
    values = SPEED_LIMIT_VALUES[indices[valid]]
    speed = float(np.median(values))
    if lane_key is not None:
        SPEED_LIMIT_BY_LANE[lane_key] = (speed, True)
    return (speed, True)

def get_static(T, radius=100.0):
    static = np.zeros((5, 10), dtype=np.float32)

    def _is_static_candidate(type_id: str) -> bool:
        tid = type_id.lower()
        if 'static.prop' in tid:
            return True
        keywords = ['trafficcone', 'constructioncone', 'cone', 'barrier', 'streetbarrier', 'chainbarrier', 'warningconstruction', 'warningaccident', 'trafficwarning', 'czone', 'workzone']
        return any((k in tid for k in keywords))

    def _map_static_type(type_id: str):
        tid = type_id.lower()
        warning_keywords = ['warningconstruction', 'warningaccident', 'trafficwarning', 'czone', 'workzone']
        HARD_PRIORITY = 0
        SOFT_PRIORITY = 1
        if any((k in tid for k in warning_keywords)):
            return (np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), SOFT_PRIORITY)
        return (np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), HARD_PRIORITY)
    hero_vehicle = CarlaDataProvider.get_hero_actor()
    ego_loc = hero_vehicle.get_location()
    radius_sq = radius ** 2
    rot = T[:3, :3]
    static_candidates = []
    for actor in CarlaDataProvider.get_all_actors():
        if actor.id == hero_vehicle.id:
            continue
        type_id = str(actor.type_id)
        if not _is_static_candidate(type_id):
            continue
        transform = actor.get_transform()
        bb = actor.bounding_box
        center_w = transform.transform(bb.location)
        dx = center_w.x - ego_loc.x
        dy = center_w.y - ego_loc.y
        if dx * dx + dy * dy > radius_sq:
            continue
        p_w = np.array([center_w.x, -center_w.y, 0.0, 1.0], dtype=np.float32)
        p_ego = T @ p_w
        dist = float(np.linalg.norm(p_ego[:2]))
        ahead_penalty = 0 if p_ego[0] >= -5.0 else 1
        type_onehot, type_priority = _map_static_type(type_id)
        static_candidates.append((type_priority, ahead_penalty, dist, actor, p_ego, type_onehot))
    static_candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    static_candidates = static_candidates[:5]
    for i, (_, _, _, actor, p_ego, type_onehot) in enumerate(static_candidates):
        transform = actor.get_transform()
        bb = actor.bounding_box
        width = float(bb.extent.y) * 2.0
        length = float(bb.extent.x) * 2.0
        heading_w = -math.radians(float(transform.rotation.yaw))
        h_w = np.array([np.cos(heading_w), np.sin(heading_w), 0.0], dtype=np.float32)
        h_ego = rot @ h_w
        heading_ego = np.arctan2(h_ego[1], h_ego[0])
        static[i][:6] = np.array([p_ego[0], p_ego[1], np.cos(heading_ego), np.sin(heading_ego), width, length], dtype=np.float32)
        static[i][6:10] = type_onehot
    return static

def process_map(map_name):
    full_cache_dir = CACHE_PATH
    cache_path = os.path.join(full_cache_dir, f'{map_name}_HD_map_processed.pkl')
    lane_info, next_lane, crs_info = (None, None, None)
    try:
        with open(cache_path, 'rb') as f:
            cached_data = pickle.load(f)
        lane_info = cached_data['lane_info']
        next_lane = cached_data['next_lane']
        crs_info = cached_data['crs_info']
    except Exception as e:
        raise RuntimeError(f'Failed to load map cache from {cache_path}. Error: {e}') from e
    return (lane_info, next_lane, crs_info)

def _get_crosswalk_edges(crosswalk, sample_points: int=20):
    bbox = shapely.minimum_rotated_rectangle(crosswalk)
    coords = np.stack(bbox.exterior.coords.xy, axis=-1)
    edge1 = coords[[3, 0]]
    edge2 = coords[[2, 1]]
    edges = np.stack([(edge1 + edge2) * 0.5, edge2, edge1], axis=0)
    vector = edges[:, 1] - edges[:, 0]
    steps = np.linspace(0, 1, sample_points, endpoint=True)[None, :]
    points = edges[:, 0][:, None, :] + vector[:, None, :] * steps[:, :, None]
    return points

def calculate_and_extend_with_heading_list(coords) -> np.ndarray:
    N = len(coords)
    if N < 2:
        if N == 1:
            return np.append(coords, [[0.0]], axis=1)
        return np.array([])
    delta = np.diff(coords, axis=0)
    segment_headings = np.arctan2(delta[:, 1], delta[:, 0])
    point_headings = np.append(segment_headings, segment_headings[-1])
    heading_column = point_headings[:, np.newaxis]
    extended_coords = np.hstack((coords, heading_column))
    return extended_coords

def get_map_features(next_traffic_light, route_ids, next_lane, lane_info, lane_polygons, lane_tree, T, query_xy, crs_info=None, crs_tree=None):
    radius = 120.0
    lane_num = 70
    lane_len = 20
    route_num = 25
    x_min, x_max = (query_xy[0] - radius, query_xy[0] + radius)
    y_min, y_max = (query_xy[1] - radius, query_xy[1] + radius)
    patch = box(x_min, y_min, x_max, y_max)
    lane_keys = fast_intersection_query_keys(lane_polygons, patch, lane_tree)
    crs_keys = []
    if crs_info is not None and crs_tree is not None:
        crs_keys = fast_intersection_query_keys(crs_info, patch, crs_tree)
    q_xy = np.asarray(query_xy, dtype=np.float32)
    query_point = Point(float(q_xy[0]), float(q_xy[1]))
    map_feature_candidates = []
    for lane_key in lane_keys:
        try:
            dist = float(lane_polygons[lane_key].distance(query_point))
        except Exception:
            dist = float('inf')
        map_feature_candidates.append((dist, 0, 'lane', lane_key))
    for crs_key in crs_keys:
        try:
            dist = float(crs_info[crs_key].distance(query_point))
        except Exception:
            dist = float('inf')
        map_feature_candidates.append((dist, 1, 'crs', crs_key))
    map_feature_candidates.sort(key=lambda x: (x[0], x[1]))
    P = lane_len
    lanes = np.zeros((lane_num, lane_len, 14), dtype=np.float32)
    lanes_speed_limit = np.zeros((lane_num, 1), dtype=np.float32)
    lanes_has_speed_limit = np.zeros((lane_num, 1), dtype=np.bool_)
    route_lanes = np.zeros((route_num, lane_len, 12), dtype=np.float32)
    route_lanes_speed_limit = np.zeros((route_num, 1), dtype=np.float32)
    route_lanes_has_speed_limit = np.zeros((route_num, 1), dtype=np.bool_)
    light_keys = []
    tl = next_traffic_light
    state = None
    if tl is not None:
        light_location = CarlaDataProvider.get_trafficlight_trigger_location(tl)
        state = tl.get_state()
        point = [(light_location.x, -light_location.y)]
        light_keys = get_keys_for_points_in_polygons(point, lane_polygons, lane_tree)[0]
    lane_token_count = 0
    lane_token_index = {}
    for _, _, feature_type, feature_key in map_feature_candidates:
        if lane_token_count >= lane_num:
            break
        if feature_type == 'lane':
            lane_key = feature_key
            lane = lane_info[lane_key]
            if np.asarray(lane[0].coords).shape == ():
                pass
            if lane_key in light_keys and state is not None:
                if state == carla.TrafficLightState.Red:
                    tls_one_hot = [0, 0, 1, 0]
                elif state == carla.TrafficLightState.Yellow:
                    tls_one_hot = [0, 1, 0, 0]
                elif state == carla.TrafficLightState.Green:
                    tls_one_hot = [1, 0, 0, 0]
                else:
                    tls_one_hot = [0, 0, 0, 1]
            else:
                tls_one_hot = [0, 0, 0, 1]
            tls_one_hot = np.array(tls_one_hot, dtype=np.float32)
            tls_one_hot = np.tile(tls_one_hot, (lane_len, 1))
            centerline_world, left_bound_world, right_bound_world = interpolate_lane_window(np.asarray(lane[0].coords), np.asarray(lane[1].coords), np.asarray(lane[2].coords), query_xy, radius, P)
            centerline = world_points_to_ego(centerline_world, T)
            left_bound = world_points_to_ego(left_bound_world, T)
            right_bound = world_points_to_ego(right_bound_world, T)
            if np.linalg.norm(left_bound[-1] - centerline[0]) < np.linalg.norm(left_bound[0] - centerline[0]):
                left_bound = np.flip(left_bound, axis=0)
            if np.linalg.norm(right_bound[-1] - centerline[0]) < np.linalg.norm(right_bound[0] - centerline[0]):
                right_bound = np.flip(right_bound, axis=0)
            polyline_vector = np.diff(centerline, axis=0)
            polyline_vector = np.vstack([polyline_vector, np.zeros((1, 2), dtype=centerline.dtype)])
            lanes[lane_token_count][:, :2] = centerline
            lanes[lane_token_count][:, 2:4] = polyline_vector
            lanes[lane_token_count][:, 4:6] = left_bound - centerline
            lanes[lane_token_count][:, 6:8] = right_bound - centerline
            lanes[lane_token_count][:, 8:12] = tls_one_hot
            lanes[lane_token_count][:, 12:14] = np.array([1.0, 0.0], dtype=np.float32)
            speed_mps, has_speed = _lookup_lane_speed_limit(centerline_world, lane_key=lane_key)
            lanes_speed_limit[lane_token_count] = speed_mps
            lanes_has_speed_limit[lane_token_count] = has_speed
            lane_token_index[lane_key] = lane_token_count
            lane_token_count += 1
        else:
            crs_key = feature_key
            crs = crs_info[crs_key]
            edges_world = _get_crosswalk_edges(crs, sample_points=P)
            centerline_world = edges_world[0]
            left_bound_world = edges_world[1]
            right_bound_world = edges_world[2]
            centerline = world_points_to_ego(centerline_world, T)
            left_bound = world_points_to_ego(left_bound_world, T)
            right_bound = world_points_to_ego(right_bound_world, T)
            polyline_vector = np.diff(centerline, axis=0)
            polyline_vector = np.vstack([polyline_vector, np.zeros((1, 2), dtype=centerline.dtype)])
            tls_one_hot = np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (lane_len, 1))
            lanes[lane_token_count][:, :2] = centerline
            lanes[lane_token_count][:, 2:4] = polyline_vector
            lanes[lane_token_count][:, 4:6] = left_bound - centerline
            lanes[lane_token_count][:, 6:8] = right_bound - centerline
            lanes[lane_token_count][:, 8:12] = tls_one_hot
            lanes[lane_token_count][:, 12:14] = np.array([0.0, 1.0], dtype=np.float32)
            lanes_speed_limit[lane_token_count] = 0.0
            lanes_has_speed_limit[lane_token_count] = False
            lane_token_count += 1
    lane_keys_set = set(lane_keys)
    ordered_route_lane_ids = []
    reference_lines = get_reference_lines(route_ids, next_lane, lane_info, lane_polygons, lane_tree, query_xy, length=100.0)
    route_id_set = set(route_ids)
    if len(reference_lines) > 0:
        seen_lane_ids = set()
        for ref_item in reference_lines:
            lane_keys_item = ref_item.get('lane_keys', []) if isinstance(ref_item, dict) else []
            for lane_id in lane_keys_item:
                if lane_id not in route_id_set:
                    continue
                if lane_id not in lane_token_index:
                    continue
                if lane_id not in lane_keys_set:
                    continue
                if lane_id in seen_lane_ids:
                    continue
                ordered_route_lane_ids.append(lane_id)
                seen_lane_ids.add(lane_id)
    if len(ordered_route_lane_ids) == 0:
        for lane_id in route_ids:
            if lane_id in lane_token_index and lane_id in lane_keys_set:
                ordered_route_lane_ids.append(lane_id)
    count = 0
    for lane_id in ordered_route_lane_ids:
        token_idx = lane_token_index.get(lane_id, None)
        if token_idx is None:
            continue
        if count >= route_num:
            break
        route_lanes[count] = lanes[token_idx][:, :12]
        route_lanes_speed_limit[count] = lanes_speed_limit[token_idx]
        route_lanes_has_speed_limit[count] = lanes_has_speed_limit[token_idx]
        count += 1
    return (lanes, lanes_speed_limit, lanes_has_speed_limit, route_lanes, route_lanes_speed_limit, route_lanes_has_speed_limit)

def get_keys_for_points_in_polygons(points_list, polygons_dict, tree) -> List[List[Any]]:
    if not polygons_dict or not points_list:
        return [[] for _ in points_list]
    polygons = list(polygons_dict.values())
    keys = list(polygons_dict.keys())
    results_keys: List[List[Any]] = []
    for point_xy in points_list:
        current_point = Point(point_xy)
        potential_indices = tree.query(current_point)
        point_keys: List[Any] = []
        for index in potential_indices:
            index = int(index)
            poly = polygons[index]
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.covers(current_point):
                key = keys[index]
                point_keys.append(key)
        results_keys.append(point_keys)
    return results_keys

def fast_intersection_query_keys(polygons_dict, target_square, tree) -> List[Any]:
    if not polygons_dict:
        return []
    polygons = list(polygons_dict.values())
    keys = list(polygons_dict.keys())
    potential_indices = tree.query(target_square)
    intersecting_keys = []
    for index in potential_indices:
        try:
            index = int(index)
        except ValueError:
            continue
        poly = polygons[index]
        if poly.intersects(target_square):
            key = keys[index]
            intersecting_keys.append(key)
    return intersecting_keys

def interpolate_polyline(points: np.ndarray, t: int) -> np.ndarray:
    """copy from av2-api"""
    if points.ndim != 2:
        pass
        raise ValueError('Input array must be (N,2) or (N,3) in shape.')
    n, _ = points.shape
    eq_spaced_points = np.linspace(0, 1, t)
    chordlen: np.ndarray = np.linalg.norm(np.diff(points, axis=0), axis=1)
    chordlen = chordlen / np.sum(chordlen)
    cumarc: np.ndarray = np.zeros(len(chordlen) + 1)
    cumarc[1:] = np.cumsum(chordlen)
    tbins: np.ndarray = np.digitize(eq_spaced_points, bins=cumarc).astype(int)
    tbins[np.where((tbins <= 0) | (eq_spaced_points <= 0))] = 1
    tbins[np.where((tbins >= n) | (eq_spaced_points >= 1))] = n - 1
    chordlen[tbins - 1] = np.where(chordlen[tbins - 1] == 0, chordlen[tbins - 1] + 1e-06, chordlen[tbins - 1])
    s = np.divide(eq_spaced_points - cumarc[tbins - 1], chordlen[tbins - 1])
    anchors = points[tbins - 1, :]
    offsets = (points[tbins, :] - points[tbins - 1, :]) * s.reshape(-1, 1)
    points_interp: np.ndarray = anchors + offsets
    return points_interp

def _as_lane_linestring(points: np.ndarray, name: str) -> LineString:
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
        raise ValueError(f'{name} points must have shape (N, 2+) with N >= 2, got {points.shape}.')
    return LineString(points[:, :2])

def _align_linestring_direction(reference_line: LineString, line: LineString) -> LineString:
    reference_start = Point(reference_line.coords[0])
    start_distance = Point(line.coords[0]).distance(reference_start)
    end_distance = Point(line.coords[-1]).distance(reference_start)
    if end_distance < start_distance:
        return LineString(list(line.coords)[::-1])
    return line

def _sample_linestring_fraction(line: LineString, start_fraction: float, end_fraction: float, sample_points: int) -> np.ndarray:
    if line.length <= 1e-06:
        point = np.asarray(line.coords[0], dtype=np.float32)
        return np.repeat(point[None, :], sample_points, axis=0)
    distances = np.linspace(start_fraction * line.length, end_fraction * line.length, sample_points)
    return np.asarray([line.interpolate(float(distance)).coords[0] for distance in distances], dtype=np.float32)

def _get_linestring_parts(geometry) -> List[LineString]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, LineString):
        return [geometry] if geometry.length > 1e-06 else []
    if hasattr(geometry, 'geoms'):
        parts = []
        for sub_geometry in geometry.geoms:
            parts.extend(_get_linestring_parts(sub_geometry))
        return parts
    return []

def interpolate_lane_window(centerline_points: np.ndarray, left_boundary_points: np.ndarray, right_boundary_points: np.ndarray, query_xy, radius: float, sample_points: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    centerline = _as_lane_linestring(centerline_points, 'centerline')
    left_boundary = _align_linestring_direction(centerline, _as_lane_linestring(left_boundary_points, 'left boundary'))
    right_boundary = _align_linestring_direction(centerline, _as_lane_linestring(right_boundary_points, 'right boundary'))
    if centerline.length <= 1e-06:
        start_fraction, end_fraction = (0.0, 1.0)
    else:
        query_point = Point(float(query_xy[0]), float(query_xy[1]))
        local_patch = box(query_point.x - radius, query_point.y - radius, query_point.x + radius, query_point.y + radius)
        clipped_parts = _get_linestring_parts(centerline.intersection(local_patch))
        if clipped_parts:
            nearest_part = min(clipped_parts, key=lambda part: (part.distance(query_point), -part.length))
            endpoint_progress = [centerline.project(Point(nearest_part.coords[0])), centerline.project(Point(nearest_part.coords[-1]))]
            start_distance = min(endpoint_progress)
            end_distance = max(endpoint_progress)
        else:
            projected_distance = centerline.project(query_point)
            start_distance = max(0.0, projected_distance - radius)
            end_distance = min(centerline.length, projected_distance + radius)
        start_fraction = start_distance / centerline.length
        end_fraction = end_distance / centerline.length
    return (_sample_linestring_fraction(centerline, start_fraction, end_fraction, sample_points), _sample_linestring_fraction(left_boundary, start_fraction, end_fraction, sample_points), _sample_linestring_fraction(right_boundary, start_fraction, end_fraction, sample_points))

def world_points_to_ego(points_xy: np.ndarray, world2ego: np.ndarray) -> np.ndarray:
    """
        points_xy: (P, 2) world coords
        world2ego: (4, 4) transform
        return: (P, 2) ego coords
        """
    if points_xy.ndim != 2 or points_xy.shape[1] != 2:
        raise ValueError(f'points_xy shape should be (P, 2), got {points_xy.shape}')
    if world2ego.shape != (4, 4):
        raise ValueError(f'world2ego shape should be (4, 4), got {world2ego.shape}')
    P = points_xy.shape[0]
    ones = np.ones((P, 1), dtype=points_xy.dtype)
    zeros = np.zeros((P, 1), dtype=points_xy.dtype)
    pts_h = np.hstack([points_xy, zeros, ones])
    pts_ego_h = (world2ego @ pts_h.T).T
    return pts_ego_h[:, :2]

def create_lane_polygon(left_boundary: LineString, right_boundary: LineString) -> Polygon:
    left_coords = list(left_boundary.coords)
    right_coords = list(right_boundary.coords)
    right_coords_reversed = right_coords[::-1]
    polygon_coords = left_coords + right_coords_reversed
    lane_polygon = Polygon(polygon_coords)
    if not lane_polygon.is_valid:
        lane_polygon = lane_polygon.buffer(0)
    return lane_polygon

def get_lane_ids_from_trajectory(dic1, dic2, trajectory, lane_tree) -> List[Any]:
    all_lanes = list(dic1.values())
    lane_ids = list(dic1.keys())
    lane_ids_sequence = []
    last_lane_id = None
    lane_candidates = []

    def global_search(current_point: Point) -> List[Any]:
        if lane_tree:
            potential_indices = lane_tree.query(current_point)
            found_ids = []
            for index in potential_indices:
                poly = all_lanes[int(index)]
                if poly.covers(current_point):
                    lane_id = lane_ids[int(index)]
                    found_ids.append(lane_id)
            return found_ids
        else:
            found_ids = [lane_id for lane_id, poly in dic1.items() if poly.covers(current_point)]
            return found_ids
    for point_xy in trajectory:
        current_point = Point(point_xy)
        if last_lane_id and last_lane_id in dic1 and dic1[last_lane_id].covers(current_point):
            continue
        if last_lane_id and (not lane_candidates):
            lane_candidates = dic2.get(last_lane_id, [])
            if not lane_candidates:
                last_lane_id = None
                continue
        filtered_candidates = []
        for lane_id in lane_candidates:
            if lane_id in dic1 and dic1[lane_id].covers(current_point):
                filtered_candidates.append(lane_id)
        lane_candidates = filtered_candidates
        if len(lane_candidates) == 1:
            current_lane_id = lane_candidates.pop()
            last_lane_id = current_lane_id
            lane_ids_sequence.append(current_lane_id)
            lane_candidates = []
        elif not lane_candidates:
            all_found_ids = global_search(current_point)
            if len(all_found_ids) == 1:
                current_lane_id = all_found_ids.pop()
                last_lane_id = current_lane_id
                lane_ids_sequence.append(current_lane_id)
            elif all_found_ids:
                lane_candidates = all_found_ids
    return lane_ids_sequence

def _prune_route_by_connectivity(route_lane_ids: List[Any], lane_ids_in_view: Set[Any]) -> List[Any]:
    pruned_route_lane_ids: List[Any] = []
    route_start = False
    for lane_id in route_lane_ids:
        if lane_id in lane_ids_in_view:
            pruned_route_lane_ids.append(lane_id)
            route_start = True
        elif route_start:
            break
    return pruned_route_lane_ids

def _build_reverse_lane_graph(next_lane: Dict[Any, List[Any]]) -> Dict[Any, List[Any]]:
    reverse_graph: Dict[Any, List[Any]] = {}
    for src_lane, dst_lanes in next_lane.items():
        reverse_graph.setdefault(src_lane, [])
        for dst_lane in dst_lanes:
            reverse_graph.setdefault(dst_lane, []).append(src_lane)
    return reverse_graph

def _bfs_shortest_path_lane(start_lane_id: Any, target_lane_ids: List[Any], graph: Dict[Any, List[Any]], max_depth: int) -> List[Any]:
    if start_lane_id is None or not target_lane_ids:
        return []
    target_set = set(target_lane_ids)
    if start_lane_id in target_set:
        return [start_lane_id]
    queue = deque([(start_lane_id, [start_lane_id], 0)])
    visited = {start_lane_id}
    while queue:
        cur_lane_id, cur_path, cur_depth = queue.popleft()
        if cur_depth >= max_depth:
            continue
        for next_lane_id in graph.get(cur_lane_id, []):
            if next_lane_id in visited:
                continue
            next_path = cur_path + [next_lane_id]
            if next_lane_id in target_set:
                return next_path
            visited.add(next_lane_id)
            queue.append((next_lane_id, next_path, cur_depth + 1))
    return []

def _remove_route_loops_lane(route_lane_ids: List[Any]) -> List[Any]:
    seen = set()
    for idx, lane_id in enumerate(route_lane_ids):
        if lane_id in seen:
            return route_lane_ids[:idx]
        seen.add(lane_id)
    return route_lane_ids

def _remove_consecutive_duplicates(route_lane_ids: List[Any]) -> List[Any]:
    if not route_lane_ids:
        return route_lane_ids
    deduped = [route_lane_ids[0]]
    for lane_id in route_lane_ids[1:]:
        if lane_id != deduped[-1]:
            deduped.append(lane_id)
    return deduped

def _get_start_lane_candidates(trajectory: List[Tuple[float, float]], lane_polygons: Dict[Any, Any], lane_tree: STRtree, num_start_points: int=5) -> List[Any]:
    if not trajectory:
        return []
    start_points = trajectory[:min(num_start_points, len(trajectory))]
    lane_ids_per_point = get_keys_for_points_in_polygons(start_points, lane_polygons, lane_tree)
    lane_counter: Counter = Counter()
    first_seen_idx: Dict[Any, int] = {}
    for point_idx, lane_ids in enumerate(lane_ids_per_point):
        for lane_id in lane_ids:
            lane_counter[lane_id] += 1
            if lane_id not in first_seen_idx:
                first_seen_idx[lane_id] = point_idx
    if not lane_counter:
        return []
    sorted_candidates = sorted(lane_counter.keys(), key=lambda lane_id: (-lane_counter[lane_id], first_seen_idx[lane_id]))
    return sorted_candidates

def route_lane_correction(route_lane_ids: List[Any], next_lane: Dict[Any, List[Any]], lane_polygons: Dict[Any, Any], lane_tree: STRtree, trajectory: List[Tuple[float, float]], search_depth_backward: int=15, search_depth_forward: int=30) -> List[Any]:
    route_lane_ids = _remove_consecutive_duplicates(route_lane_ids)
    if not route_lane_ids:
        return route_lane_ids
    starting_lane_candidates = _get_start_lane_candidates(trajectory, lane_polygons, lane_tree)
    starting_lane_id = starting_lane_candidates[0] if starting_lane_candidates else route_lane_ids[0]
    if starting_lane_id not in route_lane_ids:
        reverse_graph = _build_reverse_lane_graph(next_lane)
        backward_path = _bfs_shortest_path_lane(route_lane_ids[0], starting_lane_candidates, reverse_graph, max_depth=search_depth_backward)
        if backward_path:
            prepend_path = list(reversed(backward_path[1:]))
            route_lane_ids = prepend_path + route_lane_ids
        else:
            forward_targets = route_lane_ids[:3]
            forward_path = _bfs_shortest_path_lane(starting_lane_id, forward_targets, next_lane, max_depth=search_depth_forward)
            if forward_path:
                end_lane_id = forward_path[-1]
                try:
                    end_idx = route_lane_ids.index(end_lane_id)
                    route_lane_ids = forward_path + route_lane_ids[end_idx + 1:]
                except ValueError:
                    pass
    if len(route_lane_ids) >= 2:
        bridged_route = [route_lane_ids[0]]
        for i in range(len(route_lane_ids) - 1):
            cur_lane_id = route_lane_ids[i]
            next_lane_id = route_lane_ids[i + 1]
            if next_lane_id not in next_lane.get(cur_lane_id, []):
                bridge_path = _bfs_shortest_path_lane(cur_lane_id, [next_lane_id], next_lane, max_depth=search_depth_forward)
                if len(bridge_path) >= 3:
                    bridged_route.extend(bridge_path[1:-1])
            bridged_route.append(next_lane_id)
        route_lane_ids = bridged_route
    route_lane_ids = _remove_route_loops_lane(route_lane_ids)
    route_lane_ids = _remove_consecutive_duplicates(route_lane_ids)
    return route_lane_ids

def _get_candidate_starting_lane(route_ids: List[Any], next_lane: Dict[Any, List[Any]], lane_info: Dict[Any, Any], lane_polygons: Dict[Any, Any], lane_tree: STRtree, query_xy: Tuple[float, float]) -> List[Any]:
    x_min, x_max = (query_xy[0] - 3.0, query_xy[0] + 3.0)
    y_min, y_max = (query_xy[1] - 3.0, query_xy[1] + 3.0)
    patch = box(x_min, y_min, x_max, y_max)
    lane_keys = fast_intersection_query_keys(lane_polygons, patch, lane_tree)
    lane_ids = [lane_key for lane_key in lane_keys if lane_key in route_ids and lane_info[lane_key][0].length > 2]
    keep_ids = list(lane_ids)
    for lane_id in lane_ids:
        for next_lane_id in next_lane.get(lane_id, []):
            if next_lane_id in keep_ids and next_lane_id != lane_id:
                keep_ids.remove(next_lane_id)
    return keep_ids

def _find_all_candidate_routes(route_ids: List[Any], next_lane: Dict[Any, List[Any]], lane_info: Dict[Any, Any], query_xy: Tuple[float, float], lane_id: Any, maximum_length: float=100.0, search_depth: int=15) -> List[Dict[str, Any]]:
    candidate_route: List[List[Any]] = []

    def dfs_search(cur_lane_id: Any, visited: List[Any], length: float) -> None:
        visited.append(cur_lane_id)
        new_length = length + lane_info[cur_lane_id][0].length
        in_route_next_lane = [next_lane_id for next_lane_id in next_lane.get(cur_lane_id, []) if next_lane_id in route_ids and next_lane_id not in visited]
        if len(in_route_next_lane) == 0 or len(visited) == search_depth or new_length > maximum_length:
            candidate_route.append(visited)
            return
        for next_lane_id in in_route_next_lane:
            dfs_search(next_lane_id, visited.copy(), new_length)
    lane_line = lane_info[lane_id][0]
    start_progress = 0.0
    qxy = np.asarray(query_xy, dtype=np.float32)
    qxy_valid = qxy.shape[0] >= 2 and np.all(np.isfinite(qxy[:2]))
    if lane_line is not None and (not lane_line.is_empty) and np.isfinite(lane_line.length) and (lane_line.length > 1e-06) and qxy_valid:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sp = lane_line.project(Point(float(qxy[0]), float(qxy[1])))
        if np.isfinite(sp):
            start_progress = float(sp)
    init_offset = -start_progress
    dfs_search(lane_id, [], init_offset)
    candidate_discrete_path: List[Dict[str, Any]] = []
    for lane_list in candidate_route:
        discrete_path: List[Tuple[float, float]] = []
        for lane_id_in_path in lane_list:
            discrete_path.extend(lane_info[lane_id_in_path][0].coords)
        candidate_discrete_path.append({'path_points': discrete_path, 'lane_keys': lane_list})
    return candidate_discrete_path

def _trim_discrete_path(lane_info: Dict[Any, Any], path_points: List[Tuple[float, float]], query_xy: Tuple[float, float], length: float=100.0, lane_keys: List[Any]=None) -> Tuple[np.ndarray, float, List[Any]]:
    if not path_points or len(path_points) < 2:
        return (np.array([]), 0.0, [])
    path_arr = np.asarray(path_points, dtype=np.float32)
    if path_arr.ndim != 2 or path_arr.shape[0] < 2:
        return (np.array([]), 0.0, [])
    path_arr = path_arr[:, :2]
    path_arr = path_arr[np.isfinite(path_arr).all(axis=1)]
    if path_arr.shape[0] < 2:
        return (np.array([]), 0.0, [])
    diff_raw = np.diff(path_arr, axis=0)
    keep_mask = np.append(True, np.any(diff_raw != 0, axis=1))
    path_arr = path_arr[keep_mask]
    if path_arr.shape[0] < 2:
        return (np.array([]), 0.0, [])
    linestring = LineString(path_arr.tolist())
    if linestring.is_empty or not np.isfinite(linestring.length) or linestring.length <= 1e-06:
        return (np.array([]), 0.0, [])
    qxy = np.asarray(query_xy, dtype=np.float32)
    if qxy.shape[0] >= 2 and np.all(np.isfinite(qxy[:2])):
        current_point = Point(float(qxy[0]), float(qxy[1]))
    else:
        current_point = Point(float(path_arr[0, 0]), float(path_arr[0, 1]))
    end_progress = linestring.length
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cur_progress = linestring.project(current_point)
    if not np.isfinite(cur_progress):
        cur_progress = 0.0
    cut_start = max(0.0, float(cur_progress))
    cur_end = min(cut_start + length, end_progress)
    path_length = cur_end - cut_start
    if path_length <= 0:
        return (np.array([]), 0.0, [])
    try:
        sampling_interval = 0.25
        trimmed_coords = []
        current_dist = cut_start
        while current_dist <= cur_end:
            p = linestring.interpolate(current_dist)
            trimmed_coords.append((p.x, p.y))
            current_dist += sampling_interval
        end_line = linestring.interpolate(cur_end)
        if trimmed_coords and trimmed_coords[-1] != (end_line.x, end_line.y):
            trimmed_coords.append((end_line.x, end_line.y))
    except Exception:
        trimmed_coords = []
    np_trimmed_path = np.array(trimmed_coords)
    if np_trimmed_path.size > 0:
        diff = np.diff(np_trimmed_path, axis=0)
        unique_mask = np.append(True, np.any(diff != 0, axis=1))
        np_trimmed_path = np_trimmed_path[unique_mask]
    trimmed_lane_keys = []
    if lane_keys is not None and len(lane_keys) > 0:
        lane_boundaries = []
        acc_len = 0.0
        for lane_id in lane_keys:
            if lane_id not in lane_info:
                continue
            lane_len = float(lane_info[lane_id][0].length)
            lane_start = acc_len
            lane_end = acc_len + lane_len
            lane_boundaries.append((lane_id, lane_start, lane_end))
            acc_len = lane_end
        for lane_id, lane_start, lane_end in lane_boundaries:
            if lane_end < cut_start:
                continue
            if lane_start > cur_end:
                continue
            if len(trimmed_lane_keys) == 0 or lane_id != trimmed_lane_keys[-1]:
                trimmed_lane_keys.append(lane_id)
    return (calculate_and_extend_with_heading_list(np_trimmed_path), path_length, trimmed_lane_keys)

def get_reference_lines(route_ids: List[Any], next_lane: Dict[Any, List[Any]], lane_info: Dict[Any, Any], lane_polygons: Dict[Any, Any], lane_tree: STRtree, query_xy: Tuple[float, float], length: float=100.0) -> List[Dict[str, Any]]:
    discrete_paths = []
    for lane_id in _get_candidate_starting_lane(route_ids, next_lane, lane_info, lane_polygons, lane_tree, query_xy):
        discrete_paths.extend(_find_all_candidate_routes(route_ids, next_lane, lane_info, query_xy, lane_id, maximum_length=length))
    trimmed_paths, trimmed_path_length, trimmed_lane_keys = ([], [], [])
    for route_item in discrete_paths:
        path_points = route_item['path_points']
        lane_keys = route_item['lane_keys']
        path, path_len, path_lane_keys = _trim_discrete_path(lane_info, path_points, query_xy, length, lane_keys=lane_keys)
        trimmed_paths.append(path)
        trimmed_path_length.append(path_len)
        trimmed_lane_keys.append(path_lane_keys)
    if len(trimmed_paths) == 0:
        return []
    length_mask = np.array(trimmed_path_length) > 0.8 * length
    if length_mask.any() and (not length_mask.all()):
        keep_indices = np.where(length_mask)[0]
        trimmed_paths = [trimmed_paths[i] for i in keep_indices]
        trimmed_lane_keys = [trimmed_lane_keys[i] for i in keep_indices]
    remove_index = set()
    for i in range(len(trimmed_paths)):
        if i in remove_index:
            continue
        if not isinstance(trimmed_paths[i], np.ndarray) or trimmed_paths[i].shape[0] < 2:
            remove_index.add(i)
            continue
        for j in range(i + 1, len(trimmed_paths)):
            if j in remove_index:
                continue
            if not isinstance(trimmed_paths[j], np.ndarray) or trimmed_paths[j].shape[0] < 2:
                remove_index.add(j)
                continue
            min_len = min(len(trimmed_paths[i]), len(trimmed_paths[j]))
            diff = np.abs(trimmed_paths[i][:min_len, :2] - trimmed_paths[j][:min_len, :2]).sum(-1)
            if np.max(diff) < 0.5:
                remove_index.add(j)
    merged_paths = []
    for i in range(len(trimmed_paths)):
        if i in remove_index:
            continue
        merged_paths.append({'line': trimmed_paths[i], 'lane_keys': trimmed_lane_keys[i]})
    return merged_paths

def load_normalization(arg_path: str):
    with open(arg_path, 'r', encoding='utf-8') as f:
        args = json.load(f)
    return args['observation_normalizer']

def normalize_inputs(data: dict, norm: dict):
    normed = {}
    for k, v in data.items():
        if k not in norm:
            normed[k] = v
            continue
        mean = np.array(norm[k]['mean'], dtype=np.float32)
        std = np.array(norm[k]['std'], dtype=np.float32)
        x = v.astype(np.float32)
        if x.ndim >= 2:
            mask = np.sum(np.abs(x), axis=-1) == 0
            x = (x - mean) / std
            x[mask] = 0
        else:
            x = (x - mean) / std
        normed[k] = x
    return normed

def to_model_inputs(data: dict, device: str):
    out = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            t = torch.as_tensor(v)
            if t.ndim == 0:
                t = t.view(1)
            t = t.unsqueeze(0)
            out[k] = t.to(device)
    return out

def build_model_inputs(data: dict, arg_path: str, device: str, norm: dict=None):
    if norm is None:
        norm = load_normalization(arg_path)
    data_norm = normalize_inputs(data, norm)
    return to_model_inputs(data_norm, device)
