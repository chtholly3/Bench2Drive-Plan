import torch
import warnings
import joblib
from typing import Any, Dict, List, Tuple, Set
import logging
import pickle
import math
import os
from os.path import join
import gzip, json, pickle
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon, LineString, MultiLineString, Point, MultiPoint, box
from srunner.scenariomanager.carla_data_provider import *
from shapely.ops import snap, linemerge
from shapely.strtree import STRtree
import cv2
import carla
from src.features.pluto_feature import PlutoFeature
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusData, TrafficLightStatusType
from scipy import ndimage
import numpy as np
import carla
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
import numpy as np
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

def get_static(radius=100.0):
    hero_vehicle = CarlaDataProvider.get_hero_actor()
    ego_loc = hero_vehicle.get_location()
    radius_sq = radius ** 2
    data_list = []
    real_cates = []
    for actor in CarlaDataProvider.get_all_actors():
        if actor.id == hero_vehicle.id or 'static.prop' not in actor.type_id:
            continue
        loc = actor.get_location()
        dx = loc.x - ego_loc.x
        dy = loc.y - ego_loc.y
        if dx ** 2 + dy ** 2 > radius_sq:
            continue
        type_id = actor.type_id.lower()
        real_cates.append(type_id)
        if 'barrier' in type_id:
            category = 1.0
        elif 'cone' in type_id:
            category = 2.0
        else:
            category = 3.0
        transform = actor.get_transform()
        heading = np.radians(transform.rotation.yaw)
        bb = actor.bounding_box
        data_list.append([loc.x, -loc.y, -heading, bb.extent.y * 2, bb.extent.x * 2, category])
    if len(data_list) > 0:
        res = np.array(data_list, dtype=np.float64)
        return ({'position': res[:, :2], 'heading': res[:, 2], 'shape': res[:, 3:5], 'category': res[:, -1], 'valid_mask': np.ones(len(res), dtype=np.bool_)}, real_cates)
    else:
        return ({'position': np.zeros((0, 2), dtype=np.float64), 'heading': np.zeros(0, dtype=np.float64), 'shape': np.zeros((0, 2), dtype=np.float64), 'category': np.zeros(0, dtype=np.float64), 'valid_mask': np.zeros(0, dtype=np.bool_)}, None)

def process_map(map_name):
    full_cache_dir = os.environ['B2D_MAP_CACHE']
    cache_path = os.path.join(full_cache_dir, f'{map_name}_HD_map_processed.pkl')
    lane_info, next_lane, crs_info = (None, None, None)
    try:
        with open(cache_path, 'rb') as f:
            cached_data = pickle.load(f)
        lane_info = cached_data['lane_info']
        next_lane = cached_data['next_lane']
        crs_info = cached_data['crs_info']
        has_speed_limit = cached_data['has_speed_limit']
        speed_limit = cached_data['speed_limit']
    except Exception as e:
        raise RuntimeError(f'Failed to load map cache from {cache_path}. Error: {e}') from e
    return (lane_info, next_lane, crs_info, has_speed_limit, speed_limit)

def create_lane_polygon(left_boundary: LineString, right_boundary: LineString) -> Polygon:
    left_coords = list(left_boundary.coords)
    right_coords = list(right_boundary.coords)
    right_coords_reversed = right_coords[::-1]
    polygon_coords = left_coords + right_coords_reversed
    lane_polygon = Polygon(polygon_coords)
    if not lane_polygon.is_valid:
        lane_polygon = lane_polygon.buffer(0)
    return lane_polygon

def _get_crosswalk_edges(crosswalk, sample_points: int=21):
    bbox = shapely.minimum_rotated_rectangle(crosswalk)
    coords = np.stack(bbox.exterior.coords.xy, axis=-1)
    edge1 = coords[[3, 0]]
    edge2 = coords[[2, 1]]
    edges = np.stack([(edge1 + edge2) * 0.5, edge2, edge1], axis=0)
    vector = edges[:, 1] - edges[:, 0]
    steps = np.linspace(0, 1, sample_points, endpoint=True)[None, :]
    points = edges[:, 0][:, None, :] + vector[:, None, :] * steps[:, :, None]
    return points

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
                if poly.contains(current_point):
                    lane_id = lane_ids[int(index)]
                    found_ids.append(lane_id)
            return found_ids
        else:
            found_ids = [lane_id for lane_id, poly in dic1.items() if poly.contains(current_point)]
            return found_ids
    for point_xy in trajectory:
        current_point = Point(point_xy)
        if last_lane_id and dic1[last_lane_id].contains(current_point):
            continue
        if last_lane_id and (not lane_candidates):
            lane_candidates = dic2.get(last_lane_id, [])
            if not lane_candidates:
                last_lane_id = None
                continue
        filtered_candidates = []
        for lane_id in lane_candidates:
            if dic1[lane_id].contains(current_point):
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
            if poly.contains(current_point):
                key = keys[index]
                point_keys.append(key)
        results_keys.append(point_keys)
    return results_keys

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

def get_map_features(query_xy, lane_polygons, lane_tree, crs_info, crs_tree, lane_info, route_ids, next_traffic_light, has_speed_limit, speed_limit):
    light_keys = []
    radius = 120.0
    if next_traffic_light != None:
        light_location = CarlaDataProvider.get_trafficlight_trigger_location(next_traffic_light)
        if next_traffic_light.state == carla.TrafficLightState.Red:
            light_keys = get_keys_for_points_in_polygons([(light_location.x, -light_location.y)], lane_polygons, lane_tree)[0]
    x_min, x_max = (query_xy[0] - radius, query_xy[0] + radius)
    y_min, y_max = (query_xy[1] - radius, query_xy[1] + radius)
    patch = box(x_min, y_min, x_max, y_max)
    lane_keys = fast_intersection_query_keys(lane_polygons, patch, lane_tree)
    crs_keys = fast_intersection_query_keys(crs_info, patch, crs_tree)
    M = len(lane_keys) + len(crs_keys)
    P = 20
    point_position = np.zeros((M, 3, P, 2), dtype=np.float64)
    point_vector = np.zeros((M, 3, P, 2), dtype=np.float64)
    point_side = np.zeros((M, 3), dtype=np.int8)
    point_orientation = np.zeros((M, 3, P), dtype=np.float64)
    polygon_center = np.zeros((M, 3), dtype=np.float64)
    polygon_position = np.zeros((M, 2), dtype=np.float64)
    polygon_orientation = np.zeros(M, dtype=np.float64)
    polygon_type = np.zeros(M, dtype=np.int8)
    polygon_on_route = np.zeros(M, dtype=np.bool_)
    polygon_tl_status = np.zeros(M, dtype=np.int8)
    polygon_speed_limit = np.zeros(M, dtype=np.float64)
    polygon_has_speed_limit = np.zeros(M, dtype=np.bool_)
    polygon_road_block_id = np.zeros(M, dtype=np.int32)
    for idx, lane_key in enumerate(lane_keys):
        lane = lane_info[lane_key]
        if np.asarray(lane[0].coords).shape == ():
            pass
        centerline = interpolate_polyline(np.asarray(lane[0].coords), P + 1)
        left_bound = interpolate_polyline(np.asarray(lane[1].coords), P + 1)
        right_bound = interpolate_polyline(np.asarray(lane[2].coords), P + 1)
        edges = np.stack([centerline, left_bound, right_bound], axis=0)
        point_vector[idx] = edges[:, 1:] - edges[:, :-1]
        point_position[idx] = edges[:, :-1]
        point_orientation[idx] = np.arctan2(point_vector[idx, :, :, 1], point_vector[idx, :, :, 0])
        point_side[idx] = np.arange(3)
        polygon_center[idx] = np.concatenate([centerline[int(P / 2)], [point_orientation[idx, 0, int(P / 2)]]], axis=-1)
        polygon_position[idx] = centerline[0]
        polygon_orientation[idx] = point_orientation[idx, 0, 0]
        polygon_type[idx] = 0
        polygon_on_route[idx] = lane_key in route_ids
        polygon_tl_status[idx] = TrafficLightStatusType.RED if lane_key in light_keys else TrafficLightStatusType.UNKNOWN
        polygon_has_speed_limit[idx] = has_speed_limit[lane_key]
        if has_speed_limit[lane_key]:
            polygon_speed_limit[idx] = speed_limit[lane_key]
        polygon_road_block_id[idx] = lane_key[0]
    for i, crs_key in enumerate(crs_keys):
        idx = i + len(lane_keys)
        crs = crs_info[crs_key]
        edges = _get_crosswalk_edges(crs)
        point_vector[idx] = edges[:, 1:] - edges[:, :-1]
        point_position[idx] = edges[:, :-1]
        point_orientation[idx] = np.arctan2(point_vector[idx, :, :, 1], point_vector[idx, :, :, 0])
        point_side[idx] = np.arange(3)
        polygon_center[idx] = np.concatenate([edges[0, int(P / 2)], [point_orientation[idx, 0, int(P / 2)]]], axis=-1)
        polygon_position[idx] = edges[0, 0]
        polygon_orientation[idx] = point_orientation[idx, 0, 0]
        polygon_type[idx] = 2
        polygon_on_route[idx] = False
        polygon_tl_status[idx] = TrafficLightStatusType.UNKNOWN
        polygon_has_speed_limit[idx] = False
    map_features = {'point_position': point_position, 'point_vector': point_vector, 'point_orientation': point_orientation, 'point_side': point_side, 'polygon_center': polygon_center, 'polygon_position': polygon_position, 'polygon_orientation': polygon_orientation, 'polygon_type': polygon_type, 'polygon_on_route': polygon_on_route, 'polygon_tl_status': polygon_tl_status, 'polygon_has_speed_limit': polygon_has_speed_limit, 'polygon_speed_limit': polygon_speed_limit, 'polygon_road_block_id': polygon_road_block_id}
    return map_features

def global_to_pixel(coord: np.ndarray, angle, origin):
    resolution_hw = np.array([0.2, -0.2], dtype=np.float32)
    offset = np.array([300, 300], dtype=np.float32)
    rot_mat = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float64)
    coord = np.matmul(coord - origin, rot_mat)
    coord = coord / resolution_hw + offset
    return coord

def fill_polygon(mask, polygon, angle, origin, value=1):
    polygon = global_to_pixel(np.stack(polygon.exterior.coords.xy, axis=1), angle, origin)
    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], value)

def fill_convex_polygon(mask, polygon, angle, origin, value=1):
    polygon = global_to_pixel(np.stack(polygon.exterior.coords.xy, axis=1), angle, origin)
    cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), value)

def build_cost_maps(agents: Dict[str, np.ndarray], agents_polygon: List[Polygon], angle, query_xy, lane_polygons, lane_tree):
    height = 600
    width = 600
    resolution = 0.2
    radius = max(height, width) * resolution / 2
    drivable_area_mask = np.zeros((height, width), dtype=np.uint8)
    speed_limit_mask = np.zeros((height, width), dtype=np.float32)
    x_min, x_max = (query_xy[0] - radius, query_xy[0] + radius)
    y_min, y_max = (query_xy[1] - radius, query_xy[1] + radius)
    patch = box(x_min, y_min, x_max, y_max)
    lane_keys = fast_intersection_query_keys(lane_polygons, patch, lane_tree)
    for key in lane_keys:
        if isinstance(lane_polygons[key], MultiPolygon):
            continue
        fill_polygon(drivable_area_mask, lane_polygons[key], angle, query_xy, value=1)
    if agents is not None:
        position = agents['position']
        valid_mask = agents['valid_mask']
        for pos, mask, polygon in zip(position[1:], valid_mask[1:], agents_polygon[1:]):
            if mask.sum() < 50:
                continue
            pos = pos[mask]
            displacement = np.linalg.norm(pos[-1] - pos[0])
            if displacement < 1.0:
                fill_convex_polygon(drivable_area_mask, polygon, angle, query_xy, value=0)
    distance = ndimage.distance_transform_edt(drivable_area_mask)
    inv_distance = ndimage.distance_transform_edt(1 - drivable_area_mask)
    drivable_area_sdf = distance - inv_distance
    drivable_area_sdf *= resolution
    return (drivable_area_sdf[:, :, None].astype(np.float16),)

def _get_candidate_starting_lane(query_xy, lane_polygons, lane_tree, route_ids, lane_info, next_lane):
    x_min, x_max = (query_xy[0] - 3.0, query_xy[0] + 3.0)
    y_min, y_max = (query_xy[1] - 3.0, query_xy[1] + 3.0)
    patch = box(x_min, y_min, x_max, y_max)
    lane_keys = fast_intersection_query_keys(lane_polygons, patch, lane_tree)
    lane_ids = [lane_key for lane_key in lane_keys if lane_key in route_ids and lane_info[lane_key][0].length > 2]
    keep_ids = lane_ids
    for lane_id in lane_ids:
        for next_laneid in next_lane[lane_id]:
            if next_laneid in keep_ids and next_laneid != lane_id:
                keep_ids.remove(next_laneid)
    return keep_ids

def find_all_candidate_routes(query_xy, lane_id, route_ids, lane_info, next_lane, maximum_length=100, search_depth=15):
    candidate_route = []

    def dfs_search(cur_lane_id, visited: List, length):
        visited.append(cur_lane_id)
        new_length = length + lane_info[cur_lane_id][0].length
        in_route_next_lane = [next_lane_id for next_lane_id in next_lane[cur_lane_id] if next_lane_id in route_ids if next_lane_id not in visited]
        if len(in_route_next_lane) == 0 or len(visited) == search_depth or new_length > maximum_length:
            candidate_route.append(visited)
            return
        for next_lane_id in in_route_next_lane:
            dfs_search(next_lane_id, visited.copy(), new_length)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        start_progress = lane_info[lane_id][0].project(Point(*query_xy))
    init_offset = -start_progress
    dfs_search(lane_id, [], init_offset)
    candidate_discrete_path = []
    for lane_list in candidate_route:
        discrete_path = []
        length = init_offset
        for lane_id in lane_list:
            discrete_path.extend(lane_info[lane_id][0].coords)
            length += lane_info[lane_id][0].length
        candidate_discrete_path.append(discrete_path)
    return candidate_discrete_path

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

def _trim_discrete_path(path_points: List[Tuple[float, float]], query_xy: Tuple[float, float], length: float=100.0) -> Tuple[np.ndarray, float]:
    if not path_points or len(path_points) < 2:
        return (np.array([]), 0.0)
    linestring = LineString(path_points)
    current_point = Point(query_xy)
    end_progress = linestring.length
    cur_progress = linestring.project(current_point)
    cut_start = 0.0
    cut_start = max(cut_start, cur_progress)
    cur_end = min(cut_start + length, end_progress)
    path_length = cur_end - cut_start
    if path_length <= 0:
        return (np.array([]), 0.0)
    try:
        start_line = linestring.interpolate(cut_start)
        end_line = linestring.interpolate(cur_end)
        sampling_interval = 0.25
        trimmed_coords = []
        current_dist = cut_start
        while current_dist <= cur_end:
            p = linestring.interpolate(current_dist)
            trimmed_coords.append((p.x, p.y))
            current_dist += sampling_interval
        if trimmed_coords and trimmed_coords[-1] != (end_line.x, end_line.y):
            trimmed_coords.append((end_line.x, end_line.y))
    except Exception as e:
        pass
        trimmed_coords = []
    np_trimmed_path = np.array(trimmed_coords)
    if np_trimmed_path.size > 0:
        diff = np.diff(np_trimmed_path, axis=0)
        unique_mask = np.append(True, np.any(diff != 0, axis=1))
        np_trimmed_path = np_trimmed_path[unique_mask]
    return (calculate_and_extend_with_heading_list(np_trimmed_path), path_length)

def get_reference_lines(query_xy, lane_polygons, lane_tree, route_ids, lane_info, next_lane, length=100):
    discrete_paths = []
    for lane in _get_candidate_starting_lane(query_xy, lane_polygons, lane_tree, route_ids, lane_info, next_lane):
        discrete_paths.extend(find_all_candidate_routes(query_xy, lane, route_ids, lane_info, next_lane, maximum_length=length))
    trimmed_paths, trimmed_path_length = ([], [])
    for discrete_path in discrete_paths:
        path, path_len = _trim_discrete_path(discrete_path, query_xy, length)
        trimmed_paths.append(path)
        trimmed_path_length.append(path_len)
    length_mask = np.array(trimmed_path_length) > 0.8 * length
    if length_mask.any() and (not length_mask.all()):
        trimmed_paths = [trimmed_paths[i] for i in np.where(length_mask)[0]]
    remove_index = set()
    for i in range(len(trimmed_paths)):
        for j in range(i + 1, len(trimmed_paths)):
            if j in remove_index:
                continue
            min_len = min(len(trimmed_paths[i]), len(trimmed_paths[j]))
            diff = np.abs(trimmed_paths[i][:min_len, :2] - trimmed_paths[j][:min_len, :2]).sum(-1)
            if np.max(diff) < 0.5:
                remove_index.add(j)
    merged_paths = [trimmed_paths[i] for i in range(len(trimmed_paths)) if i not in remove_index]
    return merged_paths

def _get_reference_line_feature(query_xy, lane_polygons, lane_tree, route_ids, lane_info, next_lane):
    radius = 100.0
    reference_lines = get_reference_lines(query_xy, lane_polygons, lane_tree, route_ids, lane_info, next_lane, length=radius)
    if len(reference_lines) == 0:
        pass
    n_points = int(radius / 1.0)
    position = np.zeros((len(reference_lines), n_points, 2), dtype=np.float64)
    vector = np.zeros((len(reference_lines), n_points, 2), dtype=np.float64)
    orientation = np.zeros((len(reference_lines), n_points), dtype=np.float64)
    valid_mask = np.zeros((len(reference_lines), n_points), dtype=np.bool_)
    for i, line in enumerate(reference_lines):
        subsample = line[::4][:n_points + 1]
        n_valid = len(subsample)
        if n_valid <= 1:
            pass
        position[i, :n_valid - 1] = subsample[:-1, :2]
        vector[i, :n_valid - 1] = np.diff(subsample[:, :2], axis=0)
        orientation[i, :n_valid - 1] = subsample[:-1, 2]
        valid_mask[i, :n_valid - 1] = True
    if not os.path.exists(vis_path) and len(reference_lines) > 0:
        try:
            pass
            plotted_count = 0
            for i in range(len(reference_lines)):
                valid_pts = position[i][valid_mask[i]]
                if len(valid_pts) > 1:
                    label_str = f'Line {i}' if plotted_count < 10 else ''
                    line_plot = plt.plot(valid_pts[:, 0], valid_pts[:, 1], alpha=0.5, linewidth=2, label=label_str)
                    current_color = line_plot[0].get_color()
                    pass
                    pass
                    pass
                    pass
                    plotted_count += 1
            pass
            pass
            pass
            pass
            pass
            pass
            if plotted_count > 0:
                pass
            pass
            pass
            pass
        except Exception as e:
            pass
    r_key_padding_mask = ~valid_mask.any(-1)
    if r_key_padding_mask.any():
        pass
    return {'position': position, 'vector': vector, 'orientation': orientation, 'valid_mask': valid_mask}

def compute_trajectory_scores(trajectories: np.ndarray, lane_polygons: dict, lane_tree, agents: dict=None, agents_polygon: list=None, angle: float=0.0, query_xy: tuple=(0.0, 0.0), height: int=600, width: int=600, resolution: float=0.2, clip_distance: float=2.0, w_drivable: float=0.5, w_comfort: float=0.5, dt: float=0.1, acc_threshold: float=3.0, jerk_threshold: float=5.0):
    """
    综合打分函数：可行驶区域 + 舒适度
    """
    radius = max(height, width) * resolution / 2
    drivable_area_mask = np.zeros((height, width), dtype=np.uint8)
    x_min, x_max = (query_xy[0] - radius, query_xy[0] + radius)
    y_min, y_max = (query_xy[1] - radius, query_xy[1] + radius)
    patch = box(x_min, y_min, x_max, y_max)
    lane_keys = fast_intersection_query_keys(lane_polygons, patch, lane_tree)
    for key in lane_keys:
        poly = lane_polygons[key]
        if isinstance(poly, MultiPolygon):
            continue
        fill_polygon(drivable_area_mask, poly, angle, query_xy, value=1)
    if agents is not None and agents_polygon is not None:
        position = agents['position']
        valid_mask = agents['valid_mask']
        for pos, mask, polygon in zip(position[1:], valid_mask[1:], agents_polygon[1:]):
            if mask.sum() < 50:
                continue
            pos = pos[mask]
            displacement = np.linalg.norm(pos[-1] - pos[0])
            if displacement < 1.0:
                fill_convex_polygon(drivable_area_mask, polygon, angle, query_xy, value=0)
    distance = ndimage.distance_transform_edt(drivable_area_mask)
    inv_distance = ndimage.distance_transform_edt(1 - drivable_area_mask)
    drivable_area_sdf = (distance - inv_distance) * resolution
    if trajectories.ndim == 4:
        traj_xy = trajectories.mean(axis=2)
    else:
        traj_xy = trajectories
    N, T, _ = traj_xy.shape
    H, W = drivable_area_sdf.shape[:2]
    drivable_scores = np.zeros(N, dtype=np.float32)
    for i in range(N):
        pixel_coords = global_to_pixel(traj_xy[i], angle, np.array(query_xy))
        x_idx = np.round(pixel_coords[:, 0]).astype(int)
        y_idx = np.round(pixel_coords[:, 1]).astype(int)
        x_idx = np.clip(x_idx, 0, W - 1)
        y_idx = np.clip(y_idx, 0, H - 1)
        sdf_values = drivable_area_sdf[y_idx, x_idx]
        point_scores = np.clip(sdf_values / clip_distance, 0.0, 1.0)
        drivable_scores[i] = point_scores.mean()
    velocity = np.diff(traj_xy, axis=1) / dt
    acc = np.diff(velocity, axis=1) / dt
    jerk = np.diff(acc, axis=1) / dt
    acc_mag = np.linalg.norm(acc, axis=-1)
    jerk_mag = np.linalg.norm(jerk, axis=-1)
    acc_score = np.clip(1 - acc_mag / acc_threshold, 0.0, 1.0)
    jerk_score = np.clip(1 - jerk_mag / jerk_threshold, 0.0, 1.0)
    comfort_scores = 0.5 * np.mean(acc_score, axis=1) + 0.5 * np.mean(jerk_score, axis=1)
    w_sum = w_drivable + w_comfort
    final_scores = (w_drivable * drivable_scores + w_comfort * comfort_scores) / w_sum
    return final_scores
