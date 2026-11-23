# Native model-specific feature recipe, separated from paths and dataset setup.
from __future__ import annotations
import math, os, json, pickle, warnings, logging, copy
from pathlib import Path
from os.path import join
from typing import Any, Dict, List, Tuple, Set
from collections import Counter, deque
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon, LineString, MultiLineString, Point, MultiPoint, box
from shapely.ops import snap, linemerge
from shapely.strtree import STRtree
from scipy.spatial import cKDTree
from scipy import ndimage
import cv2
from b2d_plan.scene_pipeline.enums import TrafficLightStatusType
logger = logging.getLogger(__name__)
import joblib
def filter_subsets(point_set_list: List[List[Tuple[float, float]]]) -> List[List[Tuple[float, float]]]:
    curve_data: List[Dict[str, Any]] = []
    for original_index, points in enumerate(point_set_list):
        if len(points) < 2:
            continue
        try:
            line = LineString(points)
            pts_array = np.array(points)
            segment_lengths = np.sqrt(np.sum(np.diff(pts_array, axis=0) ** 2, axis=1))
            avg_spacing = np.mean(segment_lengths)
            dynamic_tolerance = avg_spacing * 3.5
            curve_data.append({'line': line, 'points': points, 'original_index': original_index, 'tolerance': dynamic_tolerance})
        except Exception:
            continue
    N = len(curve_data)
    is_subset: List[bool] = [False] * N
    for i in range(N):
        if is_subset[i]:
            continue
        C_i_data = curve_data[i]
        C_i_line = C_i_data['line']
        current_tolerance = C_i_data['tolerance']
        E_i_1 = Point(C_i_data['points'][0])
        E_i_2 = Point(C_i_data['points'][-1])
        for j in range(N):
            if i == j or is_subset[j]:
                continue
            C_j_line = curve_data[j]['line']
            dist_e1 = E_i_1.distance(C_j_line)
            dist_e2 = E_i_2.distance(C_j_line)
            if dist_e1 > current_tolerance or dist_e2 > current_tolerance:
                continue
            max_dist_to_j = 0.0
            check_points = C_i_line.coords[::10]
            is_match = True
            for x, y in check_points:
                dist = Point(x, y).distance(C_j_line)
                if dist > current_tolerance:
                    is_match = False
                    break
            if is_match:
                is_subset[i] = True
                break
    result_list = [point_set_list[curve_data[i]['original_index']] for i in range(N) if not is_subset[i]]
    return result_list

def calculate_distance(p1, p2):
    p1 = np.array(p1)
    p2 = np.array(p2)
    return np.linalg.norm(p1 - p2)

def merge_segments_by_shortest_distance(segment_list):
    if not segment_list:
        return []
    segments = [list(s) for s in segment_list]
    initial_segment = max(segments, key=len)
    segments.remove(initial_segment)
    L = initial_segment
    while segments:
        min_distance = float('inf')
        best_connection = None
        L_start = L[0]
        L_end = L[-1]
        for i, S_candidate in enumerate(segments):
            S_start = S_candidate[0]
            S_end = S_candidate[-1]
            d1 = calculate_distance(L_end, S_start)
            if d1 < min_distance:
                min_distance = d1
                best_connection = (i, False, 'end')
            d2 = calculate_distance(L_end, S_end)
            if d2 < min_distance:
                min_distance = d2
                best_connection = (i, True, 'end')
            d3 = calculate_distance(L_start, S_start)
            if d3 < min_distance:
                min_distance = d3
                best_connection = (i, True, 'start')
            d4 = calculate_distance(L_start, S_end)
            if d4 < min_distance:
                min_distance = d4
                best_connection = (i, False, 'start')
        if best_connection is None:
            break
        segment_index, should_reverse, connect_to = best_connection
        S_best = segments.pop(segment_index)
        if should_reverse:
            S_best.reverse()
        if connect_to == 'end':
            L.extend(S_best)
        elif connect_to == 'start':
            L = S_best + L
    return LineString(L)

def _find_closest_centerline_point_and_direction_vector(centerline_points, boundary_point):
    C = np.array(centerline_points)
    P_B = np.array(boundary_point)
    num_centerline = C.shape[0]
    if num_centerline < 2:
        return (None, None, None)
    distances_sq = np.sum((C - P_B) ** 2, axis=1)
    i = np.argmin(distances_sq)
    C_closest = C[i]
    if i < num_centerline - 1:
        D = C[i + 1] - C[i]
    else:
        D = C[i] - C[i - 1]
    return (C_closest, i, D)

def _determine_single_segment_side(centerline_points, boundary_segment_points, tolerance=1e-06):
    boundary_points = np.array(boundary_segment_points)
    num_points = boundary_points.shape[0]
    if num_points == 1:
        indices_to_check = [0]
    elif num_points == 2:
        indices_to_check = [0, 1]
    else:
        indices_to_check = [0, num_points // 2, num_points - 1]
    key_points = boundary_points[indices_to_check]
    side_scores = []
    for P_B in key_points:
        C_closest, i, D = _find_closest_centerline_point_and_direction_vector(centerline_points, P_B)
        if D is None:
            continue
        d_x, d_y = D
        N_right = np.array([d_y, -d_x])
        V = P_B - C_closest
        S = np.dot(V, N_right)
        side_scores.append(S)
    avg_score = np.mean(side_scores)
    if avg_score > tolerance:
        return 'Right'
    elif avg_score < -tolerance:
        return 'Left'
    else:
        return 'Ambiguous'

def classify_multiple_boundary_segments(centerline_geom, list_of_boundary_segments, tolerance=1e-06):
    centerline_points = np.array(centerline_geom.coords)
    if centerline_points.shape[0] < 2:
        return ['Error: Insufficient Centerline Points'] * len(list_of_boundary_segments)
    results = []
    for segment_points in list_of_boundary_segments:
        result = _determine_single_segment_side(centerline_points, segment_points, tolerance)
        results.append(result)
    return results

def align_laneline_order(L: LineString, R: LineString) -> Tuple[LineString, LineString]:
    if not L.coords or not R.coords:
        print('警告: 至少一条车道线为空。')
        return (L, R)
    L_start = Point(L.coords[0])
    L_end = Point(L.coords[-1])
    R_start = Point(R.coords[0])
    R_end = Point(R.coords[-1])
    S1 = LineString([L_start, R_start])
    S2 = LineString([L_end, R_end])
    are_intersecting = S1.intersects(S2)
    if are_intersecting:
        R_coords_reversed = list(R.coords)[::-1]
        R_aligned = LineString(R_coords_reversed)
        return (L, R_aligned)
    else:
        return (L, R)

def create_lane_polygon(left_boundary: LineString, right_boundary: LineString) -> Polygon:
    left_coords = list(left_boundary.coords)
    right_coords = list(right_boundary.coords)
    right_coords_reversed = right_coords[::-1]
    polygon_coords = left_coords + right_coords_reversed
    lane_polygon = Polygon(polygon_coords)
    if not lane_polygon.is_valid:
        lane_polygon = lane_polygon.buffer(0)
    return lane_polygon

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
    if points.ndim != 2:
        print('XXXX', points.shape)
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

class DiffusionRecipe:

    def world_to_ego_matrix_rh(self, x: float, y: float, heading: float) -> np.ndarray:
        cos_yaw = math.cos(heading)
        sin_yaw = math.sin(heading)
        return np.array([[cos_yaw, sin_yaw, 0.0, -(cos_yaw * x + sin_yaw * y)], [-sin_yaw, cos_yaw, 0.0, -(-sin_yaw * x + cos_yaw * y)], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)

    def is_open(self, id):
        if self.door_open == 1 and id == '56761':
            return 1
        if self.door_open == 2 and id == '45851':
            return 1
        if self.door_open == 3 and id == '3696':
            return 1
        return 0

    def __len__(self) -> int:
        return len(self._log_file)

    def __getitem__(self, idx: int) -> Dict:
        data = self.build_features(idx)
        return data

    def _load_anno_ego_context(self, idx: int):
        with self._open_annotation(self._log_file[idx], 'rt', encoding='utf-8') as gz_file:
            anno = json.load(gz_file)
        ego_box = None
        for dic in anno['bounding_boxes']:
            if dic['class'] == 'ego_vehicle':
                ego_box = dic
                ego_x = dic['location'][0]
                ego_y = -dic['location'][1]
                heading_w = -math.radians(dic['rotation'][2])
                break
        if ego_box is None:
            raise ValueError(f'ego_vehicle not found in {self._log_file[idx]}')
        world2ego = self.world_to_ego_matrix_rh(ego_x, ego_y, heading_w)
        rot = world2ego[:3, :3]
        return (anno, ego_box, world2ego, rot)

    def build_features(self, idx: int) -> Dict:
        cache_path = None
        if self._cache_dir:
            folder_name = os.path.basename(self.log_file_path)
            cache_filename = f'{folder_name}_idx{idx}.joblib'
            full_cache_dir = os.path.join(self._cache_dir, folder_name)
            if not os.path.exists(full_cache_dir):
                os.makedirs(full_cache_dir, exist_ok=True)
            cache_path = os.path.join(full_cache_dir, cache_filename)
        if cache_path and os.path.exists(cache_path):
            try:
                data = joblib.load(cache_path)
                return data
            except Exception as e:
                logger.warning(f'Failed to load cache from {cache_path}: {e}. Recalculating features.')
        anno, ego_box, world2ego, rot = self._load_anno_ego_context(idx)
        rot = world2ego[:3, :3]
        data = {}
        speed = float(anno.get('speed', 0.0))
        yaw_lh = float(anno.get('theta', 0.0))
        yaw_rh = -yaw_lh
        v_world = np.array([speed * math.cos(yaw_rh), speed * math.sin(yaw_rh), 0.0], dtype=np.float32)
        v_ego = rot @ v_world
        accel = anno.get('acceleration', [0.0, 0.0, 0.0])
        a_world = np.array([accel[0], -accel[1], 0.0], dtype=np.float32)
        a_ego = rot @ a_world
        steer = float(anno.get('steer', 0.0))
        yaw_rate = float(anno.get('angular_velocity', [0.0, 0.0, 0.0])[2])
        yaw_rate = -yaw_rate
        data['ego_current_state'] = np.array([0.0, 0.0, 1.0, 0.0, v_ego[0], v_ego[1], a_ego[0], a_ego[1], steer, yaw_rate], dtype=np.float32)
        ego_agent_future, agent_features_past, agent_features_future, ego_future_mask, neighbor_future_mask = self.get_agent_features(idx, world2ego)
        data['ego_agent_future'] = ego_agent_future
        data['ego_future_mask'] = ego_future_mask
        data['neighbor_agents_past'] = agent_features_past
        data['neighbor_agents_future'] = agent_features_future
        data['neighbor_future_mask'] = neighbor_future_mask
        data['static_objects'] = self.get_static(idx, world2ego)
        ego_center = ego_box.get('center') or ego_box.get('location')
        q_xy = (ego_center[0], -ego_center[1])
        lanes, lanes_speed_limit, lanes_has_speed_limit, route_lanes, route_lanes_speed_limit, route_lanes_has_speed_limit = self.get_map_features(idx, q_xy, world2ego)
        data['lanes'] = lanes
        data['lanes_speed_limit'] = lanes_speed_limit
        data['lanes_has_speed_limit'] = lanes_has_speed_limit
        data['route_lanes'] = route_lanes
        data['route_lanes_speed_limit'] = route_lanes_speed_limit
        data['route_lanes_has_speed_limit'] = route_lanes_has_speed_limit
        if cache_path:
            try:
                joblib.dump(data, cache_path, compress='lz4')
                logger.info(f'Cache saved to {cache_path}')
            except Exception as e:
                logger.error(f'Failed to save cache for {cache_path}: {e}')
        return data

    def get_agent_features(self, idx, w2e):
        T = 101
        N = self.agent_num
        ego_agent_future = np.zeros((80, 3), dtype=np.float32)
        ego_future_mask = np.ones((80,), dtype=np.bool_)
        agent_features_past = np.zeros((N, 21, 13), dtype=np.float32)
        agent_features_future = np.zeros((N, 80, 3), dtype=np.float32)
        neighbor_future_mask = np.ones((N, 80), dtype=np.bool_)
        agent_list = []
        id_list = []
        id_dict = {}
        ego_id = None
        if w2e is None:
            raise ValueError('w2e is None')
        rot = w2e[:3, :3]
        with self._open_annotation(self._log_file[idx], 'rt', encoding='utf-8') as gz_file:
            anno = json.load(gz_file)
            for dic in anno['bounding_boxes']:
                if dic['class'] == 'ego_vehicle':
                    ego_id = dic['id']
                    continue
                if dic['class'] == 'traffic_light':
                    continue
                if dic['class'] == 'traffic_sign':
                    continue
                id = dic['id']
                if id not in id_list:
                    id_list.append(id)
                    agent_list.append(dic)
        if ego_id is None:
            raise ValueError(f'ego_vehicle not found in {self._log_file[idx]}')
        agent_list = sorted(agent_list, key=lambda x: x['distance'])[:N]
        for i, agent in enumerate(agent_list):
            id_dict[agent['id']] = i
        st = max(0, idx - 20)
        ed = min(len(self._log_file), idx + 81)
        for t in range(st, ed):
            with self._open_annotation(self._log_file[t], 'rt', encoding='utf-8') as gz_file:
                anno = json.load(gz_file)
                for dic in anno['bounding_boxes']:
                    id = dic['id']
                    if id == ego_id:
                        tt = t - idx + 20
                        p_w = np.array([dic['location'][0], -dic['location'][1], 0.0, 1.0], dtype=np.float32)
                        p_ego = w2e @ p_w.T
                        x = p_ego[0]
                        y = p_ego[1]
                        heading_w = -math.radians(dic['rotation'][2])
                        h_w = np.array([np.cos(heading_w), np.sin(heading_w), 0.0], dtype=np.float32)
                        h_ego = rot @ h_w
                        heading_ego = np.arctan2(h_ego[1], h_ego[0])
                        future_idx = t - idx - 1
                        if 0 <= future_idx < 80:
                            ego_agent_future[future_idx] = np.array([x, y, heading_ego], dtype=np.float32)
                            ego_future_mask[future_idx] = False
                        continue
                    if id not in id_list:
                        continue
                    if id not in id_dict:
                        continue
                    rid = id_dict[id]
                    tt = t - idx + 20
                    p_w = np.array([dic['location'][0], -dic['location'][1], 0.0, 1.0], dtype=np.float32)
                    p_ego = w2e @ p_w.T
                    x = p_ego[0]
                    y = p_ego[1]
                    speed = float(dic.get('speed', 0.0))
                    yaw_rh = -math.radians(dic['rotation'][2])
                    h_w = np.array([np.cos(yaw_rh), np.sin(yaw_rh), 0.0], dtype=np.float32)
                    h_ego = rot @ h_w
                    heading_ego = np.arctan2(h_ego[1], h_ego[0])
                    v_world = np.array([speed * math.cos(yaw_rh), speed * math.sin(yaw_rh), 0.0], dtype=np.float32)
                    v_ego = rot @ v_world
                    vx = v_ego[0]
                    vy = v_ego[1]
                    width = dic['extent'][1] * 2
                    length = dic['extent'][0] * 2
                    future_idx = t - idx - 1
                    if 0 <= future_idx < 80:
                        agent_features_future[rid, future_idx] = np.array([x, y, heading_ego], dtype=np.float32)
                        neighbor_future_mask[rid, future_idx] = False
                    keywords = ['bicycle', 'bike', 'gazelle', 'diamondback', 'century', 'ninja', 'harley', 'low_rider', 'yzf', 'zx125', 'vespa']
                    if (dic['class'] == 'bicycle' or any((key in dic['type_id'] for key in keywords))) and t <= idx:
                        agent_features_past[rid, tt] = np.array([x, y, np.cos(heading_ego), np.sin(heading_ego), vx, vy, width, length, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
                    elif dic['class'] == 'vehicle' and t <= idx:
                        if 'ambulance' in dic['type_id'] or 'firetruck' in dic['type_id']:
                            agent_features_past[rid, tt] = np.array([x, y, np.cos(heading_ego), np.sin(heading_ego), vx, vy, width, length, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                        elif self.is_open(dic['id']):
                            agent_features_past[rid, tt] = np.array([x, y, np.cos(heading_ego), np.sin(heading_ego), vx, vy, width, length, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                        else:
                            agent_features_past[rid, tt] = np.array([x, y, np.cos(heading_ego), np.sin(heading_ego), vx, vy, width, length, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                    elif dic['class'] == 'walker' and t <= idx:
                        agent_features_past[rid, tt] = np.array([x, y, np.cos(heading_ego), np.sin(heading_ego), vx, vy, width, length, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        return (ego_agent_future, agent_features_past, agent_features_future, ego_future_mask, neighbor_future_mask)

    def process_tls(self, idx) -> Dict:
        tls = {}
        with self._open_annotation(self._log_file[idx], 'rt', encoding='utf-8') as gz_file:
            anno = json.load(gz_file)
            for dic in anno['bounding_boxes']:
                if dic['class'] == 'traffic_light' and dic['affects_ego'] == True:
                    point = [(dic['trigger_volume_location'][0], -dic['trigger_volume_location'][1])]
                    lane_keys = get_keys_for_points_in_polygons(point, self.lane_polygons, self.lane_tree)[0]
                    for lane_key in lane_keys:
                        tls[lane_key] = self.tls_dict[dic['state']]
        return tls

    def _is_static_candidate(self, obj: Dict[str, Any]) -> bool:
        type_id = str(obj.get('type_id', '')).lower()
        cls = str(obj.get('class', '')).lower()
        if 'static.prop' in type_id:
            return True
        if cls in {'traffic_cone', 'barrier', 'generic_object', 'static'}:
            return True
        return False

    def _map_static_type(self, type_id: str) -> Tuple[np.ndarray, int]:
        tid = type_id.lower()
        warning_keywords = ['warningconstruction', 'warningaccident', 'trafficwarning', 'czone', 'workzone']
        HARD_PRIORITY = 0
        SOFT_PRIORITY = 1
        if any((k in tid for k in warning_keywords)):
            return (np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), SOFT_PRIORITY)
        return (np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), HARD_PRIORITY)

    def get_static(self, idx, w2e):
        static_objects = np.zeros((self.static_objects_num, 10), dtype=np.float32)
        static_candidates = []
        if w2e is None:
            raise ValueError('w2e is None')
        rot = w2e[:3, :3]
        with self._open_annotation(self._log_file[idx], 'rt', encoding='utf-8') as gz_file:
            anno = json.load(gz_file)
            for dic in anno['bounding_boxes']:
                if not self._is_static_candidate(dic):
                    continue
                type_id = str(dic.get('type_id', ''))
                center = dic.get('center', None)
                extent = dic.get('extent', None)
                if center is None or extent is None:
                    continue
                p_w = np.array([center[0], -center[1], 0.0, 1.0], dtype=np.float32)
                p_ego = w2e @ p_w.T
                dist = float(np.linalg.norm(p_ego[:2]))
                ahead_penalty = 0 if p_ego[0] >= -5.0 else 1
                type_onehot, type_priority = self._map_static_type(type_id)
                static_candidates.append((type_priority, ahead_penalty, dist, dic, p_ego, type_onehot))
        static_candidates = sorted(static_candidates, key=lambda x: (x[0], x[1], x[2]))
        static_candidates = static_candidates[:self.static_objects_num]
        for i, (_, _, _, obj, p_ego, type_onehot) in enumerate(static_candidates):
            rot_z = obj.get('rotation', [0.0, 0.0, 0.0])
            heading_w = -math.radians(float(rot_z[2]))
            h_w = np.array([np.cos(heading_w), np.sin(heading_w), 0.0], dtype=np.float32)
            h_ego = rot @ h_w
            heading_ego = np.arctan2(h_ego[1], h_ego[0])
            ext = obj.get('extent', [0.0, 0.0, 0.0])
            width = float(ext[1]) * 2.0
            length = float(ext[0]) * 2.0
            static_objects[i][:6] = np.array([p_ego[0], p_ego[1], np.cos(heading_ego), np.sin(heading_ego), width, length], dtype=np.float32)
            static_objects[i][6:10] = type_onehot
        return static_objects

    def _get_crosswalk_edges(self, crosswalk, sample_points: int=21):
        bbox = shapely.minimum_rotated_rectangle(crosswalk)
        coords = np.stack(bbox.exterior.coords.xy, axis=-1)
        edge1 = coords[[3, 0]]
        edge2 = coords[[2, 1]]
        edges = np.stack([(edge1 + edge2) * 0.5, edge2, edge1], axis=0)
        vector = edges[:, 1] - edges[:, 0]
        steps = np.linspace(0, 1, sample_points, endpoint=True)[None, :]
        points = edges[:, 0][:, None, :] + vector[:, None, :] * steps[:, :, None]
        return points

    def world_points_to_ego(self, points_xy: np.ndarray, world2ego: np.ndarray) -> np.ndarray:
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

    def _get_candidate_starting_lane(self, query_xy):
        x_min, x_max = (query_xy[0] - 3.0, query_xy[0] + 3.0)
        y_min, y_max = (query_xy[1] - 3.0, query_xy[1] + 3.0)
        patch = box(x_min, y_min, x_max, y_max)
        lane_keys = fast_intersection_query_keys(self.lane_polygons, patch, self.lane_tree)
        lane_ids = [lane_key for lane_key in lane_keys if lane_key in self.route_ids and self.lane_info[lane_key][0].length > 2]
        keep_ids = list(lane_ids)
        for lane_id in lane_ids:
            for next_lane_id in self.next_lane.get(lane_id, []):
                if next_lane_id in keep_ids and next_lane_id != lane_id:
                    keep_ids.remove(next_lane_id)
        return keep_ids

    def find_all_candidate_routes(self, query_xy, lane_id, maximum_length=100.0, search_depth=15):
        candidate_route = []

        def dfs_search(cur_lane_id, visited: List, length):
            visited.append(cur_lane_id)
            new_length = length + self.lane_info[cur_lane_id][0].length
            in_route_next_lane = [next_lane_id for next_lane_id in self.next_lane.get(cur_lane_id, []) if next_lane_id in self.route_ids and next_lane_id not in visited]
            if len(in_route_next_lane) == 0 or len(visited) == search_depth or new_length > maximum_length:
                candidate_route.append(visited)
                return
            for next_lane in in_route_next_lane:
                dfs_search(next_lane, visited.copy(), new_length)
        lane_line = self.lane_info[lane_id][0]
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
        candidate_discrete_path = []
        for lane_list in candidate_route:
            discrete_path = []
            for lane_id_in_path in lane_list:
                discrete_path.extend(self.lane_info[lane_id_in_path][0].coords)
            candidate_discrete_path.append({'path_points': discrete_path, 'lane_keys': lane_list})
        return candidate_discrete_path

    def _trim_discrete_path(self, path_points: List[Tuple[float, float]], query_xy: Tuple[float, float], length: float=100.0, lane_keys: List[Any]=None) -> Tuple[np.ndarray, float, List[Any]]:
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
        except Exception as e:
            print(f'Error during LineString segment extraction: {e}')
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
                if lane_id not in self.lane_info:
                    continue
                lane_len = float(self.lane_info[lane_id][0].length)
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

    def get_reference_lines(self, query_xy, length=100.0):
        discrete_paths = []
        for lane in self._get_candidate_starting_lane(query_xy):
            discrete_paths.extend(self.find_all_candidate_routes(query_xy, lane, maximum_length=length))
        trimmed_paths, trimmed_path_length, trimmed_lane_keys = ([], [], [])
        for route_item in discrete_paths:
            path_points = route_item['path_points']
            lane_keys = route_item['lane_keys']
            path, path_len, path_lane_keys = self._trim_discrete_path(path_points, query_xy, length, lane_keys=lane_keys)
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

    def get_map_features(self, idx, query_xy, w2e):
        if w2e is None:
            raise ValueError('w2e is None')
        x_min, x_max = (query_xy[0] - self.radius, query_xy[0] + self.radius)
        y_min, y_max = (query_xy[1] - self.radius, query_xy[1] + self.radius)
        patch = box(x_min, y_min, x_max, y_max)
        lane_keys = fast_intersection_query_keys(self.lane_polygons, patch, self.lane_tree)
        crs_keys = fast_intersection_query_keys(self.crs_info, patch, self.crs_tree)
        q_xy = np.asarray(query_xy, dtype=np.float32)
        query_point = Point(float(q_xy[0]), float(q_xy[1]))
        map_feature_candidates = []
        for lane_key in lane_keys:
            try:
                dist = float(self.lane_polygons[lane_key].distance(query_point))
            except Exception:
                dist = float('inf')
            map_feature_candidates.append((dist, 0, 'lane', lane_key))
        for crs_key in crs_keys:
            try:
                dist = float(self.crs_info[crs_key].distance(query_point))
            except Exception:
                dist = float('inf')
            map_feature_candidates.append((dist, 1, 'crs', crs_key))
        map_feature_candidates.sort(key=lambda x: (x[0], x[1]))
        P = self.lane_len
        lanes = np.zeros((self.lane_num, self.lane_len, 14), dtype=np.float32)
        lanes_speed_limit = np.zeros((self.lane_num, 1), dtype=np.float32)
        lanes_has_speed_limit = np.zeros((self.lane_num, 1), dtype=np.bool_)
        route_lanes = np.zeros((self.route_num, self.lane_len, 12), dtype=np.float32)
        route_lanes_speed_limit = np.zeros((self.route_num, 1), dtype=np.float32)
        route_lanes_has_speed_limit = np.zeros((self.route_num, 1), dtype=np.bool_)
        tls = self.process_tls(idx)
        lane_token_count = 0
        lane_token_index = {}
        for _, _, feature_type, feature_key in map_feature_candidates:
            if lane_token_count >= self.lane_num:
                break
            if feature_type == 'lane':
                lane_key = feature_key
                lane = self.lane_info[lane_key]
                if np.asarray(lane[0].coords).shape == ():
                    print('empty_laneid:', lane_key, len(lane[0].coords))
                if lane_key in tls.keys():
                    tls_one_hot = tls[lane_key]
                else:
                    tls_one_hot = [0, 0, 0, 1]
                tls_one_hot = np.array(tls_one_hot, dtype=np.float32)
                tls_one_hot = np.tile(tls_one_hot, (self.lane_len, 1))
                centerline_world, left_bound_world, right_bound_world = interpolate_lane_window(np.asarray(lane[0].coords), np.asarray(lane[1].coords), np.asarray(lane[2].coords), query_xy, self.radius, P)
                centerline = self.world_points_to_ego(centerline_world, w2e)
                left_bound = self.world_points_to_ego(left_bound_world, w2e)
                right_bound = self.world_points_to_ego(right_bound_world, w2e)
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
                speed_mps, has_speed = self._lookup_lane_speed_limit(centerline_world)
                lanes_speed_limit[lane_token_count] = speed_mps
                lanes_has_speed_limit[lane_token_count] = has_speed
                lane_token_index[lane_key] = lane_token_count
                lane_token_count += 1
            else:
                crs_key = feature_key
                crs = self.crs_info[crs_key]
                edges_world = self._get_crosswalk_edges(crs, sample_points=P)
                centerline_world = edges_world[0]
                left_bound_world = edges_world[1]
                right_bound_world = edges_world[2]
                centerline = self.world_points_to_ego(centerline_world, w2e)
                left_bound = self.world_points_to_ego(left_bound_world, w2e)
                right_bound = self.world_points_to_ego(right_bound_world, w2e)
                polyline_vector = np.diff(centerline, axis=0)
                polyline_vector = np.vstack([polyline_vector, np.zeros((1, 2), dtype=centerline.dtype)])
                tls_one_hot = np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (self.lane_len, 1))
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
        reference_lines = self.get_reference_lines(query_xy, length=100.0)
        route_id_set = set(self.route_ids)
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
            for lane_id in self.route_ids:
                if lane_id in lane_token_index and lane_id in lane_keys_set:
                    ordered_route_lane_ids.append(lane_id)
        count = 0
        for lane_id in ordered_route_lane_ids:
            token_idx = lane_token_index.get(lane_id, None)
            if token_idx is None:
                continue
            if count >= self.route_num:
                break
            route_lanes[count] = lanes[token_idx][:, :12]
            route_lanes_speed_limit[count] = lanes_speed_limit[token_idx]
            route_lanes_has_speed_limit[count] = lanes_has_speed_limit[token_idx]
            count += 1
        return (lanes, lanes_speed_limit, lanes_has_speed_limit, route_lanes, route_lanes_speed_limit, route_lanes_has_speed_limit)
