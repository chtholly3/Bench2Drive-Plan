# Geometry routines extracted from the original Bench2Drive-Plan PLUTO adaptation.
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
    if len(lane_candidates) > 1:
        lane_ids_sequence.append(lane_candidates[0])
    return lane_ids_sequence
