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
from b2d_plan.scene_pipeline.geometry import *

class PlutoRecipe:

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

    def get_map_features(self, query_xy):
        x_min, x_max = (query_xy[0] - self.radius, query_xy[0] + self.radius)
        y_min, y_max = (query_xy[1] - self.radius, query_xy[1] + self.radius)
        patch = box(x_min, y_min, x_max, y_max)
        lane_keys = fast_intersection_query_keys(self.lane_polygons, patch, self.lane_tree)
        crs_keys = fast_intersection_query_keys(self.crs_info, patch, self.crs_tree)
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
            lane = self.lane_info[lane_key]
            if np.asarray(lane[0].coords).shape == ():
                print('empty_laneid:', lane_key, len(lane[0].coords))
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
            polygon_on_route[idx] = lane_key in self.route_ids
            polygon_tl_status[idx] = self.tls[lane_key] if lane_key in self.tls else TrafficLightStatusType.UNKNOWN
            polygon_has_speed_limit[idx] = self.has_speed_limit[lane_key]
            if self.has_speed_limit[lane_key]:
                polygon_speed_limit[idx] = self.speed_limit[lane_key]
            polygon_road_block_id[idx] = lane_key[0]
        for i, crs_key in enumerate(crs_keys):
            idx = i + len(lane_keys)
            crs = self.crs_info[crs_key]
            edges = self._get_crosswalk_edges(crs)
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

    def global_to_pixel(self, coord: np.ndarray, angle, origin):
        resolution_hw = np.array([0.2, -0.2], dtype=np.float32)
        offset = np.array([300, 300], dtype=np.float32)
        rot_mat = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float64)
        coord = np.matmul(coord - origin, rot_mat)
        coord = coord / resolution_hw + offset
        return coord

    def fill_polyline(self, mask, polyline, angle, origin, value=1):
        polyline = self.global_to_pixel(polyline, angle, origin)
        cv2.polylines(mask, [np.round(polyline.reshape(-1, 1, 2)).astype(np.int32)], isClosed=False, color=value, thickness=1)

    def fill_polygon(self, mask, polygon, angle, origin, value=1):
        polygon = self.global_to_pixel(np.stack(polygon.exterior.coords.xy, axis=1), angle, origin)
        cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], value)

    def fill_convex_polygon(self, mask, polygon, angle, origin, value=1):
        polygon = self.global_to_pixel(np.stack(polygon.exterior.coords.xy, axis=1), angle, origin)
        cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), value)

    def build_cost_maps(self, agents: Dict[str, np.ndarray], agents_polygon: List[Polygon], angle, query_xy):
        height = 600
        width = 600
        resolution = 0.2
        radius = max(height, width) * resolution / 2
        drivable_area_mask = np.zeros((height, width), dtype=np.uint8)
        speed_limit_mask = np.zeros((height, width), dtype=np.float32)
        x_min, x_max = (query_xy[0] - radius, query_xy[0] + radius)
        y_min, y_max = (query_xy[1] - radius, query_xy[1] + radius)
        patch = box(x_min, y_min, x_max, y_max)
        lane_keys = fast_intersection_query_keys(self.lane_polygons, patch, self.lane_tree)
        for key in lane_keys:
            if isinstance(self.lane_polygons[key], MultiPolygon):
                continue
            self.fill_polygon(drivable_area_mask, self.lane_polygons[key], angle, query_xy, value=1)
        if agents is not None:
            position = agents['position']
            valid_mask = agents['valid_mask']
            for pos, mask, polygon in zip(position, valid_mask, agents_polygon):
                if mask.sum() < 50:
                    continue
                pos = pos[mask]
                displacement = np.linalg.norm(pos[-1] - pos[0])
                if displacement < 1.0:
                    self.fill_convex_polygon(drivable_area_mask, polygon, angle, query_xy, value=0)
        distance = ndimage.distance_transform_edt(drivable_area_mask)
        inv_distance = ndimage.distance_transform_edt(1 - drivable_area_mask)
        drivable_area_sdf = distance - inv_distance
        drivable_area_sdf *= resolution
        return (drivable_area_sdf[:, :, None].astype(np.float16),)

    def _get_candidate_starting_lane(self, query_xy):
        x_min, x_max = (query_xy[0] - 3.0, query_xy[0] + 3.0)
        y_min, y_max = (query_xy[1] - 3.0, query_xy[1] + 3.0)
        patch = box(x_min, y_min, x_max, y_max)
        lane_keys = fast_intersection_query_keys(self.lane_polygons, patch, self.lane_tree)
        lane_ids = [lane_key for lane_key in lane_keys if lane_key in self.route_ids and self.lane_info[lane_key][0].length > 2]
        keep_ids = lane_ids
        for lane_id in lane_ids:
            for next_laneid in self.next_lane[lane_id]:
                if next_laneid in keep_ids and next_laneid != lane_id:
                    keep_ids.remove(next_laneid)
        return keep_ids

    def find_all_candidate_routes(self, query_xy, lane_id, maximum_length=100, search_depth=15):
        candidate_route = []

        def dfs_search(cur_lane_id, visited: List, length):
            visited.append(cur_lane_id)
            new_length = length + self.lane_info[cur_lane_id][0].length
            in_route_next_lane = [next_lane_id for next_lane_id in self.next_lane[cur_lane_id] if next_lane_id in self.route_ids if next_lane_id not in visited]
            if len(in_route_next_lane) == 0 or len(visited) == search_depth or new_length > maximum_length:
                candidate_route.append(visited)
                return
            for next_lane in in_route_next_lane:
                dfs_search(next_lane, visited.copy(), new_length)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            start_progress = self.lane_info[lane_id][0].project(Point(*query_xy))
        init_offset = -start_progress
        dfs_search(lane_id, [], init_offset)
        candidate_discrete_path = []
        for lane_list in candidate_route:
            discrete_path = []
            length = init_offset
            for lane_id in lane_list:
                discrete_path.extend(self.lane_info[lane_id][0].coords)
                length += self.lane_info[lane_id][0].length
            candidate_discrete_path.append(discrete_path)
        return candidate_discrete_path

    def _trim_discrete_path(self, path_points: List[Tuple[float, float]], query_xy: Tuple[float, float], length: float=100.0) -> Tuple[np.ndarray, float]:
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
            print('path_length <= 0')
            pass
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
            print(f'Error during LineString segment extraction: {e}')
            trimmed_coords = []
        np_trimmed_path = np.array(trimmed_coords)
        if np_trimmed_path.size > 0:
            diff = np.diff(np_trimmed_path, axis=0)
            unique_mask = np.append(True, np.any(diff != 0, axis=1))
            np_trimmed_path = np_trimmed_path[unique_mask]
        return (calculate_and_extend_with_heading_list(np_trimmed_path), path_length)

    def get_reference_lines(self, query_xy, length=100):
        discrete_paths = []
        for lane in self._get_candidate_starting_lane(query_xy):
            discrete_paths.extend(self.find_all_candidate_routes(query_xy, lane, maximum_length=length))
        trimmed_paths, trimmed_path_length = ([], [])
        for discrete_path in discrete_paths:
            path, path_len = self._trim_discrete_path(discrete_path, query_xy, length)
            if path_len > 0:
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

    def _get_reference_line_feature(self, query_xy, ego_future):
        radius = 120.0
        reference_lines = self.get_reference_lines(query_xy, length=radius)
        if len(reference_lines) == 0:
            print('why', query_xy)
        n_points = int(radius / 1.0)
        position = np.zeros((len(reference_lines), n_points, 2), dtype=np.float64)
        vector = np.zeros((len(reference_lines), n_points, 2), dtype=np.float64)
        orientation = np.zeros((len(reference_lines), n_points), dtype=np.float64)
        valid_mask = np.zeros((len(reference_lines), n_points), dtype=np.bool_)
        future_projection = np.zeros((len(reference_lines), 8, 2), dtype=np.float64)
        if len(ego_future) > 0:
            linestring = [LineString(reference_lines[i]) for i in range(len(reference_lines))]
            future_samples = ego_future[9::10]
            future_samples = [Point(xy) for xy in future_samples]
        for i, line in enumerate(reference_lines):
            subsample = line[::4][:n_points + 1]
            n_valid = len(subsample)
            if n_valid <= 1:
                print('n_valid<=1', n_valid)
                subsample = line[:n_points + 1]
                n_valid = len(subsample)
            position[i, :n_valid - 1] = subsample[:-1, :2]
            vector[i, :n_valid - 1] = np.diff(subsample[:, :2], axis=0)
            orientation[i, :n_valid - 1] = subsample[:-1, 2]
            valid_mask[i, :n_valid - 1] = True
            if len(ego_future) > 0:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    for j, future_sample in enumerate(future_samples):
                        future_projection[i, j, 0] = linestring[i].project(future_sample)
                        future_projection[i, j, 1] = linestring[i].distance(future_sample)
        r_key_padding_mask = ~valid_mask.any(-1)
        if r_key_padding_mask.all():
            pass
            print('empty')
        return {'position': position, 'vector': vector, 'orientation': orientation, 'valid_mask': valid_mask, 'future_projection': future_projection}
