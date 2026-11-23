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

def find_top_k_closest_lines(lines_list, target_pos, top_k=3):
    target_pos = np.array(target_pos, dtype=np.float32)
    min_distances = []
    for line in lines_list:
        line_pts = np.array(line, dtype=np.float32)
        if len(line_pts) == 0:
            min_distances.append(float('inf'))
            continue
        deltas = line_pts - target_pos
        dist_squares = (deltas ** 2).sum(axis=1)
        closest_dist = np.sqrt(dist_squares.min())
        min_distances.append(closest_dist)
    min_distances = np.array(min_distances, dtype=np.float32)
    sorted_indices = np.argsort(min_distances)
    closest_line_indices = sorted_indices[:top_k].tolist()
    return closest_line_indices

def geometric_deduplicate(lines_list, dist_threshold=0.8, max_points=20):
    padded_lines = []
    original_lengths = []
    for line in lines_list:
        current_len = line.shape[0]
        original_lengths.append(current_len)
        if current_len < max_points:
            last_point = line[-1]
            padding = np.tile(last_point, (max_points - current_len, 1))
            padded = np.vstack([line, padding])
        else:
            padded = line[:max_points]
        padded_lines.append(padded)
    lines = np.array(padded_lines, dtype=np.float32)
    num_lines = lines.shape[0]
    keep_indices = []
    visited = np.zeros(num_lines, dtype=bool)
    for i in range(num_lines):
        if visited[i]:
            continue
        keep_indices.append(i)
        visited[i] = True
        line_A = lines[i]
        len_A = original_lengths[i]
        for j in range(i + 1, num_lines):
            if visited[j]:
                continue
            line_B = lines[j]
            len_B = original_lengths[j]
            valid_len = min(len_A, len_B)
            A_valid = line_A[:valid_len]
            B_valid = line_B[:valid_len]
            dist_matrix = np.sqrt(((A_valid[:, np.newaxis, :] - B_valid[np.newaxis, :, :]) ** 2).sum(axis=2))
            if (dist_matrix.min(axis=1) < dist_threshold).all() and (dist_matrix.min(axis=0) < dist_threshold).all():
                visited[j] = True
    return [lines_list[idx] for idx in keep_indices]

class LanguageRecipe:

    @staticmethod
    def get_point_orientation_description(point, mid_point=[0, 0]):
        threshold = 0.3
        xp, yp = point
        x0, y0 = mid_point
        if abs(xp - x0) > threshold:
            if xp > x0:
                if abs(yp - y0) < threshold:
                    return 'front'
                elif yp > y0:
                    return 'left front'
                elif yp <= y0:
                    return 'right front'
            elif abs(yp - y0) < threshold:
                return 'rear'
            elif yp > y0:
                return 'left rear'
            elif yp <= y0:
                return 'right rear'
        elif yp > y0:
            return 'left'
        else:
            return 'right'

    @staticmethod
    def traj_to_action(traj_list):
        traj_list = np.array(traj_list)
        x_diff = np.diff(traj_list[:, 0])
        y_diff = np.diff(traj_list[:, 1])
        speeds = np.sqrt(x_diff ** 2 + y_diff ** 2)
        distance_threshold = 0.05
        if np.mean(speeds) < distance_threshold:
            return 'Keep in place'
        speed_diff_mean = np.mean(np.diff(speeds))
        yaw_mean = np.mean(np.diff(traj_list[:, 2]))
        xd, yd, _ = traj_list[-1]
        angle_to_destination = math.atan2(yd, xd)
        acceleration_threshold = 0.02
        yaw_mean_threshold = 0.02
        if speed_diff_mean > acceleration_threshold:
            speed_status = 'Accelerates to'
        elif speed_diff_mean < -acceleration_threshold:
            speed_status = 'Decelerate to'
        else:
            speed_status = 'Uniform to'
        if abs(angle_to_destination) > 2.35:
            if angle_to_destination > 0:
                return f'{speed_status} turn left and make a U-turn.'
            else:
                return f'{speed_status} turn right and make a U-turn.'
        if yaw_mean > yaw_mean_threshold:
            return f'{speed_status} make a left turn'
        elif yaw_mean < -yaw_mean_threshold:
            return f'{speed_status} make a right turn'
        else:
            if speed_status == 'Uniform to':
                return 'Uniform to go straight'
            return f'{speed_status} go straight'

    @staticmethod
    def lane_to_action(lane_list):
        lane_list = np.array(lane_list)
        deltas = np.diff(lane_list, axis=0)
        angles = np.arctan2(deltas[:, 1], deltas[:, 0])
        mean_angle = np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))
        straight_angle_threshold = 0.25
        if -straight_angle_threshold <= mean_angle < straight_angle_threshold:
            return 'Go straight'
        elif straight_angle_threshold <= mean_angle < np.pi / 2:
            return 'Turn left'
        elif -np.pi / 2 <= mean_angle < -straight_angle_threshold:
            return 'Turn right'
        else:
            return 'Make a U-turn'

    @staticmethod
    def get_rectangle_from_pose(pose, width, length):
        xm, ym, heading = pose
        l_half = length / 2.0
        w_half = width / 2.0
        local_corners = np.array([[l_half, w_half], [l_half, -w_half], [-l_half, -w_half], [-l_half, w_half]], dtype=np.float32)
        cos_h = math.cos(heading)
        sin_h = math.sin(heading)
        R = np.array([[cos_h, -sin_h], [sin_h, cos_h]], dtype=np.float32)
        global_corners = np.dot(local_corners, R.T) + np.array([xm, ym])
        return global_corners.tolist()

    def round_list(self, lst):
        return [round(data, self.accuracy) for data in lst]

    def round_2d_list(self, lsts):
        return [self.round_list(lst) for lst in lsts]

    def round_vertices(self, vertices):
        return [self.round_list(point) for point in vertices]

    def is_two_wheeler(self, type_id):
        type_id = type_id.lower()
        keywords = ['bicycle', 'bike', 'gazelle', 'diamondback', 'century', 'ninja', 'harley', 'low_rider', 'yzf', 'zx125', 'vespa']
        return 'vehicle' in type_id and any((key in type_id for key in keywords))

    def is_open(self, id):
        if self.door_open == 1 and id == '56761':
            return 1
        if self.door_open == 2 and id == '45851':
            return 1
        if self.door_open == 3 and id == '3696':
            return 1
        return 0

    def get_agent_features(self, idx):
        max_agents = 10
        agent_list = []
        id_list = []
        ego_id = None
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
        agent_list = sorted(agent_list, key=lambda x: x['distance'])[:max_agents]
        N = len(agent_list)
        agents_category = []
        agents_shapes = []
        agents_poses = []
        agents_velocitys = []
        agents_predictions = []
        for i, agent in enumerate(agent_list):
            type_id = agent['type_id']
            if self.is_two_wheeler(type_id):
                agents_category.append('Bicycle')
            elif self.is_open(agent['id']):
                agents_category.append('Vehicle with an open door')
            elif 'ambulance' in type_id or 'firetruck' in type_id:
                agents_category.append('Emergency vehicle')
            elif type_id == 'walker':
                agents_category.append('Walker')
            else:
                agents_category.append('Vehicle')
            order = [0, 2, 6, 4]
            polygon_point = []
            for i in order:
                polygon_point.append((agent['world_cord'][i][0], -agent['world_cord'][i][1]))
            agents_shapes.append(polygon_point)
            heading = -math.radians(agent['rotation'][2])
            xm = agent['location'][0]
            ym = -agent['location'][1]
            agents_poses.append((xm, ym, heading))
            vx = agent['speed'] * np.cos(heading)
            vy = agent['speed'] * np.sin(heading)
            agents_velocitys.append((vx, vy))
            agents_predictions.append([xm + vx * self.predict_second, ym + vy * self.predict_second])
        return (agents_category, agents_shapes, agents_poses, agents_velocitys, agents_predictions)

    def get_static(self, idx):
        static_category = []
        static_shapes = []
        static_poses = []
        radius = 30.0
        max_static = 5
        with self._open_annotation(self._log_file[idx], 'rt', encoding='utf-8') as gz_file:
            anno = json.load(gz_file)
            for dic in anno['bounding_boxes']:
                if dic['class'] != 'traffic_sign':
                    continue
                type_id = dic['type_id']
                if 'static.prop' not in type_id:
                    continue
                dis = dic['distance']
                if dis > radius:
                    continue
                type_id = type_id.lower()
                if 'barrier' in type_id:
                    static_category.append('Barrier')
                elif 'cone' in type_id:
                    static_category.append('Cone')
                else:
                    static_category.append('Obstacle')
                heading = np.radians(dic['rotation'][2])
                cr_pose = (dic['location'][0], -dic['location'][1], -heading)
                static_poses.append(cr_pose)
                static_shapes.append(self.get_rectangle_from_pose(cr_pose, dic['extent'][1] * 2, dic['extent'][0] * 2))
        return (static_category[:max_static], static_shapes[:max_static], static_poses[:max_static])

    def get_agent_features2(self, idx):
        max_agents = 10
        agent_list = []
        id_list = []
        ego_id = None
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
        agent_list = sorted(agent_list, key=lambda x: x['distance'])[:max_agents]
        N = len(agent_list)
        agents_category = []
        agents_shapes = []
        agents_poses = []
        for i, agent in enumerate(agent_list):
            type_id = agent['type_id']
            if self.is_two_wheeler(type_id):
                agents_category.append('Bicycle')
            elif self.is_open(agent['id']):
                agents_category.append('Vehicle with an open door')
            elif 'ambulance' in type_id or 'firetruck' in type_id:
                agents_category.append('Emergency vehicle')
            elif type_id == 'walker':
                agents_category.append('Walker')
            else:
                agents_category.append('Vehicle')
            order = [0, 2, 6, 4]
            polygon_point = []
            for i in order:
                polygon_point.append((agent['world_cord'][i][0], -agent['world_cord'][i][1]))
            agents_shapes.append(polygon_point)
            heading = -math.radians(agent['rotation'][2])
            xm = agent['location'][0]
            ym = -agent['location'][1]
            agents_poses.append((xm, ym, heading))
        max_static = 5
        static_cnt = 0
        with self._open_annotation(self._log_file[idx], 'rt', encoding='utf-8') as gz_file:
            anno = json.load(gz_file)
            for dic in anno['bounding_boxes']:
                if static_cnt >= max_static:
                    break
                if dic['class'] != 'traffic_sign':
                    continue
                type_id = dic['type_id']
                if 'static.prop' not in type_id:
                    continue
                dis = dic['distance']
                if dis > 30.0:
                    continue
                type_id = type_id.lower()
                if 'barrier' in type_id:
                    agents_category.append('Barrier')
                elif 'cone' in type_id:
                    agents_category.append('Cone')
                else:
                    agents_category.append('Obstacle')
                static_cnt += 1
                heading = np.radians(dic['rotation'][2])
                cr_pose = (dic['location'][0], -dic['location'][1], -heading)
                agents_poses.append(cr_pose)
                agents_shapes.append(self.get_rectangle_from_pose(cr_pose, dic['extent'][1] * 2, dic['extent'][0] * 2))
        return (agents_poses, agents_shapes, agents_category)

    def process_tls(self, anno):
        for dic in anno['bounding_boxes']:
            if dic['class'] == 'traffic_light' and dic['affects_ego'] == True:
                point = [(dic['trigger_volume_location'][0], -dic['trigger_volume_location'][1])]
                lane_keys = get_keys_for_points_in_polygons(point, self.lane_polygons, self.lane_tree)[0]
                for lane_key in lane_keys:
                    if dic['state'] == 0:
                        self.tls[lane_key] = TrafficLightStatusType.RED
                    elif dic['state'] == 1:
                        self.tls[lane_key] = TrafficLightStatusType.GREEN
                    elif dic['state'] == 2:
                        self.tls[lane_key] = TrafficLightStatusType.YELLOW
                    else:
                        self.tls[lane_key] = TrafficLightStatusType.UNKNOWN

    def get_lane_ids_from_trajectory(self, dic1, dic2, trajectory, lane_tree) -> List[Any]:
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
        for i, point_xy in enumerate(trajectory):
            current_point = Point(point_xy)
            if last_lane_id and dic1[last_lane_id].contains(current_point):
                idx = i
                while idx >= 0 and self.loc_lane[idx] == None:
                    self.loc_lane[idx] = current_lane_id
                    idx -= 1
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
                idx = i
                while idx >= 0 and self.loc_lane[idx] == None:
                    self.loc_lane[idx] = current_lane_id
                    idx -= 1
                lane_candidates = []
            elif not lane_candidates:
                all_found_ids = global_search(current_point)
                if len(all_found_ids) == 1:
                    current_lane_id = all_found_ids.pop()
                    last_lane_id = current_lane_id
                    lane_ids_sequence.append(current_lane_id)
                    idx = i
                    while idx >= 0 and self.loc_lane[idx] == None:
                        self.loc_lane[idx] = current_lane_id
                        idx -= 1
                elif all_found_ids:
                    lane_candidates = all_found_ids
        if len(lane_candidates) > 1:
            lane_ids_sequence.append(lane_candidates[0])
            idx = len(self.trajectory) - 1
            while idx >= 0 and self.loc_lane[idx] == None:
                self.loc_lane[idx] = lane_candidates[0]
                idx -= 1
        idx = len(self.trajectory) - 1
        while idx >= 0 and self.loc_lane[idx] == None:
            self.loc_lane[idx] = last_lane_id
            idx -= 1
        return lane_ids_sequence

    def sample_forward_points(self, line_points, target_pos, max_points=20):
        line_points = np.array(line_points, dtype=np.float32)
        target_pos = np.array(target_pos, dtype=np.float32)
        dist_squares = ((line_points - target_pos) ** 2).sum(axis=1)
        closest_idx = np.argmin(dist_squares)
        selected_points = line_points[closest_idx:closest_idx + max_points]
        return selected_points

    def sample_forward_by_distance(self, line_points, target_pos, max_distance=100.0, num_samples=10):
        line_points = np.array(line_points, dtype=np.float32)
        target_pos = np.array(target_pos, dtype=np.float32)
        dist_squares = ((line_points - target_pos) ** 2).sum(axis=1)
        closest_idx = np.argmin(dist_squares)
        cumdist = 0.0
        end_idx = closest_idx
        for i in range(closest_idx, len(line_points) - 1):
            cumdist += np.linalg.norm(line_points[i + 1] - line_points[i])
            end_idx = i + 1
            if cumdist >= max_distance:
                break
        segment = line_points[closest_idx:end_idx + 1]
        if len(segment) < 2:
            if len(segment) == 0:
                return np.zeros((0, 2), dtype=np.float32)
            return np.tile(segment[0], (num_samples, 1))
        seg_dists = np.zeros(len(segment), dtype=np.float32)
        for i in range(1, len(segment)):
            seg_dists[i] = seg_dists[i - 1] + np.linalg.norm(segment[i] - segment[i - 1])
        total_dist = seg_dists[-1]
        sample_dists = np.linspace(0, total_dist, num_samples)
        sampled = []
        for d in sample_dists:
            idx = np.searchsorted(seg_dists, d)
            if idx == 0:
                sampled.append(segment[0])
            elif idx >= len(segment):
                sampled.append(segment[-1])
            else:
                t = (d - seg_dists[idx - 1]) / max(seg_dists[idx] - seg_dists[idx - 1], 1e-06)
                sampled.append(segment[idx - 1] + t * (segment[idx] - segment[idx - 1]))
        return np.array(sampled, dtype=np.float32)

    def _get_upcoming_stop_line(self, global_centerline, center_xy, rotate_mat, stop_tree, stop_polygons):
        if global_centerline is None or len(global_centerline) <= 1 or stop_tree is None:
            return None
        centerline_line = LineString(global_centerline[..., :2])
        intersected_stops = []
        potential_indices = stop_tree.query(centerline_line)
        for index in potential_indices:
            index = int(index)
            stop_poly = stop_polygons[index]
            if not stop_poly.is_valid:
                stop_poly = stop_poly.buffer(0)
            if stop_poly.intersects(centerline_line):
                intersection_geom = stop_poly.intersection(centerline_line)
                if intersection_geom.geom_type == 'Point':
                    first_intersect_dist = centerline_line.project(intersection_geom)
                elif intersection_geom.geom_type in ['MultiPoint', 'LineString', 'MultiLineString']:
                    coords = list(intersection_geom.coords) if hasattr(intersection_geom, 'coords') else []
                    if not coords:
                        for geom in intersection_geom.geoms:
                            coords.extend(list(geom.coords))
                    if not coords:
                        continue
                    first_intersect_dist = min([centerline_line.project(Point(pt)) for pt in coords])
                else:
                    continue
                intersected_stops.append({'polygon': stop_poly, 'dist_on_lane': first_intersect_dist})
        if not intersected_stops:
            return None
        intersected_stops.sort(key=lambda x: x['dist_on_lane'])
        current_stop_polygon = intersected_stops[0]['polygon']
        vertices = list(current_stop_polygon.exterior.coords)
        sorted_vertices = sorted(vertices[:4], key=lambda pt: (pt[0] - center_xy[0]) ** 2 + (pt[1] - center_xy[1]) ** 2)
        pt1, pt2 = (np.array(sorted_vertices[0]), np.array(sorted_vertices[1]))
        pt1_local = np.matmul(pt1 - center_xy, rotate_mat)
        pt2_local = np.matmul(pt2 - center_xy, rotate_mat)
        if pt1_local[1] > pt2_local[1]:
            x_left, y_left = pt1_local
            x_right, y_right = pt2_local
        else:
            x_left, y_left = pt2_local
            x_right, y_right = pt1_local
        stop_distance = max(0.0, (x_left + x_right) / 2.0)
        if stop_distance <= -2.0:
            return None
        return {'x_left': x_left, 'y_left': y_left, 'x_right': x_right, 'y_right': y_right, 'distance': stop_distance}

    def get_input_for_iter(self, idx):
        with self._open_annotation(self._log_file[idx], 'rt', encoding='utf-8') as gz_file:
            anno = json.load(gz_file)
        center_xy = (anno['bounding_boxes'][0]['location'][0], -anno['bounding_boxes'][0]['location'][1])
        center_angle = -math.radians(anno['bounding_boxes'][0]['rotation'][2])
        center_xy = np.array(center_xy)
        rotate_mat = np.array([[np.cos(center_angle), -np.sin(center_angle)], [np.sin(center_angle), np.cos(center_angle)]], dtype=np.float32)
        ego_pose = [0.0, 0.0, 0.0]
        dic = anno['bounding_boxes'][0]
        ego_vertice = []
        order = [0, 2, 6, 4]
        for i in order:
            ego_vertice.append((dic['world_cord'][i][0], -dic['world_cord'][i][1]))
        ego_vertice = np.array(ego_vertice)
        ego_velocity = anno['speed']
        ego_acceleration = anno['acceleration'][2]
        ego_vertice[..., :2] = np.matmul(ego_vertice[..., :2] - center_xy, rotate_mat)
        agents_category, agents_shapes, agents_poses, agents_velocitys, agents_predictions = self.get_agent_features(idx)
        static_category, static_shapes, static_poses = self.get_static(idx)
        agents_shapes = np.array(agents_shapes)
        static_shapes = np.array(static_shapes)
        agents_poses = np.array(agents_poses)
        static_poses = np.array(static_poses)
        agents_velocitys = np.array(agents_velocitys)
        agents_predictions = np.array(agents_predictions)
        if agents_shapes.shape[0] != 0:
            agents_shapes[..., :2] = np.matmul(agents_shapes[..., :2] - center_xy, rotate_mat)
            agents_poses[..., :2] = np.matmul(agents_poses[..., :2] - center_xy, rotate_mat)
            agents_poses[..., 2] -= center_angle
            agents_velocitys[..., :2] = np.matmul(agents_velocitys[..., :2], rotate_mat)
            agents_predictions[..., :2] = np.matmul(agents_predictions[..., :2] - center_xy, rotate_mat)
        if static_shapes.shape[0] != 0:
            static_shapes[..., :2] = np.matmul(static_shapes[..., :2] - center_xy, rotate_mat)
            static_poses[..., :2] = np.matmul(static_poses[..., :2] - center_xy, rotate_mat)
            static_poses[..., 2] -= center_angle
        agents_num = len(agents_poses)
        static_num = len(static_poses)
        input_str = ''
        input_str += 'Perception:\n'
        for i in range(agents_num):
            if abs(agents_poses[i][0]) > 100000.0 or abs(agents_poses[i][1]) > 100000.0:
                continue
            input_str += '- '
            input_str += agents_category[i]
            input_str += ':\n'
            input_str += '-- Shape: '
            input_str += str(self.round_vertices(agents_shapes[i]))
            input_str += '\n'
            input_str += '-- Pose: '
            input_str += str(self.round_list(agents_poses[i]))
            input_str += '\n'
            input_str += '-- Velocity: '
            input_str += str(self.round_list(agents_velocitys[i]))
            input_str += '\n'
            input_str += '-- Prediction: '
            input_str += str(self.round_list(agents_predictions[i]))
            input_str += '\n'
        for i in range(static_num):
            input_str += '- '
            input_str += static_category[i]
            input_str += ':\n'
            input_str += '-- Shape: '
            input_str += str(self.round_vertices(static_shapes[i]))
            input_str += '\n'
            input_str += '-- Pose: '
            input_str += str(self.round_list(static_poses[i]))
            input_str += '\n'
            input_str += '-- Velocity: '
            input_str += 'Static'
            input_str += '\n'
            input_str += '-- Prediction: '
            input_str += 'Unavailable'
            input_str += '\n'
        input_str += '\n'
        input_str += 'Ego-States:\n'
        input_str += '- Shape: '
        input_str += str(self.round_vertices(ego_vertice))
        input_str += '\n'
        input_str += '- Pose: '
        input_str += str(self.round_list(ego_pose))
        input_str += '\n'
        input_str += '- Velocity: '
        input_str += str(round(ego_velocity, self.accuracy))
        input_str += '\n'
        input_str += '- Acceleration: '
        input_str += str(round(ego_acceleration, self.accuracy))
        input_str += '\n'
        input_str += '\n'
        input_str += 'Historical Trajectory:\n'
        cnt = 1
        step = int(self.historical_sample_interval / self.raw_sample_interval)
        history_trajectory = []
        last_pt = ego_pose.copy()
        for _ in range(self.historical_pose_num):
            index = idx - step * cnt
            if index < 0:
                history_trajectory.append(last_pt)
                continue
            hist_pt = np.array(self.trajectory[index])
            hist_pt[:2] = np.matmul(hist_pt[:2] - center_xy, rotate_mat)
            hist_pt[2] -= center_angle
            history_trajectory.append(self.round_list(hist_pt))
            last_pt = self.round_list(hist_pt)
            cnt += 1
        history_trajectory.reverse()
        input_str += str(history_trajectory)
        input_str += '\n'
        input_str += '\n'
        if None in self.loc_lane:
            print(self.log_file_path, '\n', self.loc_lane)
        self.current_nearest_line_idx = self.loc_lane[idx]
        self.tls = {}
        self.process_tls(anno)
        self.traffic_status = self.tls[self.current_nearest_line_idx] if self.current_nearest_line_idx in self.tls else TrafficLightStatusType.UNKNOWN
        sp_limit = self.speed_limit[self.current_nearest_line_idx] if self.has_speed_limit[self.current_nearest_line_idx] else 0.0
        sp_limit = float(sp_limit)
        self.sp_limit = sp_limit
        input_str += 'Map Insights:\n'
        input_str += f'- Traffic Light Status: {self.traffic_status.name}\n'
        input_str += f'- Speed Limit: {str(round(sp_limit, self.accuracy))}\n'
        global_centerline = self.sample_forward_by_distance(self.lane_info[self.current_nearest_line_idx][0].coords, center_xy)
        self.left_bound = self.sample_forward_by_distance(self.lane_info[self.current_nearest_line_idx][1].coords, center_xy)
        self.right_bound = self.sample_forward_by_distance(self.lane_info[self.current_nearest_line_idx][2].coords, center_xy)
        self.stop_line_info = self._get_upcoming_stop_line(global_centerline, center_xy, rotate_mat, self.crs_tree, list(self.crs_info.values()))
        if self.stop_line_info is not None:
            xl = round(self.stop_line_info['x_left'], self.accuracy)
            yl = round(self.stop_line_info['y_left'], self.accuracy)
            xr = round(self.stop_line_info['x_right'], self.accuracy)
            yr = round(self.stop_line_info['y_right'], self.accuracy)
            dist_formatted = round(self.stop_line_info['distance'], self.accuracy)
            input_str += f'- Upcoming Stop Line: Line segment from [{xl}, {yl}] to [{xr}, {yr}], distance: {dist_formatted}m.\n'
        else:
            input_str += f'- Upcoming Stop Line: None\n'
        global_centerline[..., :2] = np.matmul(global_centerline[..., :2] - center_xy, rotate_mat)
        self.left_bound[..., :2] = np.matmul(self.left_bound[..., :2] - center_xy, rotate_mat)
        self.right_bound[..., :2] = np.matmul(self.right_bound[..., :2] - center_xy, rotate_mat)
        self.current_lane_centerline = self.round_2d_list(global_centerline)
        input_str += f'- Current Lane Centerline: {str(self.current_lane_centerline)}\n'
        nearby_lane_boundaries = [self.left_bound, self.right_bound]
        input_str += '- Nearby Lane Boundaries:\n'
        for boundary in nearby_lane_boundaries:
            input_str += str(self.round_2d_list(boundary)) + '\n'
        return input_str

    def get_output_iter(self, idx):
        with self._open_annotation(self._log_file[idx], 'rt', encoding='utf-8') as gz_file:
            anno = json.load(gz_file)
        center_xy = (anno['bounding_boxes'][0]['location'][0], -anno['bounding_boxes'][0]['location'][1])
        center_angle = -math.radians(anno['bounding_boxes'][0]['rotation'][2])
        center_xy = np.array(center_xy)
        rotate_mat = np.array([[np.cos(center_angle), -np.sin(center_angle)], [np.sin(center_angle), np.cos(center_angle)]], dtype=np.float32)
        output_str = ''
        last_pt = self.trajectory[-1]
        last_pt = np.array(last_pt)
        last_pt[:2] = np.matmul(last_pt[:2] - center_xy, rotate_mat)
        last_pt[2] -= center_angle
        last_pt = self.round_list(last_pt)
        cnt = 1
        step = int(self.future_sample_interval / self.raw_sample_interval)
        trajectory = []
        valid_len = 0
        for _ in range(self.future_pose_num):
            index = idx + step * cnt
            if index >= len(self.trajectory):
                trajectory.append(last_pt)
                cnt += 1
                continue
            future_pt = self.trajectory[index]
            future_pt = np.array(future_pt)
            future_pt[..., :2] = np.matmul(future_pt[..., :2] - center_xy, rotate_mat)
            future_pt[..., 2] -= center_angle
            trajectory.append(self.round_list(future_pt))
            valid_len = cnt
            cnt += 1
        caution_threshold = 3
        immediate_attention_threshold = 1.5
        dic = anno['bounding_boxes'][0]
        ego_vertice = []
        order = [0, 2, 6, 4]
        for i in order:
            ego_vertice.append((dic['world_cord'][i][0], -dic['world_cord'][i][1]))
        ego_vertice = np.array(ego_vertice)
        ego_velocity = anno['speed']
        ego_vertice[..., :2] = np.matmul(ego_vertice[..., :2] - center_xy, rotate_mat)
        agents_poses, agents_corners, agents_categories = self.get_agent_features2(idx)
        agents_poses = np.array(agents_poses)
        agents_corners = np.array(agents_corners)
        if agents_poses.shape[0] != 0:
            agents_poses[..., :2] = np.matmul(agents_poses[..., :2] - center_xy, rotate_mat)
            agents_corners[..., :2] = np.matmul(agents_corners[..., :2] - center_xy, rotate_mat)
            agents_poses[..., 2] -= center_angle
        current_ego_lst, current_nearly_lst = self.get_nearly_zone_agents_dir(ego_vertice, agents_poses, agents_corners, agents_categories, caution_threshold)
        output_str += 'Thoughts:\n'
        output_str += f'1.Preliminary Action: Follow Current Lane Centerline {self.current_lane_centerline}, {str(self.lane_to_action(self.current_lane_centerline))}.\n'
        output_str += f'2.Collisions Considerations:\n'
        output_str += f'ego-vehicle at {str(self.round_list(current_ego_lst[0:2]))}, '
        output_str += f'Shape is {str(self.round_2d_list(current_ego_lst[-1]))}.\n'
        output_str += f'- Current near ego-vehicle:\n'
        if len(current_nearly_lst) == 0:
            output_str += 'No object poses a potential hazard, safe.\n'
        else:
            for nearly_dir in current_nearly_lst:
                for key, value in nearly_dir.items():
                    object_local_x, object_local_y, object_id, object_r, points = value
                    left_right_threshold = 1.5
                    left, right = (False, False)
                    if object_local_y > left_right_threshold:
                        left = True
                    elif object_local_y < -left_right_threshold:
                        right = True
                    else:
                        pass
                    if object_r < immediate_attention_threshold:
                        output_str += f'!!! {key} [{object_id}] at {str(self.round_list(value[0:2]))}, '
                        if left:
                            output_str += f'located on the left.'
                        elif right:
                            output_str += f'located on the right.'
                        else:
                            output_str += f'located in front.'
                        output_str += f' Its {self.get_point_orientation_description(points[1], value[0:2])} near {self.get_point_orientation_description(points[0])} of ego-vehicle at a distance of {round(object_r, self.accuracy)}m.'
                        output_str += f' Immediate action required for {self.get_point_orientation_description(points[0])} in critical state!\n'
                    else:
                        output_str += f'! {key} [{object_id}] at {str(self.round_list(value[0:2]))}, '
                        if left:
                            output_str += f'located on the left.'
                        elif right:
                            output_str += f'located on the right.'
                        else:
                            output_str += f'located in front.'
                        output_str += f' Its {self.get_point_orientation_description(points[1], value[0:2])} near {self.get_point_orientation_description(points[0])} of ego-vehicle at a distance of {round(object_r, self.accuracy)}m.'
                        output_str += f' Vigilance needed on {self.get_point_orientation_description(points[0])}.\n'
        traffic_status = self.traffic_status
        output_str += '3.Transportation Considerations:\n'
        if traffic_status == TrafficLightStatusType.GREEN:
            output_str += '- Traffic Light: Green. Continue with caution.\n'
        elif traffic_status == TrafficLightStatusType.YELLOW:
            output_str += '- Traffic Light: Yellow. Reduce speed and prepare to halt.\n'
        elif traffic_status == TrafficLightStatusType.RED:
            output_str += '- Traffic Light: Red. Come to a complete stop at the stop line.\n'
        else:
            output_str += '- Traffic Light: Unknown. Proceed with caution and adhere to prevailing traffic rules.\n'
        speed_now = round(ego_velocity, self.accuracy)
        speed_limit = round(self.sp_limit, self.accuracy)
        if speed_limit <= 0.1:
            output_str += f'- Speed Limit: The current roadway has no speed limit requirements.\n'
        elif speed_now > speed_limit:
            exceed_amount = speed_now - speed_limit
            output_str += f'- Speed Limit: Exceeded: Current speed of {speed_now} m/s surpasses the speed limit of {speed_limit} m/s by {exceed_amount} m/s. Deceleration required to comply with regulations.\n'
        else:
            speed_limit_threshold = 0.5
            speed_difference = speed_limit - speed_now
            if speed_difference < speed_limit_threshold:
                output_str += f'- Speed Limit: Alert: Current speed at {speed_now} m/s is just {speed_difference} m/s under the speed limit of {speed_limit} m/s. No further acceleration allowed.\n'
            else:
                output_str += f'- Speed Limit: Safe: Currently traveling at {speed_now} m/s, which is within the speed limit of {speed_limit} m/s. Continue monitoring speed and proceed with caution.\n'
        if self.stop_line_info is not None:
            dist_to_stop = round(self.stop_line_info['distance'], self.accuracy)
            output_str += f'- Stop Line: Regulatory stop line detected ahead at {dist_to_stop}m. You must decelerate and briefly stop before this line before proceeding.\n'
        else:
            output_str += '- Stop Line: No upcoming regulatory stop line detected. Follow the planned trajectory normally.\n'
        left_line_points = self.left_bound
        right_line_points = self.right_bound
        left_contact = False
        right_contact = False
        lateral_threshold = 0.1
        for ego_pt in ego_vertice:
            ego_x, ego_y = ego_pt
            left_closest_idx = np.argmin(np.abs(left_line_points[:, 0] - ego_x))
            target_left_y = left_line_points[left_closest_idx, 1]
            if ego_y > target_left_y - lateral_threshold:
                left_contact = True
            right_closest_idx = np.argmin(np.abs(right_line_points[:, 0] - ego_x))
            target_right_y = right_line_points[right_closest_idx, 1]
            if ego_y < target_right_y + lateral_threshold:
                right_contact = True
        if left_contact:
            output_str += '- Borderline: Detected proximity or contact with the left boundary line.'
            output_str += 'Initiate corrective steering to the right, unless a lane change maneuver is currently underway.\n'
        elif right_contact:
            output_str += '- Borderline: Detected proximity or contact with the right boundary line.'
            output_str += 'Initiate corrective steering to the left, unless a lane change maneuver is currently underway.\n'
        else:
            output_str += '- Borderline: No proximity or contact detected with the left and right boundary line. Maintain current trajectory.\n'
        output_str += f'4.Final Action: {self.traj_to_action(trajectory)}.\n'
        output_str += '\n'
        traj_header = 'Trajectory:\n'
        output_str += traj_header
        traj_text_start = len(output_str)
        output_str += str(trajectory)
        output_str += '\n'
        if valid_len == self.future_pose_num:
            traj_pad_start_char = -1
        elif valid_len == 0:
            traj_pad_start_char = traj_text_start
        else:
            valid_prefix = '[' + ', '.join((str(p) for p in trajectory[:valid_len]))
            traj_pad_start_char = traj_text_start + len(valid_prefix) + 2
        return (output_str, traj_pad_start_char)

    def get_nearly_zone_agents_dir(self, ego_rect, agents_poses, agents_corners, agents_categories, threshold):
        ego_current_info = [0.0, 0.0, ego_rect]
        nearly_lst = []
        agents_num = len(agents_poses)
        ego_rect = np.array(ego_rect, dtype=np.float32)
        for i in range(agents_num):
            agents_xm, agents_ym, agents_heading = agents_poses[i]
            if abs(agents_xm) > 100000.0 or abs(agents_ym) > 100000.0:
                continue
            agent_box = np.array(agents_corners[i], dtype=np.float32)
            diff = ego_rect[:, np.newaxis, :] - agent_box[np.newaxis, :, :]
            dist_matrix = np.sqrt((diff ** 2).sum(axis=2))
            min_dis = dist_matrix.min()
            if min_dis < threshold:
                ego_idx, agent_idx = np.unravel_index(dist_matrix.argmin(), dist_matrix.shape)
                closest_point = [ego_rect[ego_idx], agent_box[agent_idx]]
                category = agents_categories[i]
                nearly_dir = {}
                nearly_dir[category] = [agents_xm, agents_ym, i, min_dis, closest_point]
                nearly_lst.append(nearly_dir)
        return (ego_current_info, nearly_lst)
