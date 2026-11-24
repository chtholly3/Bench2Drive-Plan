# Original map flattening and speed-limit lookup, with selectable legacy repairs.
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
class MapRecipe:

    def _init_speed_limit_lookup(self, map_id) -> None:
        map_name = map_id
        candidates = []
        configured_path = str(self.speed_limits_file_path).strip() if self.speed_limits_file_path else ''
        if not configured_path:
            logger.warning('speed_limits_file_path is empty, skip speed-limit lookup.')
            return
        configured = Path(configured_path)
        if configured.is_file():
            candidates.append(configured)
        else:
            candidates.append(configured / f'{map_name}_speed_limits.npy')
        speed_file = None
        for candidate in candidates:
            if candidate.exists():
                speed_file = candidate
                break
        if speed_file is None:
            logger.warning(f'Speed-limit file not found for {map_name}. Candidates: {candidates}')
            return
        try:
            map_data = np.load(str(speed_file), allow_pickle=True).item()
            locations = np.asarray(map_data.get('locations'), dtype=np.float32)
            speed_limits = np.asarray(map_data.get('speed_limits'), dtype=np.float32)
            if locations.ndim != 2 or locations.shape[0] == 0:
                logger.warning(f'Invalid speed-limit locations in {speed_file}')
                return
            if speed_limits.shape[0] != locations.shape[0]:
                logger.warning(f'Speed-limit length mismatch in {speed_file}')
                return
            locations_rh = locations[:, :2].copy()
            locations_rh[:, 1] = -locations_rh[:, 1]
            self.speed_limit_tree = cKDTree(locations_rh)
            self.speed_limit_values = speed_limits / 3.6
            logger.info(f'Loaded speed-limit map: {speed_file}')
        except Exception as e:
            logger.warning(f'Failed to load speed-limit map {speed_file}: {e}')

    def _lookup_lane_speed_limit(self, lane_centerline_world_rh: np.ndarray) -> Tuple[float, bool]:
        if self.speed_limit_tree is None or self.speed_limit_values is None:
            return (0.0, False)
        if lane_centerline_world_rh.ndim != 2 or lane_centerline_world_rh.shape[0] == 0:
            return (0.0, False)
        distances, indices = self.speed_limit_tree.query(lane_centerline_world_rh, k=1)
        distances = np.asarray(distances)
        indices = np.asarray(indices)
        valid = distances <= self.speed_limit_max_dist
        if not np.any(valid):
            return (0.0, False)
        values = self.speed_limit_values[indices[valid]]
        return (float(np.median(values)), True)

    def process_map_logic(self, map_id):
        self._init_speed_limit_lookup(map_id.split('_')[0])
        with np.load(self.map_file_path, allow_pickle=True) as data:
            arr_data = data['arr']
            for item in arr_data:
                # Repair the legacy Town15 road-144 split and its 1 -> 2 -> 3 lane connection.
                if self.legacy_repairs and map_id == 'Town15' and item[0] == 144 and 3 not in item[1]:
                    item[1][3], item[1][1] = item[1][1][:8], item[1][1][8:15]
                    for lane, successor in [(1, (144, 2)), (2, (144, 3)), (3, (684, 1))]:
                        for segment in item[1][lane]:segment['Topology'] = [successor]
                for lane_id, volume in item[1].items():
                    road_id = item[0]
                    if lane_id != 'Trigger_Volumes':
                        points_c = []
                        points_b = []
                        self.next_lane[item[0], lane_id] = []
                        for single_lane in volume:
                            points = []
                            for point in single_lane['Points']:
                                points.append((point[0][0], -point[0][1]))
                            sc = len(points) // 500
                            if sc > 1:
                                last_point = points[-1]
                                points = points[::sc]
                                if points[-1] != last_point:
                                    points.append(last_point)
                            if single_lane['Type'] == 'Center':
                                points_c.append(points)
                            else:
                                points_b.append(points)
                            if 'Topology' in single_lane:
                                for nxt_id in single_lane['Topology']:
                                    if nxt_id != (item[0], lane_id) and nxt_id not in self.next_lane[item[0], lane_id]:
                                        self.next_lane[item[0], lane_id].append(nxt_id)
                        points_c = self.filter_segments(points_c)
                        if len(points_c) == 0:
                            continue
                        center_ls = merge_segments_by_shortest_distance(points_c)
                        classfi = classify_multiple_boundary_segments(center_ls, points_b)
                        points_l = []
                        points_r = []
                        for points, label in zip(points_b, classfi):
                            if label == 'Left':
                                points_l.append(points)
                            elif label == 'Right':
                                points_r.append(points)
                        points_l = self.filter_segments(points_l)
                        points_r = self.filter_segments(points_r)
                        if len(points_l) == 0:
                            print('l', item[0], lane_id, len(points_l), len(points_r), len(points_b))
                        if len(points_r) == 0:
                            print('r', item[0], lane_id, len(points_r))
                        centerline_rh = interpolate_polyline(np.asarray(center_ls.coords), 20)
                        self.speed_limit[road_id, lane_id], self.has_speed_limit[road_id, lane_id] = self._lookup_lane_speed_limit(centerline_rh)
                        lbound_ls = merge_segments_by_shortest_distance(points_l)
                        rbound_ls = merge_segments_by_shortest_distance(points_r)
                        lbound_ls, rbound_ls = align_laneline_order(lbound_ls, rbound_ls)
                        self.lane_info[road_id, lane_id] = [center_ls, lbound_ls, rbound_ls]
                    else:
                        for sec_id, single_lane in enumerate(volume):
                            if single_lane['Type'] != 'TrafficLight':
                                crs_points = [(point[0], -point[1]) for point in single_lane['Points']]
                                self.crs_info[road_id, lane_id, sec_id] = Polygon(crs_points)
