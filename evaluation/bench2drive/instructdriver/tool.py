import torch
import warnings
from typing import Any, Dict, List, Tuple, Set, Union
import logging
import pickle
import math
import os
import ast
import matplotlib.pyplot as plt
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
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

class QwenGenerator:
    """
    包装 HuggingFace Qwen2 + LoRA 模型，对外暴露与原 MetaModel 兼容的 .generate() 接口。
    ins_agent.py 中调用的 self.model.generate([_prompt], image, ...) 通过此包装类转发到
    HuggingFace 标准 generate()，确保接口不变。
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def eval(self):
        self.model.eval()
        return self

    def generate(self, prompts, image, max_gen_len, temperature, top_p):
        """
        prompts 支持两种格式:
          1. List[List[Dict]] — chat messages 格式，会通过 apply_chat_template 转换
             [[{"role": "system", "content": ""}, {"role": "user", "content": "..."}]]
          2. List[str] — 裸字符串，直接 tokenize（向后兼容）

        参数:
            prompts: 如上
            image: 始终为 None（纯文本推理）
            max_gen_len: int — 最大生成 token 数
            temperature: float — 温度参数，0.0 表示贪心解码
            top_p: float — 核采样阈值

        返回:
            List[str] — 每条 prompt 对应的生成文本
        """
        if isinstance(prompts[0], list):
            formatted = [self.tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in prompts]
        else:
            formatted = prompts
        inputs = self.tokenizer(formatted, return_tensors='pt', padding=True, truncation=True, max_length=8192).to(self.model.device)
        gen_kwargs = {'max_new_tokens': max_gen_len, 'pad_token_id': self.tokenizer.eos_token_id, 'eos_token_id': self.tokenizer.eos_token_id}
        if temperature == 0.0:
            gen_kwargs['do_sample'] = False
        else:
            gen_kwargs['do_sample'] = True
            gen_kwargs['temperature'] = temperature
            gen_kwargs['top_p'] = top_p
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        output_ids = output_ids[:, inputs.input_ids.shape[1]:]
        results = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        return [r.strip() for r in results]

def load_llm_and_args():
    """
    加载 Qwen2.5-1.5B 基座模型 + LoRA adapter，包装为 QwenGenerator 返回。
    保持与原有 load_llm_and_args() 相同的函数签名，ins_agent.py 无需修改。
    """
    base_model_path = os.environ['B2D_INSTRUCT_BASE_MODEL']
    lora_adapter_path = os.environ['B2D_INSTRUCT_ADAPTER']
    pass
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=torch.bfloat16, device_map='cuda', trust_remote_code=True)
    pass
    model = PeftModel.from_pretrained(base_model, lora_adapter_path)
    model = model.merge_and_unload()
    pass
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = model.bfloat16().cuda()
    model.eval()
    pass
    return QwenGenerator(model, tokenizer)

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

def get_static(radius=30.0):
    max_static = 5
    hero_vehicle = CarlaDataProvider.get_hero_actor()
    ego_loc = hero_vehicle.get_location()
    radius_sq = radius ** 2
    static_category = []
    static_shapes = []
    static_poses = []
    for actor in CarlaDataProvider.get_all_actors():
        if actor.id == hero_vehicle.id or 'static.prop' not in actor.type_id:
            continue
        loc = actor.get_location()
        dx = loc.x - ego_loc.x
        dy = loc.y - ego_loc.y
        if dx ** 2 + dy ** 2 > radius_sq:
            continue
        type_id = actor.type_id.lower()
        if 'barrier' in type_id:
            static_category.append('Barrier')
        elif 'cone' in type_id:
            static_category.append('Cone')
        else:
            static_category.append('Obstacle')
        transform = actor.get_transform()
        heading = np.radians(transform.rotation.yaw)
        bb = actor.bounding_box
        world_verts = bb.get_world_vertices(transform)
        order = [0, 2, 6, 4]
        coords_2d = [(world_verts[i].x, -world_verts[i].y) for i in order]
        cr_pose = (loc.x, -loc.y, -heading)
        static_poses.append(cr_pose)
        static_shapes.append(coords_2d)
    return (static_category[:max_static], static_shapes[:max_static], static_poses[:max_static])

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

def sample_forward_points(line_points, target_pos, max_distance=100.0, num_samples=10):
    """
    从 target_pos 在 polyline 上的最近点出发，沿线路向前取最多 max_distance 米，
    然后在该段落上按距离均匀插值出 num_samples 个点。

    参数:
        line_points: (N, 2) 地图车道线坐标（全局坐标系）
        target_pos:  (2,) 自车位置
        max_distance: 向前取的最大距离（米），默认 100m
        num_samples:  均匀采样的点数，默认 10

    返回:
        np.ndarray shape (num_samples, 2)，均匀采样后的坐标点
    """
    line_points = np.array(line_points, dtype=np.float64)
    target_pos = np.array(target_pos, dtype=np.float64)
    dist_squares = ((line_points - target_pos) ** 2).sum(axis=1)
    closest_idx = np.argmin(dist_squares)
    forward = line_points[closest_idx:]
    if len(forward) < 2:
        if len(forward) == 1:
            return np.tile(forward, (num_samples, 1))
        return np.zeros((num_samples, 2))
    segment_dists = np.linalg.norm(np.diff(forward, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_dists)])
    mask = cumulative <= max_distance
    forward = forward[mask]
    cumulative = cumulative[mask]
    if len(forward) < 2:
        return np.tile(forward[0:1], (num_samples, 1))
    total_len = cumulative[-1]
    target_dists = np.linspace(0.0, total_len, num_samples)
    sampled_x = np.interp(target_dists, cumulative, forward[:, 0])
    sampled_y = np.interp(target_dists, cumulative, forward[:, 1])
    return np.stack([sampled_x, sampled_y], axis=1).astype(np.float32)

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

def round_list(lst):
    return [round(data, 2) for data in lst]

def round_2d_list(lsts):
    return [round_list(lst) for lst in lsts]

def round_vertices(vertices):
    return [round_list(point) for point in vertices]

def _get_upcoming_stop_line(global_centerline, center_xy, rotate_mat, stop_tree, stop_polygons):
    """
        参数:
        - global_centerline (np.ndarray): 未转坐标系前的全局前方车道中心线采样点
        - center_xy (np.ndarray): 全局自车中心坐标 [x, y]
        - rotate_mat (np.ndarray): 全局到自车局部坐标系的旋转矩阵
        - stop_tree (STRtree): 外部创建好的停止区域 R-Tree 空间索引对象
        - stop_polygons (list): 与 stop_tree 索引严格对应的 Shapely Polygon 列表

        返回:
        - dict 或 None: 成功找到则返回局部坐标系下的线段特征字典，否则返回 None
        """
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

def format_prompt(format_dict: Dict, sys_name='alpaca'):
    if sys_name == 'alpaca':
        prompt_dict = {'prompt_input': 'Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:', 'prompt_no_input': 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:'}
        if 'input' not in format_dict or format_dict['input'] is None or format_dict['input'] == '' or format_dict['input'].isspace():
            return prompt_dict['prompt_no_input'].format_map(format_dict)
        else:
            return prompt_dict['prompt_input'].format_map(format_dict)
    elif sys_name == 'None':
        return '{instruction}'.format_map(format_dict)
    else:
        raise ValueError(sys_name)

def output2traj(output_str):
    match_str = 'Trajectory:'
    return output_str[output_str.rfind(match_str) + len(match_str):]

def parse_string_to_list(output_str):
    """
    将大模型生成的字符串转换为 Python 二维列表 [[x1, y1], [x2, y2], ...]
    """
    try:
        output_str = output_str.strip()
        if output_str.startswith('[') and output_str.endswith(']'):
            return json.loads(output_str)
        if ',' in output_str:
            parsed = ast.literal_eval(f'[{output_str}]')
            return [list(pt) for pt in parsed]
    except Exception as e:
        return [[0.0, 0.0]]
    return [[0.0, 0.0]]
