import torch
import warnings
import joblib
from typing import Any, Dict, List, Tuple, Set
import logging
import pickle
import math
import os
import matplotlib.pyplot as plt
from os.path import join
import gzip, json, pickle
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon, LineString, MultiLineString, Point, MultiPoint, box
from srunner.scenariomanager.carla_data_provider import *
from shapely.ops import snap, linemerge
from shapely.strtree import STRtree
import cv2 as cv
import carla
from src.features.pluto_feature import PlutoFeature
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusData, TrafficLightStatusType
from scipy import ndimage
import numpy as np
import carla
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
_width = 300
_pixels_per_meter = 5.0
_pixels_ev_to_bottom = 120

def _world_to_pixel(location, _world_offset, projective=False):
    """Converts the world coordinates to pixel coordinates"""
    x = _pixels_per_meter * (location[0] - _world_offset[0])
    y = _pixels_per_meter * (location[1] - _world_offset[1])
    if projective:
        p = np.array([x, y, 1], dtype=np.float32)
    else:
        p = np.array([x, y], dtype=np.float32)
    return p

def _get_warp_transform(ev_loc, ev_rot, _world_offset):
    ev_loc_in_px = _world_to_pixel(ev_loc, _world_offset)
    yaw = np.deg2rad(ev_rot)
    forward_vec = np.array([np.cos(yaw), np.sin(yaw)])
    right_vec = np.array([np.cos(yaw + 0.5 * np.pi), np.sin(yaw + 0.5 * np.pi)])
    bottom_left = ev_loc_in_px - _pixels_ev_to_bottom * forward_vec - 0.5 * _width * right_vec
    top_left = ev_loc_in_px + (_width - _pixels_ev_to_bottom) * forward_vec - 0.5 * _width * right_vec
    top_right = ev_loc_in_px + (_width - _pixels_ev_to_bottom) * forward_vec + 0.5 * _width * right_vec
    src_pts = np.stack((bottom_left, top_left, top_right), axis=0).astype(np.float32)
    dst_pts = np.array([[0, _width - 1], [0, 0], [_width - 1, 0]], dtype=np.float32)
    return cv.getAffineTransform(src_pts, dst_pts)

def check_map_size(map):
    height, width = map.shape[:2]
    if height > 32767 or width > 32767:
        return True
    else:
        return False

def prune_map(ev_loc, ev_rot, ori_map, _world_offset, projective=False):
    height, width = ori_map.shape[:2]
    center = _world_to_pixel(ev_loc, _world_offset)
    left = int(max(0, center[0] - _width))
    right = int(min(width, center[0] + _width))
    bottom = int(max(0, center[1] - _width))
    top = int(min(height, center[1] + _width))
    if projective:
        map = ori_map[bottom:top, left:right, :]
        new_center = np.array([_width, _width, 1])
    else:
        map = ori_map[bottom:top, left:right]
        new_center = np.array([_width, _width])
    yaw = np.deg2rad(ev_rot)
    forward_vec = np.array([np.cos(yaw), np.sin(yaw)])
    right_vec = np.array([np.cos(yaw + 0.5 * np.pi), np.sin(yaw + 0.5 * np.pi)])
    bottom_left = new_center - _pixels_ev_to_bottom * forward_vec - 0.5 * _width * right_vec
    top_left = new_center + (_width - _pixels_ev_to_bottom) * forward_vec - 0.5 * _width * right_vec
    top_right = new_center + (_width - _pixels_ev_to_bottom) * forward_vec + 0.5 * _width * right_vec
    src_pts = np.stack((bottom_left, top_left, top_right), axis=0).astype(np.float32)
    dst_pts = np.array([[0, _width - 1], [0, 0], [_width - 1, 0]], dtype=np.float32)
    M = cv.getAffineTransform(src_pts, dst_pts)
    return (map, M)

def add_door_line(location, yaw_deg, extent):
    """
    计算车辆左上角和正左侧一个车宽的点。

    参数:
    location: (x, y) 车辆中心世界坐标
    yaw_deg:  float, 车辆偏航角（角度制）
    extent:   (ex, ey) 车辆半长和半宽 (CARLA 中 extent.x 是半长, extent.y 是半宽)

    返回:
    top_left: np.array([x, y])
    left_pt:  np.array([x, y])
    """
    yaw_rad = np.deg2rad(yaw_deg)
    forward_vec = np.array([np.cos(yaw_rad), np.sin(yaw_rad)])
    left_vec = np.array([np.sin(yaw_rad), -np.cos(yaw_rad)])
    half_length = extent[0]
    half_width = extent[1]
    full_width = 2 * half_width
    top_left = location + half_length * forward_vec + half_width * left_vec
    left_pt = location + full_width * left_vec
    return (top_left, left_pt)

def get_stopline_from_trigger_volume(center_loc, yaw_deg, extent):
    """
    通过红绿灯触发区域的参数，提取其靠路口侧的“停止线”段。

    参数:
    center_loc: [x, y] 全局坐标中心
    yaw_deg:    float, CARLA 中的 rotation.yaw
    extent:     [ex, ey] 触发区域的半长(x)和半宽(y)

    返回:
    shapely.geometry.LineString: 表示停止线的线段
    """
    cx, cy = center_loc
    ex, ey = extent
    yaw_rad = np.deg2rad(yaw_deg)
    forward_vec = np.array([-np.sin(yaw_rad), np.cos(yaw_rad)])
    right_vec = np.array([np.cos(yaw_rad), np.sin(yaw_rad)])
    left_vec = -right_vec
    pt_left_front = np.array([cx, cy]) - ey * forward_vec + ex * left_vec
    pt_right_front = np.array([cx, cy]) - ey * forward_vec + ex * right_vec
    pass
    pass
    pass
    return (pt_left_front, pt_right_front)

def _get_mask_from_door_vtx(door_lines, M_warp, _world_offset):
    mask = np.zeros([_width, _width], dtype=np.uint8)
    if not door_lines:
        return mask.astype(np.bool_)
    lines_to_plot = []
    to_pix = lambda location_pair: cv.transform(np.array([[_world_to_pixel(location_pair[0], _world_offset)], [_world_to_pixel(location_pair[1], _world_offset)]]), M_warp)
    for pair in door_lines:
        lines_to_plot.append(to_pix(pair))
    for pair in lines_to_plot:
        cv.polylines(mask, [np.round(pair).astype(np.int32)], False, 1, thickness=2)
    return mask.astype(np.bool_)

def _get_mask_from_actor_list(actor_list, M_warp, _world_offset):
    mask = np.zeros([_width, _width], dtype=np.uint8)
    if not actor_list:
        return mask.astype(np.bool_)
    for corners in actor_list:
        corners_in_pixel = np.array([[_world_to_pixel(corner, _world_offset)] for corner in corners])
        corners_warped = cv.transform(corners_in_pixel, M_warp)
        cv.fillConvexPoly(mask, np.round(corners_warped).astype(np.int32), 1)
    return mask.astype(np.bool_)

def _get_mask_from_stopline_vtx(stopline_vtx, M_warp, _world_offset):
    mask = np.zeros([_width, _width], dtype=np.uint8)
    if not stopline_vtx:
        return mask.astype(np.bool_)
    for sp_locs in stopline_vtx:
        stopline_in_pixel = np.array([[_world_to_pixel(x, _world_offset)] for x in sp_locs])
        stopline_warped = cv.transform(stopline_in_pixel, M_warp).astype(np.int32)
        cv.line(mask, tuple(stopline_warped[0, 0]), tuple(stopline_warped[1, 0]), color=1, thickness=6)
    return mask.astype(np.bool_)

def _get_history_masks(M_warp, _history_queue, _world_offset, num_history_frames=5):
    max_qsize = _history_queue.maxlen
    actual_qsize = len(_history_queue)
    padding_count = max_qsize - actual_qsize
    emergency_vehicle_masks = []
    vehicle_masks = []
    door_line_masks = []
    obstacle_masks = []
    walker_masks = []
    tl_green_masks = []
    tl_yellow_masks = []
    tl_red_masks = []
    stop_masks = []
    if padding_count > 0:
        zero_mask = np.zeros([_width, _width], dtype=np.bool_)
        for _ in range(padding_count):
            emergency_vehicle_masks.append(zero_mask)
            vehicle_masks.append(zero_mask)
            door_line_masks.append(zero_mask)
            obstacle_masks.append(zero_mask)
            walker_masks.append(zero_mask)
            tl_green_masks.append(zero_mask)
            tl_yellow_masks.append(zero_mask)
            tl_red_masks.append(zero_mask)
            stop_masks.append(zero_mask)
    for idx in range(actual_qsize):
        emergency_vehicles, vehicles, door_lines, obstacles, walkers, tl_green, tl_yellow, tl_red, stops = _history_queue[idx]
        emergency_vehicle_masks.append(_get_mask_from_actor_list(emergency_vehicles, M_warp, _world_offset))
        vehicle_masks.append(_get_mask_from_actor_list(vehicles, M_warp, _world_offset))
        door_line_masks.append(_get_mask_from_door_vtx(door_lines, M_warp, _world_offset))
        obstacle_masks.append(_get_mask_from_actor_list(obstacles, M_warp, _world_offset))
        walker_masks.append(_get_mask_from_actor_list(walkers, M_warp, _world_offset))
        tl_green_masks.append(_get_mask_from_stopline_vtx(tl_green, M_warp, _world_offset))
        tl_yellow_masks.append(_get_mask_from_stopline_vtx(tl_yellow, M_warp, _world_offset))
        tl_red_masks.append(_get_mask_from_stopline_vtx(tl_red, M_warp, _world_offset))
        stop_masks.append(_get_mask_from_actor_list(stops, M_warp, _world_offset))
    total_frames = len(emergency_vehicle_masks)
    if num_history_frames < total_frames:
        past_indices = np.linspace(0, total_frames - 2, num_history_frames - 1, dtype=int)
        sampled_indices = list(past_indices) + [total_frames - 1]
    else:
        sampled_indices = list(range(total_frames))

    def _sample_list(lst):
        return [lst[i] for i in sampled_indices]
    emergency_vehicle_masks = _sample_list(emergency_vehicle_masks)
    vehicle_masks = _sample_list(vehicle_masks)
    door_line_masks = _sample_list(door_line_masks)
    obstacle_masks = _sample_list(obstacle_masks)
    walker_masks = _sample_list(walker_masks)
    tl_green_masks = _sample_list(tl_green_masks)
    tl_yellow_masks = _sample_list(tl_yellow_masks)
    tl_red_masks = _sample_list(tl_red_masks)
    stop_masks = _sample_list(stop_masks)
    return (emergency_vehicle_masks, vehicle_masks, door_line_masks, obstacle_masks, walker_masks, tl_green_masks, tl_yellow_masks, tl_red_masks, stop_masks)
