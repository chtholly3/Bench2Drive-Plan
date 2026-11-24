import os
import json
import datetime
import h5py
import tool
import pathlib
import time
import cv2
import cv2 as cv
import shapely
from shapely.geometry import Polygon, MultiPolygon, LineString, MultiLineString, Point, MultiPoint, box
from shapely.ops import snap, linemerge
from shapely.strtree import STRtree
from srunner.scenariomanager.carla_data_provider import *
from collections import deque
import math
from collections import OrderedDict
import torch
import carla
from scipy.interpolate import splprep, splev
from config import GlobalConfig
import numpy as np
from PIL import Image
from torchvision import transforms as T
from privileged_route_planner import PrivilegedRoutePlanner
from pid_controller import PIDController
from planner import RoutePlanner
from leaderboard.autoagents import autonomous_agent
from pyquaternion import Quaternion
from scipy.optimize import fsolve
from hydra.utils import instantiate
from nuplan.planning.training.preprocessing.features.raster import Raster
from omegaconf import OmegaConf
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusData, TrafficLightStatusType
IS_BENCH2DRIVE = os.environ.get('IS_BENCH2DRIVE', None)

def get_entry_point():
    return 'RasterAgent'

class RasterAgent(autonomous_agent.AutonomousAgent):

    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        self.steer_step = 0
        self.last_moving_status = 0
        self.last_moving_step = -1
        self.last_steers = deque()
        self.pidcontroller = PIDController()
        self._width = 300
        self._pixels_per_meter = 5.0
        self._pixels_ev_to_bottom = 120
        self._history_queue = deque(maxlen=21)
        self.config_path = path_to_conf_file.split('+')[0]
        self.ckpt_path = path_to_conf_file.split('+')[1]
        if IS_BENCH2DRIVE:
            self.save_name = path_to_conf_file.split('+')[-1]
        else:
            now = datetime.datetime.now()
            self.save_name = '_'.join(map(lambda x: '%02d' % x, (now.month, now.day, now.hour, now.minute, now.second)))
        self.step = -1
        self.wall_start = time.time()
        self.initialized = False
        cfg = OmegaConf.load(self.config_path)
        self.model = instantiate(cfg)
        checkpoint = torch.load(self.ckpt_path, map_location='cpu')
        state_dict = checkpoint['state_dict']
        new_state_dict = {k.replace('model.', '', 1): v for k, v in state_dict.items()}
        self.model.load_state_dict(new_state_dict, strict=False)
        self.model.cuda()
        self.model.eval()
        self.config = GlobalConfig()
        self.world_map = CarlaDataProvider.get_map()
        map_name = CarlaDataProvider.get_map().name.split('/')[-1]
        pass
        map_filename = f'{map_name}.h5'
        _map_dir = os.environ['B2D_RASTER_MAPS']
        maps_h5_path = os.path.join(_map_dir, map_filename)
        with h5py.File(maps_h5_path, 'r', libver='latest', swmr=True) as hf:
            self._road = np.array(hf['road'], dtype=np.uint8)
            self._lane_marking_all = np.array(hf['lane_marking_all'], dtype=np.uint8)
            self._world_offset = np.array(hf.attrs['world_offset_in_meters'], dtype=np.float32)
        self.takeover = False
        self.stop_time = 0
        self.takeover_time = 0
        self.save_path = None
        self.last_steers = deque()
        self.lat_ref, self.lon_ref = (42.0, 2.0)
        control = carla.VehicleControl()
        control.steer = 0.0
        control.throttle = 0.0
        control.brake = 0.0
        self.prev_control = control
        self.coor2topdown = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 50.0], [0.0, 0.0, 0.0, 1.0]])
        topdown_intrinsics = np.array([[548.993771650447, 0.0, 256.0, 0], [0.0, 548.993771650447, 256.0, 0], [0.0, 0.0, 1.0, 0], [0, 0, 0, 1.0]])
        self.coor2topdown = topdown_intrinsics @ self.coor2topdown

    def _init(self):
        try:
            locx, locy = (self._global_plan_world_coord[0][0].location.x, self._global_plan_world_coord[0][0].location.y)
            lon, lat = (self._global_plan[0][0]['lon'], self._global_plan[0][0]['lat'])
            EARTH_RADIUS_EQUA = 6378137.0

            def equations(vars):
                x, y = vars
                scale = math.cos(x * math.pi / 180.0)
                eq1 = (lon - y) * (math.pi * EARTH_RADIUS_EQUA * scale) / 180.0 - locx
                term_ref = math.log(math.tan((90 + x) * math.pi / 360.0))
                term_curr = math.log(math.tan((90 + lat) * math.pi / 360.0))
                eq2 = (term_ref - term_curr) * EARTH_RADIUS_EQUA + locy
                return [eq1, eq2]
            initial_guess = [lat, lon]
            solution = fsolve(equations, initial_guess)
            self.lat_ref, self.lon_ref = (solution[0], solution[1])
        except Exception as e:
            pass
            self.lat_ref, self.lon_ref = (0, 0)
        self._route_planner = RoutePlanner(self.config.route_planner_min_distance, self.config.route_planner_max_distance)
        self._route_planner.set_route(self.org_dense_route_world_coord)
        self._vehicle = CarlaDataProvider.get_hero_actor()
        self._world = self._vehicle.get_world()
        distance_to_road = self.org_dense_route_world_coord[0][0].location.distance(self._vehicle.get_location())
        starts_with_parking_exit = distance_to_road > 2
        self._waypoint_planner = PrivilegedRoutePlanner(self.config)
        self._waypoint_planner.setup_route(self.org_dense_route_world_coord, self._world, self.world_map, starts_with_parking_exit, self._vehicle.get_location())
        self._waypoint_planner.save()
        self.trajectory = self._waypoint_planner.original_route_points
        self.trajectory = [(float(item[0]), float(item[1])) for item in self.trajectory]
        self.initialized = True
        self.metric_info = {}

    def sensors(self):
        sensors = [{'type': 'sensor.other.imu', 'x': -1.4, 'y': 0.0, 'z': 0.0, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0, 'sensor_tick': 0.05, 'id': 'IMU'}, {'type': 'sensor.other.gnss', 'x': -1.4, 'y': 0.0, 'z': 0.0, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0, 'sensor_tick': 0.01, 'id': 'GPS'}, {'type': 'sensor.speedometer', 'reading_frequency': 20, 'id': 'SPEED'}, {'type': 'sensor.camera.rgb', 'x': 0.0, 'y': 0.0, 'z': 50.0, 'roll': 0.0, 'pitch': -90.0, 'yaw': 0.0, 'width': 512, 'height': 512, 'fov': 5 * 10.0, 'id': 'bev'}]
        return sensors

    def tick(self, input_data):
        self.step += 1
        gps = input_data['GPS'][1][:2]
        vehicle_transform = self._vehicle.get_transform()
        vehicle_velocity = self._vehicle.get_velocity()
        speed = math.sqrt(vehicle_velocity.x ** 2 + vehicle_velocity.y ** 2 + vehicle_velocity.z ** 2)
        speed = np.array(speed)
        compass_deg = vehicle_transform.rotation.yaw
        compass = compass_deg
        acceleration = input_data['IMU'][1][:3]
        angular_velocity = input_data['IMU'][1][3:6]
        bev = cv2.cvtColor(input_data['bev'][1][:, :, :3], cv2.COLOR_BGR2RGB)
        pos = self.gps_to_location(gps)
        position = self._vehicle.get_location()
        if math.isnan(compass) == True:
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)
        result = {'gps': gps, 'pos': position, 'speed': speed, 'compass': compass, 'bev': bev, 'acceleration': acceleration, 'angular_velocity': angular_velocity}
        return result

    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        tick_data = self.tick(input_data)
        ev_loc = (tick_data['pos'].x, tick_data['pos'].y)
        ev_rot = tick_data['compass'] if not np.isnan(tick_data['compass']) else 0
        M_warp = tool._get_warp_transform(ev_loc, ev_rot, self._world_offset)
        if tool.check_map_size(self._road):
            road_map, pruned_M = tool.prune_map(ev_loc, ev_rot, self._road, self._world_offset)
        else:
            road_map = self._road
            pruned_M = M_warp
        road_mask = cv.warpAffine(road_map, pruned_M, (self._width, self._width)).astype(np.bool_)
        if tool.check_map_size(self._lane_marking_all):
            lane_marking_all_map, pruned_M = tool.prune_map(ev_loc, ev_rot, self._lane_marking_all, self._world_offset)
        else:
            lane_marking_all_map = self._lane_marking_all
            pruned_M = M_warp
        lane_mask_all = cv.warpAffine(lane_marking_all_map, pruned_M, (self._width, self._width)).astype(np.bool_)
        near_node, far_node, _, _, next_traffic_light, _, _ = self._waypoint_planner.run_step(np.array([tick_data['pos'].x, tick_data['pos'].y]))
        route_mask = np.zeros([self._width, self._width], dtype=np.uint8)
        cmd_pts = []
        cmd_pts.append(near_node)
        cmd_pts.append(far_node)
        route_in_pixel = np.array([[tool._world_to_pixel(wp[:2], self._world_offset)] for wp in cmd_pts])
        route_warped = cv.transform(route_in_pixel, M_warp)
        for pt in route_warped:
            x, y = (int(round(pt[0][0])), int(round(pt[0][1])))
            cv.circle(route_mask, (x, y), radius=4, color=1, thickness=-1)
        route_mask = route_mask.astype(np.bool_)
        walker_corners = []
        static_corners = []
        emer_corners = []
        vehicle_corners = []
        door_lines = []
        tl_green_lines = []
        tl_yellow_lines = []
        tl_red_lines = []
        stop_corners = []
        hero_corners = None
        hero_vehicle = CarlaDataProvider.get_hero_actor()
        if hero_vehicle is None:
            raise RuntimeError("Critical Error: 'hero' vehicle not found in CarlaDataProvider. Please ensure the ego vehicle is spawned with role_name='hero'.")
        hero_location = CarlaDataProvider.get_location(hero_vehicle)
        if next_traffic_light != None:
            trigger_loc = CarlaDataProvider.get_trafficlight_trigger_location(next_traffic_light)
            trigger_yaw = next_traffic_light.get_transform().rotation.yaw
            trigger_extent = next_traffic_light.trigger_volume.extent
            light_point = (trigger_loc.x, trigger_loc.y)
            lines = tool.get_stopline_from_trigger_volume(light_point, trigger_yaw, (trigger_extent.x, trigger_extent.y))
            if next_traffic_light.state == carla.TrafficLightState.Green:
                tl_green_lines.append(lines)
            if next_traffic_light.state == carla.TrafficLightState.Yellow:
                tl_yellow_lines.append(lines)
            if next_traffic_light.state == carla.TrafficLightState.Red:
                tl_red_lines.append(lines)
        for actor in CarlaDataProvider.get_all_actors():
            try:
                loc = actor.get_location()
            except:
                try:
                    world = CarlaDataProvider.get_world()
                    real_actor = world.get_actor(actor.id)
                    if real_actor is not None:
                        loc = real_actor.get_location()
                except:
                    pass
            if loc:
                dist = hero_location.distance(loc)
                if dist >= 90.0:
                    continue
            bbox = actor.bounding_box
            transform = actor.get_transform()
            location = transform.location
            location_2d = [location.x, location.y]
            yaw = transform.rotation.yaw
            extent = bbox.extent
            extent_2d = [extent.x, extent.y]
            world_vertices = bbox.get_world_vertices(actor.get_transform())
            order = [0, 2, 6, 4]
            corner = []
            type_id = actor.type_id
            id = actor.id
            for ii in order:
                corner.append((world_vertices[ii].x, world_vertices[ii].y))
            if id == hero_vehicle.id:
                hero_corners = corner
            if 'traffic.stop' in type_id:
                stop_corners.append(corner)
                continue
            if 'walker' in type_id:
                walker_corners.append(corner)
            elif 'static.prop' in type_id:
                static_corners.append(corner)
            elif 'vehicle' in type_id:
                if 'ambulance' in type_id or 'firetruck' in type_id:
                    emer_corners.append(corner)
                elif self.current_scenario == 'VehicleOpensDoorTwoWays_1' and (id == 4708 or id == 1746):
                    door_lines.append(tool.add_door_line(location_2d, yaw, extent_2d))
                    vehicle_corners.append(corner)
                else:
                    vehicle_corners.append(corner)
        self._other_vehicle_corners = [c for c in vehicle_corners if c != hero_corners]
        self._ego_xy = ev_loc
        self._ego_theta = math.radians(ev_rot)
        self._history_queue.append((emer_corners, vehicle_corners, door_lines, static_corners, walker_corners, tl_green_lines, tl_yellow_lines, tl_red_lines, stop_corners))
        emergency_vehicle_masks, vehicle_masks, door_line_masks, obstacle_masks, walker_masks, tl_green_masks, tl_yellow_masks, tl_red_masks, stop_masks = tool._get_history_masks(M_warp, self._history_queue, self._world_offset, num_history_frames=5)
        vehicle_masks = [x + y for x, y in zip(vehicle_masks, door_line_masks)]
        c_road = road_mask * 1
        c_route = route_mask * 1
        c_lane = lane_mask_all * 1
        c_emergency_vehicle_history = [m * 1 for m in emergency_vehicle_masks]
        c_vehicle_history = [m * 1 for m in vehicle_masks]
        c_obstacle_history = [m * 1 for m in obstacle_masks]
        c_walker_history = [m * 1 for m in walker_masks]
        c_green_tl_history = [m * 1 for m in tl_green_masks]
        c_red_tl_history = [m * 1 for m in tl_red_masks]
        c_yellow_tl_history = [m * 1 for m in tl_yellow_masks]
        c_red_yellow_tl_history = [x + y for x, y in zip(c_red_tl_history, c_yellow_tl_history)]
        c_stops_history = [m * 1 for m in stop_masks]
        masks = np.stack((c_road, c_route, c_lane, *c_vehicle_history, *c_emergency_vehicle_history, *c_obstacle_history, *c_walker_history, *c_green_tl_history, *c_red_yellow_tl_history, *c_stops_history), axis=2)
        masks_tensor = torch.from_numpy(masks).permute(2, 0, 1).float()
        raster_feature = Raster(data=masks_tensor)
        batch_feature = Raster.collate([raster_feature])
        device = 'cuda'
        batch_feature = batch_feature.to_device(device)
        batch_feature = {'raster': batch_feature}
        out = self.model(batch_feature)
        out = out['trajectory'].data[0][:, :2].detach().cpu().numpy()
        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(out, tick_data['speed'], (0, 0))
        if brake_traj < 0.05:
            brake_traj = 0.0
        if throttle_traj > brake_traj:
            brake_traj = 0.0
        if tick_data['speed'] > 5:
            throttle_traj = 0
        control = carla.VehicleControl()
        self.pid_metadata = metadata_traj
        self.pid_metadata['agent'] = 'only_traj'
        control.steer = np.clip(float(steer_traj), -1, 1)
        control.throttle = np.clip(float(throttle_traj), 0, 0.75)
        control.brake = np.clip(float(brake_traj), 0, 1)
        self.pid_metadata['steer'] = control.steer
        self.pid_metadata['throttle'] = control.throttle
        self.pid_metadata['brake'] = control.brake
        self.pid_metadata['steer_traj'] = float(steer_traj)
        self.pid_metadata['throttle_traj'] = float(throttle_traj)
        self.pid_metadata['brake_traj'] = float(brake_traj)
        self.pid_metadata['plan'] = out.tolist()
        metric_info = self.get_metric_info()
        self.metric_info[self.step] = metric_info
        self.prev_control = control
        return control

    def visualize_masks_overlay(self, road_mask, route_mask):
        """
        将 road_mask 和 route_mask 叠加可视化
        :param road_mask: np.ndarray, 形状为 (H, W), 值通常为 0 或 255 (或 bool)
        :param route_mask: np.ndarray, 形状为 (H, W), 值通常为 0 或 1 (或 bool)
        """
        road = road_mask.astype(np.uint8) * 255 if road_mask.max() <= 1 else road_mask.astype(np.uint8)
        route = route_mask.astype(np.uint8) * 255 if route_mask.max() <= 1 else route_mask.astype(np.uint8)
        h, w = road.shape
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[road > 0] = [100, 100, 100]
        route_color = np.zeros_like(canvas)
        route_color[route > 0] = [0, 0, 255]
        output = cv.addWeighted(canvas, 1.0, route_color, 0.7, 0)
        return output

    def trans2ego(self, query_xy, theta_to_lidar, traj):
        rotation_matrix = np.array([[np.cos(theta_to_lidar), -np.sin(theta_to_lidar)], [np.sin(theta_to_lidar), np.cos(theta_to_lidar)]])
        future_np = []
        for poi in traj:
            poi_np = np.array([poi[0] - query_xy[0], -poi[1] + query_xy[1]])
            local_poi = rotation_matrix @ poi_np
            future_np.append(local_poi)
        return future_np

    def plutotrans(self, center_xy, center_angle, positions):
        rotate_mat = np.array([[np.cos(center_angle), -np.sin(center_angle)], [np.sin(center_angle), np.cos(center_angle)]], dtype=np.float64)
        positions = np.asarray(positions)
        positions = np.matmul(positions - center_xy, rotate_mat)
        return positions

    def draw_vertical_text_box(self, img, text, pos, font_scale, thickness, color=(255, 255, 255)):
        """
        在指定位置绘制竖直的文本框
        pos: (u, v) 圆点的像素坐标
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        pad = 4
        text_img = np.zeros((th + pad, tw + pad, 3), dtype=np.uint8)
        cv2.putText(text_img, text, (pad // 2, th), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        rotated_text = cv2.rotate(text_img, cv2.ROTATE_90_CLOCKWISE)
        rw, rh = (rotated_text.shape[1], rotated_text.shape[0])
        start_u = pos[0] - rw // 2
        start_v = pos[1] + 10
        if start_v + rh > img.shape[0] or start_u < 0 or start_u + rw > img.shape[1]:
            return img
        cv2.rectangle(img, (start_u - 1, start_v - 1), (start_u + rw + 1, start_v + rh + 1), (0, 0, 0), -1)
        mask = rotated_text > 0
        img[start_v:start_v + rh, start_u:start_u + rw][mask] = rotated_text[mask]
        return img

    def draw_agents_info(self, img, positions, query_xy, theta_to_lidar, categories=None, color=(0, 0, 255)):
        """
        categories: 可选的 int 列表，与 positions 一一对应
        """
        pts_np = np.array(positions)
        ego_pts = self.plutotrans(query_xy, theta_to_lidar, pts_np)
        ego_pts = np.asarray(ego_pts)
        pts_4d = np.ones((4, ego_pts.shape[0]))
        pts_4d[0, :] = -ego_pts[:, 1]
        pts_4d[1, :] = ego_pts[:, 0]
        pts_4d[2, :] = 0
        pts_2d = (self.coor2topdown @ pts_4d).T
        u = (pts_2d[:, 0] / pts_2d[:, 2]).astype(np.int32)
        v = (pts_2d[:, 1] / pts_2d[:, 2]).astype(np.int32)
        FONT = cv2.FONT_HERSHEY_SIMPLEX
        CAT_FONT_SCALE = 0.3
        TEXT_THICKNESS = 1
        for i in range(len(u)):
            if 0 <= u[i] < img.shape[1] and 0 <= v[i] < img.shape[0]:
                cv2.circle(img, (u[i], v[i]), 3, color, -1)
                if categories is not None and i < len(categories):
                    cat_text = str(categories[i])
                    cv2.putText(img, cat_text, (u[i] + 3, v[i] + 8), FONT, CAT_FONT_SCALE, color, TEXT_THICKNESS)
        return img

    def draw_self_axes(self, img, length=5.0):
        pts_ego = np.array([[0.0, 0.0], [length, 0.0], [0.0, length]])
        pts_4d = np.ones((4, 3))
        pts_4d[0, :] = -pts_ego[:, 1]
        pts_4d[1, :] = pts_ego[:, 0]
        pts_4d[2, :] = 0
        pts_2d = (self.coor2topdown @ pts_4d).T
        u = (pts_2d[:, 0] / pts_2d[:, 2]).astype(np.int32)
        v = (pts_2d[:, 1] / pts_2d[:, 2]).astype(np.int32)
        origin = (u[0], v[0])
        x_axis = (u[1], v[1])
        y_axis = (u[2], v[2])
        cv2.line(img, origin, x_axis, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(img, origin, y_axis, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img, 'X', x_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        cv2.putText(img, 'Y', y_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        return img

    def draw_vehicle_status(self, img, steer, throttle, brake):
        start_x, start_y = (20, 30)
        line_height = 25
        status_text = [f'Steer:    {steer:.2f}', f'Throttle: {throttle:.2f}', f'Brake:    {brake:.2f}']
        for i, text in enumerate(status_text):
            y = start_y + i * line_height
            cv2.putText(img, text, (start_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    def draw_traj_bev(self, traj, raw_img, canvas_size=(512, 512), thickness=3, is_ego=False, hue_start=120, hue_end=80):
        if is_ego:
            line = np.concatenate([np.zeros((1, 2)), traj], axis=0)
        else:
            line = traj
        img = raw_img.copy()
        pts_4d = np.stack([line[:, 1], line[:, 0], np.zeros(line.shape[0]), np.ones(line.shape[0])])
        pts_2d = (self.coor2topdown @ pts_4d).T
        pts_2d[:, 0] /= pts_2d[:, 2]
        pts_2d[:, 1] /= pts_2d[:, 2]
        mask = (pts_2d[:, 0] > 0) & (pts_2d[:, 0] < canvas_size[1]) & (pts_2d[:, 1] > 0) & (pts_2d[:, 1] < canvas_size[0])
        if not mask.any():
            return img
        pts_2d = pts_2d[mask, 0:2]
        if len(pts_2d) > 1:
            dist = np.linalg.norm(np.diff(pts_2d, axis=0), axis=1)
            keep = np.where(dist > 1e-05)[0]
            pts_2d = np.concatenate([pts_2d[keep], pts_2d[-1:]], axis=0)
        if len(pts_2d) >= 4:
            try:
                tck, u = splprep([pts_2d[:, 0], pts_2d[:, 1]], s=0)
                unew = np.linspace(0, 1, 100)
                smoothed_pts = np.stack(splev(unew, tck)).astype(int).T
            except Exception as e:
                pass
                smoothed_pts = pts_2d.astype(int)
        else:
            smoothed_pts = pts_2d.astype(int)
        num_points = len(smoothed_pts)
        for i in range(num_points - 1):
            hue = hue_start + (hue_end - hue_start) * (i / num_points)
            hsv_color = np.array([[[hue, 255, 255]]], dtype=np.uint8)
            rgb_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2RGB).flatten()
            color = (int(rgb_color[0]), int(rgb_color[1]), int(rgb_color[2]))
            p1 = tuple(smoothed_pts[i])
            p2 = tuple(smoothed_pts[i + 1])
            cv2.line(img, p1, p2, color=color, thickness=thickness)
        return img

    def _ego_xy_to_bev_pixels(self, xy):
        """Project right-handed ego-frame xy points onto the top-down RGB image."""
        xy = np.asarray(xy, dtype=np.float32)
        if xy.ndim != 2 or xy.shape[1] != 2:
            return None
        pts_4d = np.stack([-xy[:, 1], xy[:, 0], np.zeros(xy.shape[0], dtype=np.float32), np.ones(xy.shape[0], dtype=np.float32)], axis=0)
        pts_2d = (self.coor2topdown @ pts_4d).T
        z = pts_2d[:, 2]
        if np.any(np.abs(z) <= 1e-06):
            return None
        pixels = np.stack([pts_2d[:, 0] / z, pts_2d[:, 1] / z], axis=1)
        return np.rint(pixels).astype(np.int32)

    def draw_polygons_bev(self, polygon_list, query_xy, theta_to_lidar, img, color=(0, 255, 0), thickness=2, fill=False):
        for poly in polygon_list:
            if poly is None or poly.is_empty:
                continue
            coords = np.array(poly.exterior.coords)
            coords = self.trans2ego(query_xy, theta_to_lidar, coords)
            coords = np.asarray(coords)
            pts_4d = np.ones((4, coords.shape[0]))
            pts_4d[0, :] = coords[:, 1]
            pts_4d[1, :] = coords[:, 0]
            pts_4d[2, :] = 0
            pts_2d = (self.coor2topdown @ pts_4d).T
            u = pts_2d[:, 0] / pts_2d[:, 2]
            v = pts_2d[:, 1] / pts_2d[:, 2]
            pts_pixel = np.stack([u, v], axis=1).astype(np.int32)
            if fill:
                cv2.fillPoly(img, [pts_pixel], color=color)
            else:
                cv2.polylines(img, [pts_pixel], isClosed=True, color=color, thickness=thickness)
        return img

    def draw_other_vehicles_bev(self, vehicle_corners, query_xy, theta_to_lidar, img, color=(255, 64, 64), thickness=2):
        """
        在 BEV 图上绘制“其他车辆”的外接框。
        vehicle_corners: List[List[(x,y)]]，每个元素是 4 个世界坐标顶点（与 draw_polygons_bev 的投影一致）。
        query_xy: 自车世界坐标 (x, y)
        theta_to_lidar: 自车偏航角（弧度）
        """
        if not vehicle_corners:
            return img
        for corners in vehicle_corners:
            if corners is None or len(corners) < 3:
                continue
            coords = self.trans2ego(query_xy, theta_to_lidar, corners)
            coords = np.asarray(coords, dtype=np.float64)
            pts_4d = np.ones((4, coords.shape[0]))
            pts_4d[0, :] = -coords[:, 1]
            pts_4d[1, :] = coords[:, 0]
            pts_4d[2, :] = 0
            pts_2d = (self.coor2topdown @ pts_4d).T
            u = pts_2d[:, 0] / pts_2d[:, 2]
            v = pts_2d[:, 1] / pts_2d[:, 2]
            pts_pixel = np.stack([u, v], axis=1).astype(np.int32)
            cv2.polylines(img, [pts_pixel], isClosed=True, color=color, thickness=thickness)
        return img

    def draw_lanes_bev(self, query_xy, theta_to_lidar, raw_img, canvas_size=(512, 512), color_center=(255, 255, 255), color_side=(200, 200, 200), thickness=2):
        """
        lanes: List of tuples/dicts, 每个元素包含 (center_line, left_bound, right_bound)
            每个 bound 都是 shapely.geometry.LineString
        """
        img = raw_img.copy()
        radius = 120.0
        x_min, x_max = (query_xy[0] - radius, query_xy[0] + radius)
        y_min, y_max = (query_xy[1] - radius, query_xy[1] + radius)
        patch = box(x_min, y_min, x_max, y_max)
        lane_keys = tool.fast_intersection_query_keys(self.lane_polygons, patch, self.lane_tree)
        for lane_key in lane_keys:
            lane = self.lane_info[lane_key]
            for i, line_string in enumerate(lane):
                if line_string.is_empty:
                    continue
                coords = np.array(line_string.coords)
                coords = self.trans2ego(query_xy, theta_to_lidar, coords)
                coords = np.asarray(coords)
                pts_4d = np.stack([coords[:, 1], coords[:, 0], np.zeros(len(coords)), np.ones(len(coords))])
                pts_2d = (self.coor2topdown @ pts_4d).T
                pts_2d[:, 0] /= pts_2d[:, 2]
                pts_2d[:, 1] /= pts_2d[:, 2]
                pts_pixel = pts_2d[:, :2].astype(np.int32)
                current_color = color_center if i == 0 else color_side
                cv2.polylines(img, [pts_pixel], isClosed=False, color=current_color, thickness=thickness)
        return img

    def draw_map_lanes_bev(self, img, lane_list, query_xy, theta_to_lidar, sample_dist=10.0):
        line_configs = [{'color': (0, 255, 255), 'label': True}, {'color': (200, 200, 200), 'label': True}, {'color': (200, 200, 200), 'label': False}]
        for lane in lane_list:
            for i, line in enumerate(lane):
                if line is None or line.is_empty:
                    continue
                all_coords = np.array(line.coords)
                img = self.draw_single_line(img, all_coords, query_xy, theta_to_lidar, color=line_configs[i]['color'], thickness=1)
                if line_configs[i]['label']:
                    line_len = line.length
                    distances = np.arange(0, line_len, sample_dist)
                    sampled_points = [line.interpolate(d) for d in distances]
                    label_coords = [(p.x, p.y) for p in sampled_points]
                    img = self.draw_agents_info(img, label_coords, query_xy, theta_to_lidar, color=line_configs[i]['color'])
        return img

    def draw_single_line(self, img, coords, query_xy, theta_to_lidar, color, thickness=3):
        """辅助函数：仅画线，不带坐标。已加粗线条并保持平滑。"""
        ego_pts = np.array(self.plutotrans(query_xy, theta_to_lidar, coords))
        if ego_pts.shape[0] < 2:
            return img
        pts_4d = np.ones((4, ego_pts.shape[0]))
        pts_4d[0, :] = -ego_pts[:, 1]
        pts_4d[1, :] = ego_pts[:, 0]
        pts_4d[2, :] = 0
        pts_2d = (self.coor2topdown @ pts_4d).T
        u = (pts_2d[:, 0] / pts_2d[:, 2]).astype(np.int32)
        v = (pts_2d[:, 1] / pts_2d[:, 2]).astype(np.int32)
        pts_pixel = np.stack([u, v], axis=1)
        cv2.polylines(img, [pts_pixel], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        return img

    def concat_images_horizontal(self, img1, img2):
        """
        将两张图像水平并列拼接
        :param img1: 第一张图像 (numpy array)
        :param img2: 第二张图像 (numpy array)
        :return: 拼接后的图像
        """
        if img1.shape[0] != img2.shape[0]:
            new_width = int(img2.shape[1] * img1.shape[0] / img2.shape[0])
            img2 = cv.resize(img2, (new_width, img1.shape[0]))
        return cv.hconcat([img1, img2])

    def destroy(self):
        del self.model
        torch.cuda.empty_cache()

    def gps_to_location(self, gps):
        EARTH_RADIUS_EQUA = 6378137.0
        lat, lon = gps
        scale = math.cos(self.lat_ref * math.pi / 180.0)
        my = math.log(math.tan((lat + 90) * math.pi / 360.0)) * (EARTH_RADIUS_EQUA * scale)
        mx = lon * (math.pi * EARTH_RADIUS_EQUA * scale) / 180.0
        y = scale * EARTH_RADIUS_EQUA * math.log(math.tan((90.0 + self.lat_ref) * math.pi / 360.0)) - my
        x = mx - scale * self.lon_ref * math.pi * EARTH_RADIUS_EQUA / 180.0
        return np.array([x, y])
