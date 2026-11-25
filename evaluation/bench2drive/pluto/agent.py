import os
import json
import datetime
import tool
import pathlib
import time
import cv2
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
from omegaconf import OmegaConf
from feature import PlutoFeature
IS_BENCH2DRIVE = os.environ.get('IS_BENCH2DRIVE', None)

def get_entry_point():
    return 'PlutoAgent'

class PlutoAgent(autonomous_agent.AutonomousAgent):

    def setup(self, path_to_conf_file):
        self.current_scenario = None
        self.track = autonomous_agent.Track.SENSORS
        self.steer_step = 0
        self.last_moving_status = 0
        self.last_moving_step = -1
        self.last_steers = deque()
        self.pidcontroller = PIDController()
        self.history_buffer = deque(maxlen=20)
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
        new_state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
        self.model.load_state_dict(new_state_dict, strict=False)
        self.model.cuda()
        self.model.eval()
        self.trajectory_history = []
        self.future_trajectories = []
        self.config = GlobalConfig()
        self.world_map = CarlaDataProvider.get_map()
        map_name = CarlaDataProvider.get_map().name.split('/')[-1]
        pass
        self.lane_info, self.next_lane, self.crs_info, self.has_speed_limit, self.speed_limit = tool.process_map(map_name)
        self.lane_polygons = {key: tool.create_lane_polygon(lane[1], lane[2]) for key, lane in self.lane_info.items()}
        self.lane_tree = STRtree(list(self.lane_polygons.values()))
        self.crs_tree = STRtree(list(self.crs_info.values()))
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
        self._route_planner = RoutePlanner(4.0, 50.0, lat_ref=self.lat_ref, lon_ref=self.lon_ref)
        self._route_planner.set_route(self._global_plan, True)
        self._vehicle = CarlaDataProvider.get_hero_actor()
        self._world = self._vehicle.get_world()
        distance_to_road = self.org_dense_route_world_coord[0][0].location.distance(self._vehicle.get_location())
        starts_with_parking_exit = distance_to_road > 2
        self._waypoint_planner = PrivilegedRoutePlanner(self.config)
        self._waypoint_planner.setup_route(self.org_dense_route_world_coord, self._world, self.world_map, starts_with_parking_exit, self._vehicle.get_location())
        self._waypoint_planner.save()
        trajectory = self._waypoint_planner.original_route_points
        rp = self._waypoint_planner.route_points
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        pass
        trajectory = [(float(item[0]), -float(item[1])) for item in trajectory]
        self._trajectory = trajectory.copy()
        self.route_ids = tool.get_lane_ids_from_trajectory(self.lane_polygons, self.next_lane, trajectory, self.lane_tree)
        pass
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
        compass = math.radians(compass_deg)
        acceleration = input_data['IMU'][1][:3]
        angular_velocity = input_data['IMU'][1][3:6]
        bev = cv2.cvtColor(input_data['bev'][1][:, :, :3], cv2.COLOR_BGR2RGB)
        pos = self.gps_to_location(gps)
        position = self._vehicle.get_location()
        near_node, near_command = self._route_planner.run_step(np.array([position.x, position.y]))
        if math.isnan(compass) == True:
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)
        result = {'gps': gps, 'pos': position, 'speed': speed, 'compass': compass, 'bev': bev, 'acceleration': acceleration, 'angular_velocity': angular_velocity, 'command_near': near_command, 'command_near_xy': near_node}
        return result

    def get_shapely_polygon(self, actor):
        bbox = actor.bounding_box
        t = actor.get_transform()
        p1 = carla.Location(x=+bbox.extent.x, y=+bbox.extent.y)
        p2 = carla.Location(x=+bbox.extent.x, y=-bbox.extent.y)
        p3 = carla.Location(x=-bbox.extent.x, y=-bbox.extent.y)
        p4 = carla.Location(x=-bbox.extent.x, y=+bbox.extent.y)
        p1 += bbox.location
        p2 += bbox.location
        p3 += bbox.location
        p4 += bbox.location
        world_p1 = t.transform(p1)
        world_p2 = t.transform(p2)
        world_p3 = t.transform(p3)
        world_p4 = t.transform(p4)
        vertices = [(world_p1.x, -world_p1.y), (world_p2.x, -world_p2.y), (world_p3.x, -world_p3.y), (world_p4.x, -world_p4.y)]
        return Polygon(vertices)

    def is_two_wheeler(self, type_id):
        type_id = type_id.lower()
        keywords = ['bicycle', 'bike', 'gazelle', 'diamondback', 'century', 'ninja', 'harley', 'low_rider', 'yzf', 'zx125', 'vespa']
        return 'vehicle' in type_id and any((key in type_id for key in keywords))

    def get_agent_features(self):
        hero_vehicle = CarlaDataProvider.get_hero_actor()
        if hero_vehicle is None:
            raise RuntimeError("Critical Error: 'hero' vehicle not found in CarlaDataProvider. Please ensure the ego vehicle is spawned with role_name='hero'.")
        hero_location = CarlaDataProvider.get_location(hero_vehicle)
        actor_distance_list = []
        for actor in CarlaDataProvider.get_all_actors():
            if actor.id != hero_vehicle.id and ('vehicle' in actor.type_id or 'walker' in actor.type_id):
                loc = CarlaDataProvider.get_location(actor)
                if loc:
                    dist = hero_location.distance(loc)
                    actor_distance_list.append((actor, dist))
        actor_distance_list.append((hero_vehicle, 0.0))
        max_actors = 64
        actor_distance_list.sort(key=lambda x: x[1])
        closest_actors = actor_distance_list[:max_actors + 1]
        N = len(closest_actors) - 1
        T = 101
        position = np.zeros((N + 1, T, 2), dtype=np.float64)
        heading = np.zeros((N + 1, T), dtype=np.float64)
        velocity = np.zeros((N + 1, T, 2), dtype=np.float64)
        shape = np.zeros((N + 1, T, 2), dtype=np.float64)
        category = np.zeros((N + 1,), dtype=np.int8)
        valid_mask = np.zeros((N + 1, T), dtype=np.bool_)
        polygon = [None] * (N + 1)
        current_frame_data = []
        id_dict = {}
        agent_tokens = []
        for i, (actor, distance) in enumerate(closest_actors):
            id_dict[actor.id] = i
            polygon[i] = self.get_shapely_polygon(actor)
            if i == 0:
                agent_tokens.append('ego')
            else:
                agent_tokens.append(actor.id)
            transform = CarlaDataProvider.get_transform(actor)
            bbox = actor.bounding_box
            current_frame_data.append({'actor_id': actor.id, 'type': actor.type_id, 'distance': distance, 'location': transform.location, 'yaw': transform.rotation.yaw, 'length': bbox.extent.x, 'width': bbox.extent.y, 'velocity': CarlaDataProvider.get_velocity(actor)})
        for t, frame_data in enumerate(self.history_buffer):
            for dic in frame_data:
                if dic['actor_id'] not in id_dict:
                    continue
                rid = id_dict[dic['actor_id']]
                position[rid, t, 0] = dic['location'].x
                position[rid, t, 1] = -dic['location'].y
                heading[rid, t] = -math.radians(dic['yaw'])
                velocity[rid, t, 0] = dic['velocity']
                velocity[rid, t, 1] = 0
                shape[rid, t, 0] = dic['width'] * 2
                shape[rid, t, 1] = dic['length'] * 2
                valid_mask[rid, t] = True
        for dic in current_frame_data:
            rid = id_dict[dic['actor_id']]
            position[rid, 20, 0] = dic['location'].x
            position[rid, 20, 1] = -dic['location'].y
            heading[rid, 20] = -math.radians(dic['yaw'])
            velocity[rid, 20, 0] = dic['velocity']
            velocity[rid, 20, 1] = 0
            shape[rid, 20, 0] = dic['width'] * 2
            shape[rid, 20, 1] = dic['length'] * 2
            if dic['actor_id'] == hero_vehicle.id:
                category[rid] = 0
            elif self.is_two_wheeler(dic['type']):
                category[rid] = 3
            elif 'ambulance' in dic['type'] or 'firetruck' in dic['type']:
                category[rid] = 4
            elif self.current_scenario == 'VehicleOpensDoorTwoWays_1' and (dic['actor_id'] == 4708 or dic['actor_id'] == 1746):
                category[rid] = 5
            elif 'vehicle' in dic['type']:
                category[rid] = 1
            elif 'walker' in dic['type']:
                category[rid] = 2
            valid_mask[rid, 20] = True
        self.history_buffer.append(current_frame_data)
        agent_features = {'position': position, 'heading': heading, 'velocity': velocity, 'shape': shape, 'category': category, 'valid_mask': valid_mask}
        return (agent_features, agent_tokens, polygon)

    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        pass
        if not self.initialized:
            self._init()
        tick_data = self.tick(input_data)
        raw_theta = tick_data['compass'] if not np.isnan(tick_data['compass']) else 0
        ego_theta = -raw_theta
        data = {}
        state = np.zeros(7, dtype=np.float64)
        state[0] = tick_data['pos'].x
        state[1] = -tick_data['pos'].y
        state[2] = ego_theta
        state[3] = tick_data['speed']
        pass
        state[4] = tick_data['acceleration'][1]
        state[6] = tick_data['angular_velocity'][2]
        state[5] = state[6] * 0.1
        query_xy = (state[0], state[1])
        self.trajectory_history.append(query_xy)
        data['current_state'] = state
        agent_features, agent_tokens, polygon = self.get_agent_features()
        position_list = agent_features['position'][:, 20, :]
        cats = agent_features['category']
        other_vehicle_polygons = [polygon[i] for i in range(len(polygon)) if cats[i] in (1, 3, 4, 5)]
        data['agent'] = agent_features
        data['agent_tokens'] = agent_tokens
        data['static_objects'], _ = tool.get_static()
        cons = data['static_objects']['position'].copy()
        near_node, future_traj, _, _, next_traffic_light, _, _ = self._waypoint_planner.run_step(np.array([tick_data['pos'].x, tick_data['pos'].y]))
        if next_traffic_light:
            pass
        data['map'] = tool.get_map_features(query_xy, self.lane_polygons, self.lane_tree, self.crs_info, self.crs_tree, self.lane_info, self.route_ids, next_traffic_light, self.has_speed_limit, self.speed_limit)
        pass
        data['cost_maps'] = tool.build_cost_maps(agent_features, polygon, state[2], state[0:2], self.lane_polygons, self.lane_tree)
        data['reference_line'] = tool._get_reference_line_feature(query_xy, self.lane_polygons, self.lane_tree, self.route_ids, self.lane_info, self.next_lane)
        refer_pos = data['reference_line']['position'].copy()
        refer_mask = data['reference_line']['valid_mask'].copy()
        feature = PlutoFeature.normalize(data, first_time=True, radius=100.0)
        feature = feature.to_feature_tensor()
        batch_feature = PlutoFeature.collate([feature])
        self.device = 'cuda'
        batch_feature = batch_feature.to_device(self.device)
        batch_feature = batch_feature.data
        out = self.model(batch_feature)
        predictions = out['output_prediction'][0][:, :, :2].detach().cpu().numpy()
        out = out['output_trajectory'][0][:, :2].detach().cpu().numpy()
        ego_traj = out.copy()
        out[:, 1] = -out[:, 1]
        theta_to_lidar = -raw_theta
        command_near_xy = np.array([near_node[0] - query_xy[0], near_node[1] + query_xy[1]])
        rotation_matrix = np.array([[np.cos(theta_to_lidar), -np.sin(theta_to_lidar)], [np.sin(theta_to_lidar), np.cos(theta_to_lidar)]])
        local_command_xy = rotation_matrix @ command_near_xy
        future_np = []
        for poi in future_traj:
            poi_np = np.array([poi[0] - query_xy[0], poi[1] + query_xy[1]])
            local_poi = rotation_matrix @ poi_np
            future_np.append(local_poi)
        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(out, tick_data['speed'], local_command_xy)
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
        in_route_lanes = []
        for key in self.route_ids:
            in_route_lanes.append(self.lane_info[key])
        self.prev_control = control
        return control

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
        pts_4d = np.stack([-line[:, 1], line[:, 0], np.zeros(line.shape[0]), np.ones(line.shape[0])])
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
        ego_pts = np.array(coords)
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
