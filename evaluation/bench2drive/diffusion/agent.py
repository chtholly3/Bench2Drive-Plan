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
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from collections import deque
import math
from collections import OrderedDict
import torch
import carla
from scipy.interpolate import splprep, splev
from config import GlobalConfig
import numpy as np
from PIL import Image
from privileged_route_planner import PrivilegedRoutePlanner
from pid_controller import PIDController
from planner import RoutePlanner
from leaderboard.autoagents import autonomous_agent
from pyquaternion import Quaternion
from scipy.optimize import fsolve
from diffusion_planner.model.diffusion_planner import Diffusion_Planner
from diffusion_planner.utils.config import Config
from diffusion_planner.model.guidance.guidance_wrapper import GuidanceWrapper
IS_BENCH2DRIVE = os.environ.get('IS_BENCH2DRIVE', None)

def get_entry_point():
    return 'DiffusionAgent'

class DiffusionAgent(autonomous_agent.AutonomousAgent):

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        super().set_global_plan(global_plan_gps, global_plan_world_coord)
        self.org_dense_route_world_coord = global_plan_world_coord

    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        self.steer_step = 0
        self.last_moving_status = 0
        self.last_moving_step = -1
        self.last_steers = deque()
        self.pidcontroller = PIDController()
        self.history_buffer = deque(maxlen=20)
        self.arg_path = path_to_conf_file.split('+')[0]
        self.ckpt_path = path_to_conf_file.split('+')[1]
        self.obs_norm = tool.load_normalization(self.arg_path)
        if IS_BENCH2DRIVE:
            self.save_name = path_to_conf_file.split('+')[-1]
        else:
            now = datetime.datetime.now()
            self.save_name = '_'.join(map(lambda x: '%02d' % x, (now.month, now.day, now.hour, now.minute, now.second)))
        self.step = -1
        self.wall_start = time.time()
        self.initialized = False
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.dp_config = Config(self.arg_path, guidance_fn=None)
        self.model = Diffusion_Planner(self.dp_config).to(self.device)
        self.model.eval()
        if self.ckpt_path and os.path.exists(self.ckpt_path):
            state = torch.load(self.ckpt_path, map_location=self.device)
            state = state.get('ema_state_dict', state.get('model', state))
            if any((k.startswith('module.') for k in state.keys())):
                state = {k.replace('module.', '', 1): v for k, v in state.items()}
            self.model.load_state_dict(state, strict=False)
        self.trajectory_history = []
        self.future_trajectories = []
        self.config = GlobalConfig()
        self.world_map = CarlaDataProvider.get_map()
        map_name = CarlaDataProvider.get_map().name.split('/')[-1]
        pass
        self.lane_info, self.next_lane, self.crs_info = tool.process_map(map_name)
        tool.init_speed_limit_lookup(map_name, self.lane_info)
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
        if not hasattr(self, 'org_dense_route_world_coord') or self.org_dense_route_world_coord is None:
            self.org_dense_route_world_coord = self._global_plan_world_coord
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
        trajectory = [(float(item[0]), -float(item[1])) for item in trajectory]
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

    def is_emergency_vehicle(self, type_id):
        type_id = type_id.lower()
        keywords = ['ambulance', 'firetruck']
        return 'vehicle' in type_id and any((key in type_id for key in keywords))

    def world_to_ego_matrix_rh(self, x: float, y: float, heading: float) -> np.ndarray:
        """
        Build world->ego 4x4 transform matrix in right-handed coordinates.
        Inputs are ego pose in world RH frame: (x, y, heading).
        """
        cos_yaw = math.cos(heading)
        sin_yaw = math.sin(heading)
        return np.array([[cos_yaw, sin_yaw, 0.0, -(cos_yaw * x + sin_yaw * y)], [-sin_yaw, cos_yaw, 0.0, -(-sin_yaw * x + cos_yaw * y)], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)

    def get_agent_features(self, agent_num, T):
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
        actor_distance_list.sort(key=lambda x: x[1])
        close_actor = actor_distance_list[1:agent_num + 1]
        N = agent_num
        T_steps = 21
        features = np.zeros((N, T_steps, 13), dtype=np.float32)
        polygon = [None] * (N + 1)
        polygon[0] = self.get_shapely_polygon(hero_vehicle)
        current_frame = []
        id_dict_all = {}
        id_dict_close = {}
        for i, (actor, dist) in enumerate(close_actor):
            id_dict_close[actor.id] = i
            polygon[i + 1] = self.get_shapely_polygon(actor)
        for i, (actor, dist) in enumerate(actor_distance_list):
            id_dict_all[actor.id] = i
            transform = CarlaDataProvider.get_transform(actor)
            bbox = actor.bounding_box
            current_frame.append({'actor_id': actor.id, 'type': actor.type_id, 'location': transform.location, 'yaw': transform.rotation.yaw, 'length': bbox.extent.x * 2, 'width': bbox.extent.y * 2, 'velocity': CarlaDataProvider.get_velocity(actor)})
        frame_list = list(self.history_buffer)
        frame_list.append(current_frame)
        for t, frame in enumerate(frame_list):
            tt = 20 - len(self.history_buffer) + t
            for dict in frame:
                if dict['actor_id'] not in id_dict_close:
                    continue
                rid = id_dict_close[dict['actor_id']]
                x_w = dict['location'].x
                y_w = -dict['location'].y
                p_w = np.array([x_w, y_w, 0.0, 1.0], dtype=np.float32)
                p_e = T @ p_w
                x_e, y_e = (p_e[0], p_e[1])
                length = dict['length']
                width = dict['width']
                yaw_w = -math.radians(dict['yaw'])
                R = T[:3, :3]
                heading_w = np.array([math.cos(yaw_w), math.sin(yaw_w), 0.0], dtype=np.float32)
                heading_e = R @ heading_w
                yaw_e = math.atan2(heading_e[1], heading_e[0])
                h_cos = math.cos(yaw_e)
                h_sin = math.sin(yaw_e)
                vel = dict['velocity']
                if hasattr(vel, 'x') and hasattr(vel, 'y'):
                    vx_w = vel.x
                    vy_w = -vel.y
                else:
                    vx_w = float(vel)
                    vy_w = 0.0
                v_w = np.array([vx_w, vy_w, 0.0], dtype=np.float32)
                v_e = R @ v_w
                vx_e = v_e[0]
                vy_e = v_e[1]
                if self.is_two_wheeler(dict['type']):
                    features[rid, tt] = np.array([x_e, y_e, h_cos, h_sin, vx_e, vy_e, width, length, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
                elif 'vehicle' in dict['type']:
                    if self.is_emergency_vehicle(dict['type']):
                        features[rid, tt] = np.array([x_e, y_e, h_cos, h_sin, vx_e, vy_e, width, length, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                    elif self.current_scenario == 'VehicleOpensDoorTwoWays_1' and (id == 4708 or id == 1746):
                        features[rid, tt] = np.array([x_e, y_e, h_cos, h_sin, vx_e, vy_e, width, length, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                    else:
                        features[rid, tt] = np.array([x_e, y_e, h_cos, h_sin, vx_e, vy_e, width, length, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                elif 'walker' in dict['type']:
                    features[rid, tt] = np.array([x_e, y_e, h_cos, h_sin, vx_e, vy_e, width, length, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        self.history_buffer.append(current_frame)
        return (features, polygon)

    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        tick_data = self.tick(input_data)
        x = tick_data['pos'].x
        y = -tick_data['pos'].y
        heading = tick_data['compass'] if not np.isnan(tick_data['compass']) else 0
        heading = -heading
        T = self.world_to_ego_matrix_rh(x, y, heading)
        data = {}
        R = T[:3, :3]
        speed = tick_data['speed']
        v_world = np.array([speed * math.cos(heading), speed * math.sin(heading), 0.0], dtype=np.float32)
        v_ego = R @ v_world
        a_world = np.array([tick_data['acceleration'][0], -tick_data['acceleration'][1], 0.0], dtype=np.float32)
        a_ego = R @ a_world
        yaw_rate = tick_data['angular_velocity'][2]
        steer = float(yaw_rate * 0.1)
        data['ego_current_state'] = np.array([0.0, 0.0, 1.0, 0.0, v_ego[0], v_ego[1], a_ego[0], a_ego[1], steer, yaw_rate], dtype=np.float32)
        features, polygon = self.get_agent_features(32, T)
        data['neighbor_agents_past'] = features
        static = tool.get_static(T)
        data['static_objects'] = static
        near_node, future_traj, _, _, next_traffic_light, _, _ = self._waypoint_planner.run_step(np.array([tick_data['pos'].x, tick_data['pos'].y]))
        q_xy = (x, y)
        lanes, lanes_speed_limit, lanes_has_speed_limit, route_lanes, route_lanes_speed_limit, route_lanes_has_speed_limit = tool.get_map_features(next_traffic_light, self.route_ids, self.next_lane, self.lane_info, self.lane_polygons, self.lane_tree, T, q_xy, self.crs_info, self.crs_tree)
        data['lanes'] = lanes
        data['lanes_speed_limit'] = lanes_speed_limit
        data['lanes_has_speed_limit'] = lanes_has_speed_limit
        data['route_lanes'] = route_lanes
        data['route_lanes_speed_limit'] = route_lanes_speed_limit
        data['route_lanes_has_speed_limit'] = route_lanes_has_speed_limit
        inputs = tool.build_model_inputs(data, self.arg_path, self.device, norm=self.obs_norm)
        with torch.no_grad():
            _, outputs = self.model(inputs)
        out = outputs['prediction'][0, 0, :, :2].detach().cpu().numpy()
        out = out.astype(np.float64)
        query_xy = q_xy
        ego_theta = heading
        raw_theta = -heading
        if len(self.future_trajectories) < 10:
            self.future_trajectories.append((query_xy, out.copy(), ego_theta))
        out[:, 1] = -out[:, 1]
        theta_to_lidar = -raw_theta
        query_xy_lh = np.array([tick_data['pos'].x, tick_data['pos'].y], dtype=np.float32)
        near_node_lh = np.array([near_node[0], near_node[1]], dtype=np.float32)
        command_near_xy = near_node_lh - query_xy_lh
        rotation_matrix = np.array([[np.cos(theta_to_lidar), -np.sin(theta_to_lidar)], [np.sin(theta_to_lidar), np.cos(theta_to_lidar)]])
        local_command_xy = rotation_matrix @ command_near_xy
        future_np = []
        for poi in future_traj:
            poi_lh = np.array([poi[0], poi[1]], dtype=np.float32)
            poi_np = poi_lh - query_xy_lh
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
        self.prev_control = control
        return control

    def draw_vehicle_status(self, img, steer, throttle, brake):
        start_x, start_y = (20, 30)
        line_height = 25
        status_text = [f'Steer:    {steer:.2f}', f'Throttle: {throttle:.2f}', f'Brake:    {brake:.2f}']
        for i, text in enumerate(status_text):
            y = start_y + i * line_height
            cv2.putText(img, text, (start_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    def draw_traj_bev(self, traj, raw_img, canvas_size=(512, 512), thickness=3, is_ego=False, hue_start=120, hue_end=80):
        img = raw_img.copy()
        traj = np.asarray(traj, dtype=np.float32)
        if traj.size == 0:
            return img

        def _draw_single(line):
            nonlocal img
            if line.ndim != 2 or line.shape[0] < 2 or line.shape[1] < 2:
                return
            pts_4d = np.stack([line[:, 1], line[:, 0], np.zeros(line.shape[0]), np.ones(line.shape[0])])
            pts_2d = (self.coor2topdown @ pts_4d).T
            z = pts_2d[:, 2]
            valid_proj = np.abs(z) > 1e-06
            if np.sum(valid_proj) < 2:
                return
            pts_2d = pts_2d[valid_proj]
            pts_2d[:, 0] /= pts_2d[:, 2]
            pts_2d[:, 1] /= pts_2d[:, 2]
            mask = (pts_2d[:, 0] > 0) & (pts_2d[:, 0] < canvas_size[1]) & (pts_2d[:, 1] > 0) & (pts_2d[:, 1] < canvas_size[0])
            if np.sum(mask) < 2:
                return
            pts_2d = pts_2d[mask, 0:2]
            if len(pts_2d) > 1:
                dist = np.linalg.norm(np.diff(pts_2d, axis=0), axis=1)
                keep = np.where(dist > 1e-05)[0]
                pts_2d = np.concatenate([pts_2d[keep], pts_2d[-1:]], axis=0)
            if len(pts_2d) < 2:
                return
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
            if num_points < 2:
                return
            for i in range(num_points - 1):
                hue = hue_start + (hue_end - hue_start) * (i / num_points)
                hsv_color = np.array([[[hue, 255, 255]]], dtype=np.uint8)
                rgb_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2RGB).flatten()
                color = (int(rgb_color[0]), int(rgb_color[1]), int(rgb_color[2]))
                p1 = tuple(smoothed_pts[i])
                p2 = tuple(smoothed_pts[i + 1])
                cv2.line(img, p1, p2, color=color, thickness=thickness)
        if is_ego:
            line = traj[0] if traj.ndim == 3 else traj
            if line.ndim != 2:
                return img
            line = np.concatenate([np.zeros((1, 2), dtype=np.float32), line[:, :2]], axis=0)
            _draw_single(line)
            return img
        if traj.ndim == 3:
            for k in range(traj.shape[0]):
                line = traj[k, :40, :2]
                valid_line = np.any(np.abs(line) > 1e-06, axis=1)
                line = line[valid_line]
                _draw_single(line)
            return img
        if traj.ndim == 2:
            line = traj[:40, :2]
            valid_line = np.any(np.abs(line) > 1e-06, axis=1)
            line = line[valid_line]
            _draw_single(line)
            return img
        return img

    def draw_agent_bev(self, agents, raw_img, canvas_size=(512, 512), color=(255, 0, 0), thickness=3):
        img = raw_img.copy()
        if agents is None:
            return img
        agents = np.asarray(agents)
        if agents.ndim < 2 or agents.shape[-1] < 2:
            return img
        for i in range(agents.shape[0]):
            if agents.ndim == 3 and agents.shape[1] >= 20:
                hist_xy = np.asarray(agents[i, :20, :2], dtype=np.float32)
                valid_hist = np.any(np.abs(hist_xy) > 1e-06, axis=1)
                hist_xy = hist_xy[valid_hist]
                if hist_xy.shape[0] >= 2:
                    pts_4d = np.stack([-hist_xy[:, 1], hist_xy[:, 0], np.zeros(hist_xy.shape[0], dtype=np.float32), np.ones(hist_xy.shape[0], dtype=np.float32)], axis=0)
                    pts_2d = (self.coor2topdown @ pts_4d).T
                    z = pts_2d[:, 2]
                    valid_proj = np.abs(z) > 1e-06
                    if np.sum(valid_proj) >= 2:
                        u = pts_2d[valid_proj, 0] / z[valid_proj]
                        v = pts_2d[valid_proj, 1] / z[valid_proj]
                        pts_pixel = np.stack([u, v], axis=1)
                        in_canvas = (pts_pixel[:, 0] >= 0) & (pts_pixel[:, 0] < canvas_size[1]) & (pts_pixel[:, 1] >= 0) & (pts_pixel[:, 1] < canvas_size[0])
                        pts_pixel = pts_pixel[in_canvas]
                        if pts_pixel.shape[0] >= 2:
                            cv2.polylines(img, [pts_pixel.astype(np.int32)], isClosed=False, color=color, thickness=max(1, thickness - 1), lineType=cv2.LINE_AA)
            if agents.ndim == 3:
                center = np.asarray(agents[i, -1, :2], dtype=np.float32)
            else:
                center = np.asarray(agents[i, :2], dtype=np.float32)
            if np.all(np.abs(center) <= 1e-06):
                continue
            x_ego = float(center[0])
            y_ego = float(-center[1])
            pts_4d = np.array([y_ego, x_ego, 0.0, 1.0], dtype=np.float32)
            pts_2d = self.coor2topdown @ pts_4d
            z = float(pts_2d[2])
            if abs(z) <= 1e-06:
                continue
            u = float(pts_2d[0] / z)
            v = float(pts_2d[1] / z)
            if not (0 <= u < canvas_size[1] and 0 <= v < canvas_size[0]):
                continue
            p = (int(u), int(v))
            cv2.circle(img, p, max(6, thickness * 2), color, -1)
        return img

    def draw_static_bev(self, agents, raw_img, canvas_size=(512, 512), color=(0, 255, 0), thickness=3):
        img = raw_img.copy()
        if agents is None:
            return img
        agents = np.asarray(agents)
        if agents.ndim < 2 or agents.shape[-1] < 2:
            return img
        for i in range(agents.shape[0]):
            if agents.ndim == 3:
                center = np.asarray(agents[i, -1, :2], dtype=np.float32)
            else:
                center = np.asarray(agents[i, :2], dtype=np.float32)
            if np.all(np.abs(center) <= 1e-06):
                continue
            x_ego = float(center[0])
            y_ego = float(-center[1])
            pts_4d = np.array([y_ego, x_ego, 0.0, 1.0], dtype=np.float32)
            pts_2d = self.coor2topdown @ pts_4d
            z = float(pts_2d[2])
            if abs(z) <= 1e-06:
                continue
            u = float(pts_2d[0] / z)
            v = float(pts_2d[1] / z)
            if not (0 <= u < canvas_size[1] and 0 <= v < canvas_size[0]):
                continue
            p = (int(u), int(v))
            cv2.circle(img, p, max(6, thickness * 2), color, -1)
        return img

    def draw_lanes_bev(self, lanes, raw_img, canvas_size=(512, 512), color=(255, 220, 40), thickness=3):
        img = raw_img.copy()
        lanes = np.asarray(lanes)
        for i in range(lanes.shape[0]):
            centerline = lanes[i, :, :2]
            valid = np.any(np.abs(centerline) > 1e-06, axis=1)
            centerline = centerline[valid]
            if centerline.shape[0] < 2:
                continue
            centerline[:, 1] = -centerline[:, 1]
            pts_4d = np.stack([centerline[:, 1], centerline[:, 0], np.zeros(centerline.shape[0], dtype=centerline.dtype), np.ones(centerline.shape[0], dtype=centerline.dtype)], axis=0)
            pts_2d = (self.coor2topdown @ pts_4d).T
            z = pts_2d[:, 2]
            valid_proj = np.abs(z) > 1e-06
            if not np.any(valid_proj):
                continue
            u = pts_2d[valid_proj, 0] / z[valid_proj]
            v = pts_2d[valid_proj, 1] / z[valid_proj]
            pts_pixel = np.stack([u, v], axis=1)
            if pts_pixel.shape[0] < 2:
                continue
            pts_pixel = pts_pixel.astype(np.int32)
            cv2.polylines(img, [pts_pixel], isClosed=False, color=color, thickness=thickness)
        return img

    def draw_route_lanes_bev(self, route_lanes, raw_img, canvas_size=(512, 512), color=(255, 220, 40), thickness=3):
        """
        route_lanes: np.ndarray, shape [R, P, 12]
            - [:, :, :2] is centerline points in ego coordinates.
            - padded rows/points are zeros.
        """
        img = raw_img.copy()
        if route_lanes is None:
            return img
        route_lanes = np.asarray(route_lanes)
        if route_lanes.ndim != 3 or route_lanes.shape[-1] < 2:
            return img
        for i in range(route_lanes.shape[0]):
            centerline = route_lanes[i, :, :2]
            valid = np.any(np.abs(centerline) > 1e-06, axis=1)
            centerline = centerline[valid]
            if centerline.shape[0] < 2:
                continue
            centerline[:, 1] = -centerline[:, 1]
            pts_4d = np.stack([centerline[:, 1], centerline[:, 0], np.zeros(centerline.shape[0], dtype=centerline.dtype), np.ones(centerline.shape[0], dtype=centerline.dtype)], axis=0)
            pts_2d = (self.coor2topdown @ pts_4d).T
            z = pts_2d[:, 2]
            valid_proj = np.abs(z) > 1e-06
            if not np.any(valid_proj):
                continue
            u = pts_2d[valid_proj, 0] / z[valid_proj]
            v = pts_2d[valid_proj, 1] / z[valid_proj]
            pts_pixel = np.stack([u, v], axis=1)
            if pts_pixel.shape[0] < 2:
                continue
            pts_pixel = pts_pixel.astype(np.int32)
            cv2.polylines(img, [pts_pixel], isClosed=False, color=color, thickness=thickness)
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

    def _draw_oriented_box_bev(self, img, center, heading, length, width, color, thickness=2):
        if length <= 0.0 or width <= 0.0:
            return img
        center = np.asarray(center, dtype=np.float32)
        forward = np.array([math.cos(heading), math.sin(heading)], dtype=np.float32)
        left = np.array([-forward[1], forward[0]], dtype=np.float32)
        half_length = 0.5 * float(length)
        half_width = 0.5 * float(width)
        corners = np.stack([center + forward * half_length + left * half_width, center + forward * half_length - left * half_width, center - forward * half_length - left * half_width, center - forward * half_length + left * half_width])
        box_pixels = self._ego_xy_to_bev_pixels(corners)
        if box_pixels is None:
            return img
        cv2.polylines(img, [box_pixels], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        return img

    def draw_scene_boxes_bev(self, features, raw_img):
        """Draw current neighbor boxes."""
        img = raw_img.copy()
        features = np.asarray(features)
        if features.ndim == 3 and features.shape[-1] >= 8:
            for actor in features:
                state = actor[-1]
                center = state[:2]
                if np.all(np.abs(center) <= 1e-06):
                    continue
                heading_norm = math.hypot(float(state[2]), float(state[3]))
                if heading_norm <= 1e-06:
                    continue
                heading = math.atan2(float(state[3]), float(state[2]))
                width = float(state[6])
                length = float(state[7])
                img = self._draw_oriented_box_bev(img, center, heading, length, width, color=(255, 64, 64), thickness=2)
        return img

    def destroy(self):
        if len(self.trajectory_history) > 0:
            try:
                x_coords = [p[0] for p in self.trajectory_history]
                y_coords = [p[1] for p in self.trajectory_history]
                pass
                pass
                pass
                pass
                for i, (origin, traj, theta) in enumerate(self.future_trajectories):
                    short_traj = traj[:20]
                    pass
                pass
                pass
                pass
                pass
                pass
                pass
            except Exception as e:
                pass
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
