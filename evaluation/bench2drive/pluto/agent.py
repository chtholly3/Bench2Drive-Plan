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
        self.config = GlobalConfig()
        self.world_map = CarlaDataProvider.get_map()
        map_name = CarlaDataProvider.get_map().name.split('/')[-1]
        self.lane_info, self.next_lane, self.crs_info, self.has_speed_limit, self.speed_limit = tool.process_map(map_name)
        self.lane_polygons = {key: tool.create_lane_polygon(lane[1], lane[2]) for key, lane in self.lane_info.items()}
        self.lane_tree = STRtree(list(self.lane_polygons.values()))
        self.crs_tree = STRtree(list(self.crs_info.values()))
        self.takeover = False
        self.stop_time = 0
        self.takeover_time = 0
        self.last_steers = deque()
        self.lat_ref, self.lon_ref = (42.0, 2.0)
        control = carla.VehicleControl()
        control.steer = 0.0
        control.throttle = 0.0
        control.brake = 0.0
        self.prev_control = control
        self.save_path = None
        save_root = os.environ.get('SAVE_PATH')
        if save_root:
            self.save_path = pathlib.Path(save_root) / self.save_name
            self.save_path.mkdir(parents=True, exist_ok=True)
            (self.save_path / 'meta').mkdir(exist_ok=True)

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
            self.lat_ref, self.lon_ref = (0, 0)
        self._vehicle = CarlaDataProvider.get_hero_actor()
        self._world = self._vehicle.get_world()
        distance_to_road = self.org_dense_route_world_coord[0][0].location.distance(self._vehicle.get_location())
        starts_with_parking_exit = distance_to_road > 2
        self._waypoint_planner = PrivilegedRoutePlanner(self.config)
        self._waypoint_planner.setup_route(self.org_dense_route_world_coord, self._world, self.world_map, starts_with_parking_exit, self._vehicle.get_location())
        self._waypoint_planner.save()
        trajectory = self._waypoint_planner.original_route_points
        trajectory = [(float(item[0]), -float(item[1])) for item in trajectory]
        self._trajectory = trajectory.copy()
        self.route_ids = tool.get_lane_ids_from_trajectory(self.lane_polygons, self.next_lane, trajectory, self.lane_tree)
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
        if math.isnan(compass) == True:
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)
        result = {'gps': gps, 'pos': position, 'speed': speed, 'compass': compass, 'bev': bev, 'acceleration': acceleration, 'angular_velocity': angular_velocity}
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
        state[4] = tick_data['acceleration'][1]
        state[6] = tick_data['angular_velocity'][2]
        state[5] = state[6] * 0.1
        query_xy = (state[0], state[1])
        data['current_state'] = state
        agent_features, agent_tokens, polygon = self.get_agent_features()
        position_list = agent_features['position'][:, 20, :]
        cats = agent_features['category']
        other_vehicle_polygons = [polygon[i] for i in range(len(polygon)) if cats[i] in (1, 3, 4, 5)]
        data['agent'] = agent_features
        data['agent_tokens'] = agent_tokens
        data['static_objects'], _ = tool.get_static()
        cons = data['static_objects']['position'].copy()
        _, _, _, _, next_traffic_light, _, _ = self._waypoint_planner.run_step(np.array([tick_data['pos'].x, tick_data['pos'].y]))
        data['map'] = tool.get_map_features(query_xy, self.lane_polygons, self.lane_tree, self.crs_info, self.crs_tree, self.lane_info, self.route_ids, next_traffic_light, self.has_speed_limit, self.speed_limit)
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
        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(out, tick_data['speed'])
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
        if self.save_path is not None:
            self.save(tick_data)
        self.prev_control = control
        return control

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

    def save(self, tick_data):
        """Save raw sensor images and evaluation metadata without drawing overlays."""
        if self.save_path is None:
            return
        frame = self.step
        for camera, image in tick_data.get('imgs', {}).items():
            folder = self.save_path / camera.lower().replace('cam_', 'rgb_', 1)
            folder.mkdir(exist_ok=True)
            Image.fromarray(image).save(folder / f'{frame:04d}.png')
        if 'bev' in tick_data:
            folder = self.save_path / 'bev'
            folder.mkdir(exist_ok=True)
            Image.fromarray(tick_data['bev']).save(folder / f'{frame:04d}.png')
        with (self.save_path / 'meta' / f'{frame:04d}.json').open('w') as stream:
            json.dump(self.pid_metadata, stream, indent=4)
        with (self.save_path / 'metric_info.json').open('w') as stream:
            json.dump(self.metric_info, stream, indent=4)
