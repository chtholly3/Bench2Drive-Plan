import os
import json
import datetime
from pathlib import Path
import traceback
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
IS_BENCH2DRIVE = os.environ.get('IS_BENCH2DRIVE', None)

def get_entry_point():
    return 'InsAgent'

class InsAgent(autonomous_agent.AutonomousAgent):

    def setup(self, path_to_conf_file):
        self.current_scenario = None
        self.track = autonomous_agent.Track.SENSORS
        self.steer_step = 0
        self.last_moving_status = 0
        self.last_moving_step = -1
        self.last_steers = deque()
        self.pidcontroller = PIDController(speed_scale=2.0)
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
        torch.cuda.set_device(0)
        self.model = tool.load_llm_and_args()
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
        self._vehicle = CarlaDataProvider.get_hero_actor()
        self._world = self._vehicle.get_world()
        distance_to_road = self.org_dense_route_world_coord[0][0].location.distance(self._vehicle.get_location())
        starts_with_parking_exit = distance_to_road > 2
        self._dead_traj_count = 0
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
        sensors = [{'type': 'sensor.other.imu', 'x': -1.4, 'y': 0.0, 'z': 0.0, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0, 'sensor_tick': 0.05, 'id': 'IMU'}, {'type': 'sensor.other.gnss', 'x': -1.4, 'y': 0.0, 'z': 0.0, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0, 'sensor_tick': 0.01, 'id': 'GPS'}, {'type': 'sensor.speedometer', 'reading_frequency': 20, 'id': 'SPEED'}]
        return sensors

    def tick(self, input_data):
        self.step += 1
        gps = input_data['GPS'][1][:2]
        vehicle_transform = self._vehicle.get_transform()
        vehicle_velocity = self._vehicle.get_velocity()
        speed = math.sqrt(vehicle_velocity.x ** 2 + vehicle_velocity.y ** 2 + vehicle_velocity.z ** 2)
        speed = np.array(speed)
        shape = self.get_shapely_polygon(self._vehicle)
        compass_deg = vehicle_transform.rotation.yaw
        compass = math.radians(compass_deg)
        acceleration = input_data['IMU'][1][:3]
        acc = math.sqrt(acceleration[0] ** 2 + acceleration[1] ** 2 + acceleration[2] ** 2)
        angular_velocity = input_data['IMU'][1][3:6]
        pos = self.gps_to_location(gps)
        position = self._vehicle.get_location()
        near_node, near_command = (None, None)
        if math.isnan(compass) == True:
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)
        result = {'gps': gps, 'pos': position, 'speed': speed, 'compass': compass, 'acceleration': acc, 'shape': shape, 'command_near': near_command, 'command_near_xy': near_node}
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
        return vertices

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
        max_actors = 10
        actor_distance_list.sort(key=lambda x: x[1])
        closest_actors = actor_distance_list[:max_actors]
        N = len(closest_actors)
        agents_category = []
        agents_shapes = []
        agents_poses = []
        agents_velocitys = []
        agents_predictions = []
        for i, (actor, distance) in enumerate(closest_actors):
            vertices = self.get_shapely_polygon(actor)
            transform = CarlaDataProvider.get_transform(actor)
            type_id = actor.type_id
            if self.is_two_wheeler(type_id):
                agents_category.append('Bicycle')
            elif self.current_scenario == 'VehicleOpensDoorTwoWays_1' and (actor.id == 4708 or actor.id == 1746):
                agents_category.append('Vehicle with an open door')
            elif 'ambulance' in type_id or 'firetruck' in type_id:
                agents_category.append('Emergency vehicle')
            elif type_id == 'walker':
                agents_category.append('Walker')
            else:
                agents_category.append('Vehicle')
            agents_shapes.append(vertices)
            xm = transform.location.x
            ym = -transform.location.y
            heading = -math.radians(transform.rotation.yaw)
            agents_poses.append((xm, ym, heading))
            velocity = CarlaDataProvider.get_velocity(actor)
            vx = velocity * np.cos(heading)
            vy = velocity * np.sin(heading)
            agents_velocitys.append((vx, vy))
            agents_predictions.append([xm + vx * 1.0, ym + vy * 1.0])
        return (agents_category, agents_shapes, agents_poses, agents_velocitys, agents_predictions)

    def compute_planner_trajectory(self, input):
        max_gen_len = 850
        gen_t = 0.0
        top_p = 0.75
        instruction_file = Path(os.path.dirname(os.path.realpath(__file__))) / 'instruction.txt'
        with open(str(instruction_file), 'r', encoding='utf-8') as f:
            data = f.read()
            instruction = data.format(1.0, 8.0, 16, 0.5, 2.0, 4, 1.0, 16, 16, 16)
        user_content = f'{instruction}\n\n{input}'
        messages = [[{'role': 'system', 'content': ''}, {'role': 'user', 'content': user_content}]]
        try:
            image = None
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                results = self.model.generate(messages, image, max_gen_len=max_gen_len, temperature=gen_t, top_p=top_p)
            output = results[0].strip()
            pass
            output_trajectory_str = tool.output2traj(output)
            output = tool.parse_string_to_list(output_trajectory_str)
            return np.asarray(output)
        except Exception as e:
            pass
            traceback.print_exc()

    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        tick_data = self.tick(input_data)
        raw_theta = tick_data['compass'] if not np.isnan(tick_data['compass']) else 0
        ego_theta = -raw_theta
        center_xy = (tick_data['pos'].x, -tick_data['pos'].y)
        center_angle = ego_theta
        center_xy = np.array(center_xy)
        rotate_mat = np.array([[np.cos(center_angle), -np.sin(center_angle)], [np.sin(center_angle), np.cos(center_angle)]], dtype=np.float32)
        ego_pose = [0.0, 0.0, 0.0]
        ego_vertice = tick_data['shape']
        ego_vertice = np.array(ego_vertice)
        ego_velocity = tick_data['speed'].item()
        ego_acceleration = tick_data['acceleration']
        ego_vertice[..., :2] = np.matmul(ego_vertice[..., :2] - center_xy, rotate_mat)
        agents_category, agents_shapes, agents_poses, agents_velocitys, agents_predictions = self.get_agent_features()
        static_category, static_shapes, static_poses = tool.get_static()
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
            input_str += str(tool.round_vertices(agents_shapes[i]))
            input_str += '\n'
            input_str += '-- Pose: '
            input_str += str(tool.round_list(agents_poses[i]))
            input_str += '\n'
            input_str += '-- Velocity: '
            input_str += str(tool.round_list(agents_velocitys[i]))
            input_str += '\n'
            input_str += '-- Prediction: '
            input_str += str(tool.round_list(agents_predictions[i]))
            input_str += '\n'
        for i in range(static_num):
            input_str += '- '
            input_str += static_category[i]
            input_str += ':\n'
            input_str += '-- Shape: '
            input_str += str(tool.round_vertices(static_shapes[i]))
            input_str += '\n'
            input_str += '-- Pose: '
            input_str += str(tool.round_list(static_poses[i]))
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
        input_str += str(tool.round_vertices(ego_vertice))
        input_str += '\n'
        input_str += '- Pose: '
        input_str += str(tool.round_list(ego_pose))
        input_str += '\n'
        input_str += '- Velocity: '
        input_str += str(round(ego_velocity, 2))
        input_str += '\n'
        input_str += '- Acceleration: '
        input_str += str(round(ego_acceleration, 2))
        input_str += '\n'
        input_str += '\n'
        cnt = 1
        step = 5
        history_trajectory = []
        idx = len(self.history_buffer)
        if idx == 20:
            idx += 1
        historical_pose_num = 4
        last_pt = ego_pose.copy()
        for _ in range(historical_pose_num):
            index = idx - step * cnt
            if index < 0:
                history_trajectory.append(last_pt)
                continue
            hist_pt = np.array(self.history_buffer[index])
            hist_pt[:2] = np.matmul(hist_pt[:2] - center_xy, rotate_mat)
            hist_pt[2] -= center_angle
            history_trajectory.append(tool.round_list(hist_pt))
            last_pt = tool.round_list(hist_pt)
            cnt += 1
        self.history_buffer.append((tick_data['pos'].x, -tick_data['pos'].y, ego_theta))
        input_str += 'Historical Trajectory:\n'
        history_trajectory.reverse()
        input_str += str(history_trajectory)
        input_str += '\n'
        input_str += '\n'
        candi_keys = tool.get_keys_for_points_in_polygons([center_xy], self.lane_polygons, self.lane_tree)
        current_nearest_line_idx = None
        for key in candi_keys[0]:
            if key in self.route_ids:
                current_nearest_line_idx = key
                break
        if current_nearest_line_idx is None and candi_keys[0]:
            current_nearest_line_idx = candi_keys[0][0]
        if current_nearest_line_idx is None:
            current_nearest_line_idx = getattr(self, '_last_nearest_line_idx', None)
        if current_nearest_line_idx is None:
            current_nearest_line_idx = self.route_ids[0]
        self._last_nearest_line_idx = current_nearest_line_idx
        near_node, future_traj, _, _, next_traffic_light, _, _ = self._waypoint_planner.run_step(np.array([tick_data['pos'].x, tick_data['pos'].y]))
        traffic_name = 'UNKNOWN'
        if next_traffic_light is not None:
            light_location = next_traffic_light.get_location()
            point1 = (tick_data['pos'].x, tick_data['pos'].y)
            point2 = (light_location.x, light_location.y)
            if (point2[0] - point1[0]) ** 2 + (point2[1] - point1[1]) ** 2 < 400:
                traffic_name = next_traffic_light.state.name.upper()
        if traffic_name == 'OFF':
            traffic_name = 'UNKNOWN'
        sp_limit = 0.0
        if self.has_speed_limit[current_nearest_line_idx]:
            sp_limit = self.speed_limit[current_nearest_line_idx]
        input_str += 'Map Insights:\n'
        input_str += f'- Traffic Light Status: {traffic_name}\n'
        input_str += f'- Speed Limit: {str(round(sp_limit, 2))}\n'
        global_centerline = tool.sample_forward_points(self.lane_info[current_nearest_line_idx][0].coords, center_xy)
        left_bound = tool.sample_forward_points(self.lane_info[current_nearest_line_idx][1].coords, center_xy)
        right_bound = tool.sample_forward_points(self.lane_info[current_nearest_line_idx][2].coords, center_xy)
        stop_line_info = tool._get_upcoming_stop_line(global_centerline, center_xy, rotate_mat, self.crs_tree, list(self.crs_info.values()))
        if stop_line_info is not None:
            xl = round(stop_line_info['x_left'], 2)
            yl = round(stop_line_info['y_left'], 2)
            xr = round(stop_line_info['x_right'], 2)
            yr = round(stop_line_info['y_right'], 2)
            dist_formatted = round(stop_line_info['distance'], 2)
            input_str += f'- Upcoming Stop Line: Line segment from [{xl}, {yl}] to [{xr}, {yr}], distance: {dist_formatted}m.\n'
        else:
            input_str += f'- Upcoming Stop Line: None\n'
        global_centerline[..., :2] = np.matmul(global_centerline[..., :2] - center_xy, rotate_mat)
        left_bound[..., :2] = np.matmul(left_bound[..., :2] - center_xy, rotate_mat)
        right_bound[..., :2] = np.matmul(right_bound[..., :2] - center_xy, rotate_mat)
        current_lane_centerline = tool.round_2d_list(global_centerline)
        input_str += f'- Current Lane Centerline: {str(current_lane_centerline)}\n'
        nearby_lane_boundaries = [left_bound, right_bound]
        input_str += '- Nearby Lane Boundaries:\n'
        for boundary in nearby_lane_boundaries:
            input_str += str(tool.round_2d_list(boundary)) + '\n'
        PLANNING_INTERVAL = 10
        if self.step % PLANNING_INTERVAL == 0 or self.last_model_output is None:
            out = self.compute_planner_trajectory(input_str)
            out = out[:, :2]
            out[:, 1] = -out[:, 1]
            self.last_model_output = out.copy()
            self.last_call_center_xy = center_xy.copy()
            self.last_call_center_angle = center_angle
        else:
            old_angle = self.last_call_center_angle
            inv_rotate_old = np.array([[np.cos(old_angle), np.sin(old_angle)], [-np.sin(old_angle), np.cos(old_angle)]], dtype=np.float32)
            physical_old_out = self.last_model_output.copy()
            physical_old_out[:, 1] = -physical_old_out[:, 1]
            global_traj = np.matmul(physical_old_out, inv_rotate_old) + self.last_call_center_xy
            current_local_traj = np.matmul(global_traj - center_xy, rotate_mat)
            current_local_traj[:, 1] = -current_local_traj[:, 1]
            out = current_local_traj
            if self.step % 2 == 0:
                pass
        max_traj_dist = np.max(np.linalg.norm(out, axis=1))
        ego_speed_val = tick_data['speed'].item()
        if max_traj_dist < 0.5 and ego_speed_val < 0.1 and (traffic_name != 'RED'):
            self._dead_traj_count += 1
        else:
            self._dead_traj_count = 0
        if self._dead_traj_count >= 2:
            cl_arr = np.array(current_lane_centerline)
            if len(cl_arr) >= 2:
                forward_dir = cl_arr[-1, :2] - cl_arr[0, :2]
                if np.linalg.norm(forward_dir) < 0.1:
                    forward_dir = np.array([1.0, 0.0])
            else:
                forward_dir = np.array([1.0, 0.0])
            forward_dir = forward_dir / (np.linalg.norm(forward_dir) + 1e-08)
            num_pts = out.shape[0]
            distances = np.linspace(0.5, num_pts * 3.5, num_pts)
            rescue_traj = distances[:, None] * forward_dir[None, :]
            rescue_traj[:, 1] = -rescue_traj[:, 1]
            out = rescue_traj
            pass
        pass
        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(out, tick_data['speed'], center_xy)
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

    def draw_single_line(self, img, coords, color, thickness=3):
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
