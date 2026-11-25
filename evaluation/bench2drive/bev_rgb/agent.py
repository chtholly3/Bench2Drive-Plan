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
COLOR_BLACK = (0, 0, 0)
COLOR_RED = (255, 0, 0)
COLOR_GREEN = (0, 255, 0)
COLOR_BLUE = (0, 0, 255)
COLOR_CYAN = (0, 255, 255)
COLOR_MAGENTA = (255, 0, 255)
COLOR_MAGENTA_2 = (255, 140, 255)
COLOR_YELLOW = (255, 255, 0)
COLOR_YELLOW_2 = (160, 160, 0)
COLOR_WHITE = (255, 255, 255)
COLOR_ALUMINIUM_0 = (238, 238, 236)
COLOR_ALUMINIUM_3 = (136, 138, 133)
COLOR_ALUMINIUM_5 = (46, 52, 54)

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
        ev_corners = []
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
                    raise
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
            if 'traffic.stop' in type_id:
                stop_corners.append(corner)
                continue
            if 'walker' in type_id:
                walker_corners.append(corner)
            elif 'static.prop' in type_id:
                static_corners.append(corner)
            elif id == hero_vehicle.id:
                ev_corners.append(corner)
            elif 'vehicle' in type_id:
                if 'ambulance' in type_id or 'firetruck' in type_id:
                    emer_corners.append(corner)
                elif self.current_scenario == 'VehicleOpensDoorTwoWays_1' and (id == 4708 or id == 1746):
                    door_lines.append(tool.add_door_line(location_2d, yaw, extent_2d))
                    vehicle_corners.append(corner)
                else:
                    vehicle_corners.append(corner)
        self._other_vehicle_corners = vehicle_corners
        self._ego_xy = ev_loc
        self._ego_theta = math.radians(ev_rot)
        self._history_queue.append((emer_corners, vehicle_corners, door_lines, static_corners, walker_corners, tl_green_lines, tl_yellow_lines, tl_red_lines, stop_corners))
        emergency_vehicle_masks, vehicle_masks, door_line_masks, obstacle_masks, walker_masks, tl_green_masks, tl_yellow_masks, tl_red_masks, stop_masks = tool._get_history_masks(M_warp, self._history_queue, self._world_offset)
        vehicle_masks = [x + y for x, y in zip(vehicle_masks, door_line_masks)]
        ev_mask = tool._get_mask_from_actor_list(ev_corners, M_warp, self._world_offset)
        image = np.zeros([self._width, self._width, 3], dtype=np.uint8)
        image[road_mask] = COLOR_ALUMINIUM_5
        image[route_mask] = COLOR_ALUMINIUM_3
        image[lane_mask_all] = COLOR_MAGENTA
        h_len = 20
        for ii, mask in enumerate(stop_masks):
            image[mask] = tool.tint(COLOR_YELLOW_2, (h_len - ii) * 0.04)
        for ii, mask in enumerate(tl_green_masks):
            image[mask] = tool.tint(COLOR_GREEN, (h_len - ii) * 0.04)
        for ii, mask in enumerate(tl_yellow_masks):
            image[mask] = tool.tint(COLOR_YELLOW, (h_len - ii) * 0.04)
        for ii, mask in enumerate(tl_red_masks):
            image[mask] = tool.tint(COLOR_RED, (h_len - ii) * 0.04)
        for ii, mask in enumerate(emergency_vehicle_masks):
            image[mask] = tool.tint(COLOR_RED, (h_len - ii) * 0.04)
        for ii, mask in enumerate(obstacle_masks):
            image[mask] = tool.tint(COLOR_RED, (h_len - ii) * 0.04)
        for ii, mask in enumerate(vehicle_masks):
            image[mask] = tool.tint(COLOR_BLUE, (h_len - ii) * 0.04)
        for ii, mask in enumerate(walker_masks):
            image[mask] = tool.tint(COLOR_CYAN, (h_len - ii) * 0.04)
        image[ev_mask] = COLOR_WHITE
        img = image.copy()
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        raster_feature = Raster(data=image_tensor)
        batch_feature = Raster.collate([raster_feature])
        device = 'cuda'
        batch_feature = batch_feature.to_device(device)
        batch_feature = {'raster': batch_feature}
        out = self.model(batch_feature)
        out = out['trajectory'].data[0][:, :2].detach().cpu().numpy()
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
