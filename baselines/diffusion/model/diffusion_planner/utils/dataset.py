import os
from torch.utils.data import Dataset

from diffusion_planner.utils.train_utils import openjson, opendata

class DiffusionPlannerData(Dataset):
    def __init__(self, data_dir, data_list, past_neighbor_num, predicted_neighbor_num, future_len):
        self.data_dir = data_dir
        self.data_list = openjson(data_list)
        self._past_neighbor_num = past_neighbor_num
        self._predicted_neighbor_num = predicted_neighbor_num
        self._future_len = future_len

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):

        data = opendata(os.path.join(self.data_dir, self.data_list[idx]))

        ego_current_state = data['ego_current_state']
        ego_agent_future = data['ego_agent_future']
        ego_future_mask = data['ego_future_mask']

        neighbor_agents_past = data['neighbor_agents_past'][:self._past_neighbor_num]
        neighbor_agents_future = data['neighbor_agents_future'][:self._predicted_neighbor_num]
        neighbor_future_mask = data['neighbor_future_mask'][:self._predicted_neighbor_num]

        lanes = data['lanes']
        lanes_speed_limit = data['lanes_speed_limit']
        lanes_has_speed_limit = data['lanes_has_speed_limit']

        route_lanes = data['route_lanes']
        route_lanes_speed_limit = data['route_lanes_speed_limit']
        route_lanes_has_speed_limit = data['route_lanes_has_speed_limit']

        static_objects = data['static_objects']
        # 10Hz
        data = {
            "ego_current_state": ego_current_state, # (10, ) (x, y, cos(h), sin(h), vx, vy, ax, ay, steer, yaw_rate)
            "ego_future_gt": ego_agent_future, # (80, 3) (x, y, heading)
            "ego_future_mask": ego_future_mask, # (80, ) True means invalid padded future
            "neighbor_agents_past": neighbor_agents_past, # (agent_num=32, 21, 13) (x, y, cos, sin, vx, vy, width, length, type(5))
            "neighbors_future_gt": neighbor_agents_future, # (32, 80, 3) (x, y, heading)
            "neighbor_future_mask": neighbor_future_mask, # (32, 80) True means invalid padded future
            "lanes": lanes, # (lane_num=70, lane_len=20, 14) (x,y, dx,dy, x_left-x, y_left-y, x_right-x, y_right-y, traffic(4), lane_type(2))
            "lanes_speed_limit": lanes_speed_limit, # (70, 1)
            "lanes_has_speed_limit": lanes_has_speed_limit, # (70, 1)
            "route_lanes": route_lanes, # (route_num=25, 20, 12)
            "route_lanes_speed_limit": route_lanes_speed_limit, # (25, 1)
            "route_lanes_has_speed_limit": route_lanes_has_speed_limit, # (25, 1)
            "static_objects": static_objects, # (static_objects_num=5, 10) (x, y, cos(h), sin(h), width, length, type(4))
        }

        return tuple(data.values())
# type(3)
# vehicle → [1,0,0]
# pedestrian → [0,1,0]
# bicycle → [0,0,1]
# type(4)
# CZONE_SIGN / BARRIER / TRAFFIC_CONE / GENERIC
# [1, 0, 0, 0]/[0, 1, 0, 0]...
# arr_data = [
#   [road_id, {
#       lane_id_1: [ segment_dict, segment_dict, ... ],
#       lane_id_2: [ segment_dict, ... ],
#       "Trigger_Volumes": [ trigger_dict, ... ]   # 可选
#   }],
#   ...
# ]
# carla:
# Red = 0
# Green = 1
# Yellow = 2
# Off = 3
# nuplan
# green  -> [1, 0, 0, 0]
# yellow -> [0, 1, 0, 0]
# red    -> [0, 0, 1, 0]
# unknown-> [0, 0, 0, 1]

# output: [B, P, V_future, 4] batch_size, 1+predicted_neighbor_num, 80, [x,y,cos,sin]
