from __future__ import annotations
import math
import numpy as np
from ..base import PlannerContext, reflect_xy, rh_pose
from .map_features import DiffusionRecipe


class DiffusionPlannerAdapter(PlannerContext,DiffusionRecipe):
    """Assemble native DP tensors from shared histories, labels and lane rules."""
    def __init__(self,*,agent_num=32,lane_num=70,lane_len=20,route_num=25,static_objects_num=5):
        self.agent_num=agent_num;self.lane_num=lane_num;self.lane_len=lane_len
        self.route_num=route_num;self.static_objects_num=static_objects_num
        self.tls_dict={'RED':[0,0,1,0],'GREEN':[1,0,0,0],'YELLOW':[0,1,0,0],'UNKNOWN':[0,0,0,1]}

    def process_tls(self,index):
        return {k:self.tls_dict[v['traffic_light_state']] for k,v in self.record.lane_rules.items()
                if v['traffic_light_id'] is not None}

    def _agent_features(self, w2e):
        record = self.record; rot = w2e[:3, :3]
        selected = self.selected_actor_indices(self.agent_num)
        past = np.zeros((self.agent_num, 21, 13), np.float32)
        neighbor_future = np.zeros((self.agent_num, 80, 3), np.float32)
        neighbor_mask = np.ones((self.agent_num, 80), bool)
        ego_future = np.zeros((80, 3), np.float32); ego_mask = np.ones(80, bool)
        sequence = record.actors
        onehot = {'emergency_vehicle': [1, 0, 0, 0, 0], 'vehicle': [0, 1, 0, 0, 0],
                  'pedestrian': [0, 0, 1, 0, 0], 'two_wheeler': [0, 0, 0, 1, 0],
                  'open_door_vehicle': [0, 0, 0, 0, 1]}
        def local(sequence, j, t):
            point = np.array([sequence['position'][j, t, 0], -sequence['position'][j, t, 1], 0, 1], np.float32)
            position = w2e @ point; yaw = -float(sequence['heading'][j, t])
            direction = rot @ np.array([np.cos(yaw), np.sin(yaw), 0], np.float32)
            angle = np.arctan2(direction[1], direction[0])
            velocity = rot @ np.array([sequence['speed'][j, t] * math.cos(yaw),
                                       sequence['speed'][j, t] * math.sin(yaw), 0], np.float32)
            return position, angle, velocity
        for i, j in enumerate(selected):
            for t in np.flatnonzero(sequence['valid_mask'][j]):
                p, h, v = local(sequence, j, t)
                size = sequence['size'][j, t]
                category = sequence['category'][j]
                past[i, t] = [p[0], p[1], np.cos(h), np.sin(h), v[0], v[1],
                              size[1], size[0], *onehot[category]]
        if record.include_targets:
            future = record.actor_future()
            for i, j in enumerate([sequence['ego_index']] + selected):
                for t in np.flatnonzero(future['valid_mask'][j]):
                    p, h, _ = local(future, j, t)
                    if i == 0:
                        ego_future[t] = [p[0], p[1], h]; ego_mask[t] = False
                    else:
                        neighbor_future[i - 1, t] = [p[0], p[1], h]; neighbor_mask[i - 1, t] = False
        return past, {'ego_agent_future': ego_future, 'ego_future_mask': ego_mask,
                      'neighbor_agents_future': neighbor_future, 'neighbor_future_mask': neighbor_mask}

    def _static_features(self,w2e):
        result=np.zeros((self.static_objects_num,10),np.float32);candidates=[];rot=w2e[:3,:3]
        for a in self.record.static_objects:
            p=w2e@np.array([a.center[0],-a.center[1],0,1],np.float32)
            soft=any(k in a.type_id.lower() for k in ['warningconstruction','warningaccident','trafficwarning','czone','workzone'])
            candidates.append((int(soft),0 if p[0]>=-5 else 1,float(np.linalg.norm(p[:2])),a,p))
        for i,(soft,_,_,a,p) in enumerate(sorted(candidates,key=lambda x:x[:3])[:self.static_objects_num]):
            direction=rot@np.array([math.cos(-a.yaw),math.sin(-a.yaw),0],np.float32)
            h=np.arctan2(direction[1],direction[0]);category=[1,0,0,0] if soft else [0,1,0,0]
            result[i]=[p[0],p[1],np.cos(h),np.sin(h),a.size[1],a.size[0],*category]
        return result

    def __call__(self,record):
        self.bind(record);pose=rh_pose(record);state=record.ego_state
        w2e=self.world_to_ego_matrix_rh(*pose);rot=w2e[:3,:3]
        yaw=-state['theta'];speed=state['speed']
        velocity=rot@np.array([speed*math.cos(yaw),speed*math.sin(yaw),0],np.float32)
        acceleration=rot@np.array([state['acceleration'][0],-state['acceleration'][1],0],np.float32)
        current=np.array([0,0,1,0,*velocity[:2],*acceleration[:2],state['steer'],-state['angular_velocity'][2]],np.float32)
        history,targets=self._agent_features(w2e)
        lanes,speed,has_speed,route,route_speed,route_has_speed=self.get_map_features(record.index,reflect_xy(record.actors['center'][record.actors['ego_index'],-1,:2]),w2e)
        data={'ego_current_state':current,'neighbor_agents_past':history,'static_objects':self._static_features(w2e),
              'lanes':lanes,'lanes_speed_limit':speed,'lanes_has_speed_limit':has_speed,
              'route_lanes':route,'route_lanes_speed_limit':route_speed,'route_lanes_has_speed_limit':route_has_speed}
        return {'inputs':data,'targets':targets if record.include_targets else {},'format':'diffusion_planner_numpy'}
