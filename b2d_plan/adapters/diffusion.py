from __future__ import annotations
from .base import NativeContext
from b2d_plan._native.diffusion import DiffusionRecipe


class DiffusionPlannerAdapter(NativeContext, DiffusionRecipe):
    """Native B2D Diffusion Planner tensors, including cropped lane features."""
    def __init__(self, *, agent_num=32, lane_num=70, lane_len=20, route_num=25,
                 static_objects_num=5):
        self.agent_num=agent_num;self.lane_num=lane_num;self.lane_len=lane_len
        self.route_num=route_num;self.static_objects_num=static_objects_num
        self.tls_dict={0:[0,0,1,0],1:[1,0,0,0],2:[0,1,0,0],3:[0,0,0,1]}

    def __call__(self, record):
        self.bind(record)
        data=self.build_features(record.index)
        target_keys={'ego_agent_future','ego_future_mask','neighbor_agents_future','neighbor_future_mask'}
        targets={k:data.pop(k) for k in target_keys}
        return {'inputs':data,'targets':targets if record.include_targets else {},
                'format':'diffusion_planner_numpy'}
