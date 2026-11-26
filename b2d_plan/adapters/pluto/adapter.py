from __future__ import annotations
import math
import copy
import numpy as np
from ..base import PlannerContext, reflect_xy, rh_pose
from .features import PlutoRecipe
from .normalization import normalize_pluto


class PlutoAdapter(PlannerContext, PlutoRecipe):
    """PLUTO feature dictionary, ready for upstream PlutoFeature(data=...)."""
    def __init__(self, *, cost_maps=True, radius=120.0):
        self.cost_maps = cost_maps
        self.configured_radius = radius

    def __call__(self, record):
        self.bind(record)
        idx=record.index;actors=record.actors;j=actors['ego_index'];state_values=record.ego_state
        pose=rh_pose(record);yaw=pose[2];yaw_rate=0.0
        if idx:
            previous=self.scene.observation(idx-1).ego
            yaw_rate=(yaw+previous.yaw)/self.scene.frame_interval
        state=np.array([pose[0],pose[1],yaw,state_values['speed'],
                        state_values['acceleration'][2],state_values['steer'],yaw_rate],dtype=np.float64)
        agents,tokens,polygons=self.pluto_agents()
        static=self.get_static(idx)
        from b2d_plan.scene_pipeline.enums import TrafficLightStatusType
        self.tls={k:TrafficLightStatusType.RED for k,v in record.lane_rules.items()
                  if v['traffic_light_state']=='RED'}
        xy=reflect_xy(actors['center'][j,-1,:2])
        maps=self.get_map_features(xy)
        future=self.trajectory[idx:min(len(self.trajectory),idx+81)] if record.include_targets else []
        data={'current_state':state,'agent':agents,'agent_tokens':tokens,
              'static_objects':static,'map':maps,'reference_line':self._get_reference_line_feature(xy,future)}
        if self.cost_maps and record.include_targets:
            data['cost_maps']=self.build_cost_maps(agents,polygons,yaw,state[:2])
        data=normalize_pluto(None,data,first_time=True,radius=self.radius)
        # The native normalizer creates supervision and retains the full time axis.
        # Remove future observations from the network input; keep them as labels.
        target={'agent_target':data['agent'].pop('target'),
                'agent_future_valid_mask':data['agent']['valid_mask'][:,21:].copy(),
                'reference_future_projection':data['reference_line'].pop('future_projection'),
                'agent_future_fields':{k:data['agent'][k][:,21:].copy() for k in
                                       ['position','heading','velocity','shape','valid_mask']}}
        if 'cost_maps' in data:target['cost_maps']=data.pop('cost_maps')
        for key in ['position','heading','velocity','shape','valid_mask']:
            data['agent'][key]=data['agent'][key][:,:21]
        return {'inputs':data,'targets':target if record.include_targets else {},
                'format':'pluto_numpy'}

    @staticmethod
    def training_features(sample):
        """Reconstruct the original normalized PlutoFeature dictionary for its trainer."""
        if not sample['targets']:
            raise ValueError('Training features require a sample with targets.')
        data=copy.deepcopy(sample['inputs']);targets=sample['targets']
        for key,value in targets['agent_future_fields'].items():
            data['agent'][key]=np.concatenate([data['agent'][key],value],axis=1)
        data['agent']['target']=targets['agent_target'].copy()
        data['reference_line']['future_projection']=targets['reference_future_projection'].copy()
        if 'cost_maps' in targets:data['cost_maps']=copy.deepcopy(targets['cost_maps'])
        return data
