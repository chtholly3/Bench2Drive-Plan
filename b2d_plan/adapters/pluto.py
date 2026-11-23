from __future__ import annotations
import math
import copy
import numpy as np
from .base import NativeContext
from b2d_plan._native.pluto import PlutoRecipe
from b2d_plan._native.pluto_normalize import normalize_pluto


class PlutoAdapter(NativeContext, PlutoRecipe):
    """PLUTO feature dictionary, ready for upstream PlutoFeature(data=...)."""
    def __init__(self, *, cost_maps=True):
        self.cost_maps = cost_maps

    def __call__(self, record):
        self.bind(record)
        idx=record.index;anno=record.annotation
        ego=next(a for a in anno['bounding_boxes'] if a['class']=='ego_vehicle')
        yaw=-math.radians(ego['rotation'][2]);yaw_rate=0.0
        if idx:
            prev=next(a for a in self.scene.annotation(idx-1)['bounding_boxes'] if a['class']=='ego_vehicle')
            yaw_rate=(yaw+math.radians(prev['rotation'][2]))/self.scene.frame_interval
        state=np.array([ego['location'][0],-ego['location'][1],yaw,anno['speed'],
                        anno['acceleration'][2],anno['steer'],yaw_rate],dtype=np.float64)
        agents,tokens,polygons=self.get_agent_features(idx)
        static=self.get_static(idx)
        self.process_tls(anno)
        xy=(ego['center'][0],-ego['center'][1])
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
