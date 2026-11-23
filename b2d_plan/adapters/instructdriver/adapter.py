from __future__ import annotations
from pathlib import Path
import re
import numpy as np
from ..base import PlannerContext, reflect_xy
from .prompt import LanguageRecipe


class InstructDriverAdapter(PlannerContext, LanguageRecipe):
    """Original text prompt and optional SFT labels for LlamaFactory."""
    def __init__(self, *, future_horizon=8.0, future_sample_interval=0.5,
                 historical_horizon=2.0, historical_sample_interval=0.5,
                 predict_second=1.0, raw_sample_interval=0.1, accuracy=2):
        self.future_horizon=future_horizon;self.future_sample_interval=future_sample_interval
        self.future_pose_num=int(future_horizon/future_sample_interval)
        self.historical_horizon=historical_horizon;self.historical_sample_interval=historical_sample_interval
        self.historical_pose_num=int(historical_horizon/historical_sample_interval)
        self.predict_second=predict_second;self.raw_sample_interval=raw_sample_interval;self.accuracy=accuracy

    def _frame_scalars(self):
        # Compatibility view used only by the retained text template. These are
        # processed SceneFrame fields, not a raw annotation read.
        frame=self.record.frame_data;a=frame.ego
        return {'bounding_boxes':[{'location':a.position,'rotation':a.rotation_degrees,
                                  'world_cord':a.vertices}],**frame.ego_state}

    def get_agent_features(self,index):
        categories=[];shapes=[];poses=[];velocities=[];predictions=[]
        names={'two_wheeler':'Bicycle','open_door_vehicle':'Vehicle with an open door',
               'emergency_vehicle':'Emergency vehicle','pedestrian':'Walker','vehicle':'Vehicle'}
        for a in self.selected_actors(10):
            categories.append(names[a.semantic_category]);shapes.append(reflect_xy(a.vertices[[0,2,6,4],:2]).tolist())
            p=reflect_xy(a.position[:2]);v=reflect_xy(a.velocity[:2])
            poses.append((p[0],p[1],-a.yaw));velocities.append(tuple(v));predictions.append((p+v*self.predict_second).tolist())
        return categories,shapes,poses,velocities,predictions

    def get_static(self,index):
        categories=[];shapes=[];poses=[]
        for a in self.record.static_objects:
            if a.actor_class!='traffic_sign' or a.distance>30:continue
            category='Barrier' if 'barrier' in a.type_id.lower() else 'Cone' if 'cone' in a.type_id.lower() else 'Obstacle'
            pose=(a.position[0],-a.position[1],-a.yaw)
            categories.append(category);poses.append(pose)
            shapes.append(self.get_rectangle_from_pose(pose,a.size[1],a.size[0]))
        return categories[:5],shapes[:5],poses[:5]

    def get_agent_features2(self,index):
        category,shape,pose,_,_=self.get_agent_features(index)
        sc,ss,sp=self.get_static(index)
        return pose+sp,shape+ss,category+sc

    def process_tls(self,unused=None):
        from b2d_plan.scene_pipeline.enums import TrafficLightStatusType
        self.tls={k:TrafficLightStatusType[v['traffic_light_state']] for k,v in self.record.lane_rules.items()
                  if v['traffic_light_id'] is not None}

    def get_instruction(self):
        text=(Path(__file__).parent/'instruction.txt').read_text()
        return text.format(self.predict_second,self.future_horizon,self.future_pose_num,
                           self.future_sample_interval,self.historical_horizon,
                           self.historical_pose_num,self.predict_second,
                           self.future_pose_num,self.future_pose_num,self.future_pose_num)

    def __call__(self, record):
        self.bind(record)
        self.loc_lane=[None]*len(self.trajectory)
        self.route_ids=self.get_lane_ids_from_trajectory(self.lane_polygons,self.next_lane,
                                                        self.trajectory,self.lane_tree)
        inputs={'instruction':self.get_instruction(),'input':self.get_input_for_iter(record.index)}
        targets={}
        if record.include_targets:
            output,pad_start=self.get_output_iter(record.index)
            targets={'output':output,'traj_pad_start_char':pad_start}
        return {'inputs':inputs,'targets':targets,'format':'llamafactory_alpaca'}

    @staticmethod
    def parse_trajectory(text):
        """Extract the Trajectory section as local RH [x,y,yaw] poses."""
        marker=re.search(r'Trajectory\s*:',text,re.IGNORECASE)
        if not marker:raise ValueError('Generated text has no Trajectory section.')
        triples=re.findall(r'\[\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*\]',text[marker.end():])
        if not triples:raise ValueError('No valid trajectory poses found.')
        arr=np.asarray(triples,dtype=np.float64)
        if not np.isfinite(arr).all():raise ValueError('Non-finite trajectory.')
        return arr
