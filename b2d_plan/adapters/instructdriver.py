from __future__ import annotations
from pathlib import Path
import re
import numpy as np
from .base import NativeContext
from b2d_plan._native.language import LanguageRecipe


class InstructDriverAdapter(NativeContext, LanguageRecipe):
    """Original text prompt and optional SFT labels for LlamaFactory."""
    def __init__(self, *, future_horizon=8.0, future_sample_interval=0.5,
                 historical_horizon=2.0, historical_sample_interval=0.5,
                 predict_second=1.0, raw_sample_interval=0.1, accuracy=2):
        self.future_horizon=future_horizon;self.future_sample_interval=future_sample_interval
        self.future_pose_num=int(future_horizon/future_sample_interval)
        self.historical_horizon=historical_horizon;self.historical_sample_interval=historical_sample_interval
        self.historical_pose_num=int(historical_horizon/historical_sample_interval)
        self.predict_second=predict_second;self.raw_sample_interval=raw_sample_interval;self.accuracy=accuracy

    def get_instruction(self):
        text=(Path(__file__).parents[1]/'_native/instruction.txt').read_text()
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
