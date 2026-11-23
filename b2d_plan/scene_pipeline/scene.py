"""Common per-frame scene records built from Bench2Drive-format annotations.

Positions are metres, yaw is radians. The shared frame is right handed: X=x,
Y=-y and yaw=-CARLA_yaw. Actors keep persistent IDs. Future labels are separate
from model inputs. An online caller supplies current/history annotations plus
its planned route; it must not supply future actor observations as inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import gzip
import json
import math
import re
import numpy as np

from .maps import MapStore
from b2d_plan._native.geometry import get_lane_ids_from_trajectory


@dataclass
class SceneRecord:
    scene: 'ScenePipeline'
    index: int
    ego_pose: np.ndarray
    ego_state: dict
    actors: dict
    static_objects: list
    traffic_rules: list
    navigation: dict
    map_elements: dict
    route_lane_ids: list
    include_targets: bool = False

    @property
    def annotation(self):
        return self.scene.annotation(self.index)

    @property
    def maps(self):
        return self.scene.maps

    def targets(self, steps=80):
        if not self.include_targets:
            raise ValueError('Future labels require include_targets=True.')
        values = np.zeros((steps, 3), dtype=np.float64)
        valid = np.zeros(steps, dtype=bool)
        end = min(len(self.scene), self.index + 1 + steps)
        traj = self.scene.ego_trajectory[self.index + 1:end].copy()
        n = len(traj)
        if n:
            traj[:, :2] = to_ego(traj[:, :2], self.ego_pose)
            traj[:, 2] -= self.ego_pose[2]
            values[:n] = traj
            values[n:] = traj[-1]
            valid[:n] = True
        return {'trajectory': values, 'valid_mask': valid}


def to_ego(xy, ego_pose):
    c, s = np.cos(ego_pose[2]), np.sin(ego_pose[2])
    return (np.asarray(xy) - ego_pose[:2]) @ np.array([[c, -s], [s, c]])


def _pose(actor):
    return [actor['location'][0], -actor['location'][1], -math.radians(actor['rotation'][2])]


def _ego(anno):
    return next(a for a in anno['bounding_boxes'] if a['class'] == 'ego_vehicle')


class ScenePipeline:
    def __init__(self, annotations, maps: MapStore, *, scenario_name, route_world=None,
                 history_steps=21, radius=120.0, frame_interval=0.1):
        self._annotations = annotations
        self.maps = maps
        self.scenario_name = scenario_name
        self.history_steps = history_steps
        self.radius = radius
        self.frame_interval = frame_interval
        if not len(annotations):
            raise ValueError('No scene annotations were supplied.')
        # The recorded ego path is used only for labels and offline route extraction.
        self.ego_trajectory = np.asarray([_pose(_ego(self.annotation(i))) for i in range(len(self))])
        self.route_is_demonstration = route_world is None
        self.route_world = np.asarray(route_world if route_world is not None else self.ego_trajectory)
        if self.route_world.ndim != 2 or self.route_world.shape[1] < 2:
            raise ValueError('route_world must contain world RH XY points (optionally yaw).')
        self.route_lane_ids = get_lane_ids_from_trajectory(
            maps.lane_polygons, maps.next_lane, self.route_world,
            maps.lane_tree)

    @classmethod
    def from_directory(cls, route_dir, maps, **kwargs):
        route_dir = Path(route_dir)
        files = sorted((route_dir / 'anno').glob('*.json.gz'), key=lambda p: int(p.name.split('.')[0]))
        return cls(files, maps, scenario_name=route_dir.name, **kwargs)

    def __len__(self):
        return len(self._annotations)

    @lru_cache(maxsize=128)
    def annotation(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        value = self._annotations[index]
        if isinstance(value, dict):
            return value
        with gzip.open(value, 'rt', encoding='utf-8') as f:
            return json.load(f)

    def frame(self, index, *, include_targets=False):
        if not include_targets and self.route_is_demonstration:
            raise ValueError('Inference requires an explicit planned route_world; recorded future ego poses are labels.')
        anno = self.annotation(index)
        ego = _ego(anno)
        pose = np.asarray(_pose(ego))
        current = [a for a in anno['bounding_boxes'] if a['class'] in ['ego_vehicle','vehicle','walker']]
        ids = [a['id'] for a in current]
        lookup = {ident: i for i, ident in enumerate(ids)}
        n, h = len(ids), self.history_steps
        position = np.zeros((n,h,2));heading = np.zeros((n,h));velocity = np.zeros((n,h,2))
        acceleration = np.zeros((n,h,2));size = np.zeros((n,h,2));valid = np.zeros((n,h),bool)
        for t in range(max(0,index-h+1),index+1):
            tt = t-index+h-1
            for a in self.annotation(t)['bounding_boxes']:
                if a['id'] not in lookup: continue
                j=lookup[a['id']];p=np.asarray(_pose(a))
                position[j,tt]=to_ego(p[:2],pose);heading[j,tt]=p[2]-pose[2]
                speed=float(a.get('speed',0.0));v=speed*np.array([np.cos(p[2]),np.sin(p[2])])
                velocity[j,tt]=to_ego(v+pose[:2],pose)
                size[j,tt]=2*np.asarray(a['extent'])[[0,1]]
                valid[j,tt]=True
        # Pedestrian speed annotations can be zero in v0.0.3; retain raw values
        # for native adapters, but expose a displacement-derived velocity here.
        for j,a in enumerate(current):
            if a['class']=='walker':
                for t in range(1,h):
                    if valid[j,t] and valid[j,t-1]:velocity[j,t]=(position[j,t]-position[j,t-1])/self.frame_interval
            for t in range(1,h):
                if valid[j,t] and valid[j,t-1]:acceleration[j,t]=(velocity[j,t]-velocity[j,t-1])/self.frame_interval
        nav={k:anno[k] for k in ['command_near','command_far','x_command_near','y_command_near','x_command_far','y_command_far'] if k in anno}
        static=[a for a in anno['bounding_boxes'] if a['class']=='traffic_sign' and 'static.prop' in a.get('type_id','')]
        rules=[a for a in anno['bounding_boxes'] if a['class'] in ['traffic_light','traffic_sign'] and 'static.prop' not in a.get('type_id','')]
        return SceneRecord(self,index,pose,{'speed':anno.get('speed',0.0),'acceleration':anno.get('acceleration'),
               'steer':anno.get('steer',0.0),'angular_velocity':anno.get('angular_velocity')},
               {'ids':ids,'category':[a['class'] for a in current],'type_id':[a.get('type_id','') for a in current],
                'position':position,'heading':heading,'velocity':velocity,'acceleration':acceleration,
                'size':size,'valid_mask':valid},static,rules,nav,self.maps.query(pose[:2],self.radius),
               self.route_lane_ids,include_targets)


def town_from_name(name):
    match = re.search(r'Town\d+(?:HD)?', name)
    if not match:raise ValueError(f'No town name in {name!r}')
    return match.group()
