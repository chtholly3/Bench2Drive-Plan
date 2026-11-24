"""Planner-independent scene records in CARLA's left-handed world coordinates.

Positions, actor histories, map geometry and navigation/route XY use CARLA
left-handed world axes, in metres. Actor yaw is CARLA yaw in radians;
rotation_degrees retains the original degree angles. Actor velocity and derived
acceleration use those world axes. ego_state sensor fields (acceleration,
angular_velocity and theta) retain their annotation conventions, not an assumed
world-frame conversion. Adapters must convert axes, yaw and sensor fields as
required by their models; the shared pipeline does not normalize to ego-local.
There is no actor-count cap. Annotation decompression and parsed observations
are cached per route.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
import gzip
import json
import math
import re
import numpy as np
from .maps import MapStore
from .geometry import get_lane_ids_from_trajectory

_TWO_WHEELERS=('bicycle','bike','gazelle','diamondback','century','ninja','harley','low_rider','yzf','zx125','vespa')
_OPEN_DOORS={'VehicleOpensDoorTwoWays_Town12_Route1196_Weather0':'56761',
             'VehicleOpensDoorTwoWays_Town12_Route1197_Weather1':'45851',
             'VehicleOpensDoorTwoWays_Town12_Route1203_Weather7':'3696'}
_LIGHT_NAMES={0:'RED',1:'GREEN',2:'YELLOW',3:'UNKNOWN'}


def _vec(value, length=3):
    out=np.zeros(length,dtype=np.float64)
    if value is not None:
        a=np.asarray(value,dtype=np.float64).reshape(-1);out[:min(length,len(a))]=a[:length]
    return out


@dataclass
class ActorState:
    id: Any
    actor_class: str
    type_id: str
    position: np.ndarray
    center: np.ndarray
    yaw: float
    rotation_degrees: np.ndarray
    speed: float
    velocity: np.ndarray
    size: np.ndarray
    vertices: np.ndarray
    distance: float
    semantic_category: str
    is_static: bool = False


@dataclass
class TrafficControl:
    id: Any
    kind: str
    type_id: str
    position: np.ndarray
    yaw: float
    vertices: np.ndarray
    trigger_center: np.ndarray
    trigger_yaw: float
    trigger_extent: np.ndarray
    affects_ego: bool
    light_state: str = 'UNKNOWN'
    raw_state: int = 3
    lane_ids: tuple = ()


@dataclass
class SceneFrame:
    index: int
    ego: ActorState
    actors: list
    static_objects: list
    traffic_lights: list
    traffic_signs: list
    ego_state: dict
    navigation: dict
    by_id: dict


@dataclass
class ActorSequence:
    """Current IDs associated over the requested timestamps, without top-K."""
    ids: list
    position: np.ndarray
    heading: np.ndarray
    velocity: np.ndarray
    speed: np.ndarray
    size: np.ndarray
    valid_mask: np.ndarray
    observations: list
    current: list
    frame_indices: np.ndarray
    frame_interval: float = 0.1

    @property
    def acceleration(self):
        """Backward velocity difference; invalid adjacent pairs remain zero."""
        out=np.zeros_like(self.velocity)
        dt=np.diff(self.frame_indices)*self.frame_interval
        valid=self.valid_mask[:,1:] & self.valid_mask[:,:-1] & (dt[None,:]>0)
        diff=(self.velocity[:,1:]-self.velocity[:,:-1])/np.maximum(dt[None,:,None],1e-9)
        out[:,1:]=np.where(valid[:,:,None],diff,0.0)
        return out

    def as_dict(self):
        return {'ids':self.ids,'category':[a.semantic_category for a in self.current],
                'actor_class':[a.actor_class for a in self.current],
                'type_id':[a.type_id for a in self.current], 'position':self.position,
                'heading':self.heading,'velocity':self.velocity,'speed':self.speed,
                'acceleration':self.acceleration,'size':self.size,'valid_mask':self.valid_mask,'frame_indices':self.frame_indices,
                'coordinate_frame':'carla_world_lh','heading_unit':'radians'}


@dataclass
class SceneRecord:
    scene: 'ScenePipeline'
    index: int
    frame_data: SceneFrame
    history: ActorSequence
    map_elements: dict
    route_lane_ids: list
    lane_rules: dict
    include_targets: bool = False
    _future: Optional[ActorSequence] = field(default=None,repr=False)

    @property
    def maps(self):return self.scene.maps
    @property
    def ego_pose(self):
        a=self.frame_data.ego
        return np.array([a.position[0],a.position[1],a.yaw])
    @property
    def ego_state(self):return self.frame_data.ego_state
    @property
    def actors(self):return self.history.as_dict()
    @property
    def static_objects(self):return self.frame_data.static_objects
    @property
    def navigation(self):return self.frame_data.navigation
    @property
    def traffic_controls(self):
        return {'traffic_lights':self.frame_data.traffic_lights,
                'traffic_signs':self.frame_data.traffic_signs,'lane_rules':self.lane_rules}

    def raw_annotation(self):
        """Explicit escape hatch for an unusual planner; baseline adapters do not use it."""
        return self.scene.annotation(self.index)

    def actor_future(self,steps=80):
        if not self.include_targets:raise ValueError('Future labels require include_targets=True.')
        if self._future is None or self._future.position.shape[1]!=steps:
            self._future=self.scene.actor_sequence(self.frame_data.actors,
                           np.arange(self.index+1,self.index+1+steps))
        return self._future

    def targets(self,steps=80):
        """Canonical world-LH ego labels; adapters perform model-specific transforms."""
        future=self.actor_future(steps);j=future.ids.index(self.frame_data.ego.id)
        values=np.concatenate([future.position[j,:,:2],future.heading[j,:,None]],axis=-1).copy()
        valid=future.valid_mask[j].copy()
        if valid.any():values[np.flatnonzero(valid)[-1]+1:]=values[np.flatnonzero(valid)[-1]]
        return {'trajectory':values,'valid_mask':valid,'coordinate_frame':'carla_world_lh'}


class ScenePipeline:
    def __init__(self,annotations,maps:MapStore,*,scenario_name,route_world=None,
                 history_steps=21,radius=120.0,frame_interval=0.1):
        self._annotations=annotations;self.maps=maps;self.scenario_name=scenario_name
        self.history_steps=history_steps;self.radius=radius;self.frame_interval=frame_interval
        if not len(annotations):raise ValueError('No scene annotations were supplied.')
        self.annotation=lru_cache(maxsize=128)(self._read_annotation)
        self.observation=lru_cache(maxsize=128)(self._parse_observation)
        self._stationary_cache={}
        # Route-level initialization only; all actor history arrays are built in frame().
        poses=[]
        for i in range(len(self)):
            a=next(a for a in self.annotation(i)['bounding_boxes'] if a['class']=='ego_vehicle')
            poses.append([a['location'][0],a['location'][1],math.radians(a['rotation'][2])])
        self.ego_trajectory=np.asarray(poses)
        self.route_is_demonstration=route_world is None
        self.route_world=np.asarray(self.ego_trajectory if route_world is None else route_world)
        if self.route_world.ndim!=2 or self.route_world.shape[1]<2:
            raise ValueError('route_world must be world CARLA XY points, optionally with yaw radians.')
        self.route_lane_ids=get_lane_ids_from_trajectory(maps.lane_polygons,maps.next_lane,
                                                        self.route_world,maps.lane_tree)

    @classmethod
    def from_directory(cls,route_dir,maps,**kwargs):
        path=Path(route_dir)
        files=sorted((path/'anno').glob('*.json.gz'),key=lambda p:int(p.name.split('.')[0]))
        return cls(files,maps,scenario_name=path.name,**kwargs)

    def __len__(self):return len(self._annotations)

    def _read_annotation(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        item=self._annotations[index]
        if isinstance(item,dict):return item
        with gzip.open(item,'rt',encoding='utf-8') as f:return json.load(f)

    def _parse_observation(self,index):
        anno=self.annotation(index);actors=[];static=[];lights=[];signs=[]
        ego_raw=next(a for a in anno['bounding_boxes'] if a['class']=='ego_vehicle')
        ego_position=_vec(ego_raw['location'])
        for a in anno['bounding_boxes']:
            cls=a['class'];typ=a.get('type_id','');position=_vec(a.get('location'))
            yaw=math.radians(a.get('rotation',[0,0,0])[2]);vertices=np.asarray(a.get('world_cord',[]),dtype=np.float64)
            if cls in ['traffic_light','traffic_sign'] and 'static.prop' not in typ:
                state=int(a.get('state',3)) if cls=='traffic_light' else 3
                center=_vec(a.get('trigger_volume_location',a.get('center',a.get('location'))))
                control=TrafficControl(a.get('id'),cls,typ,position,yaw,vertices,center,
                    math.radians(a.get('trigger_volume_rotation',[0,0,0])[2]),
                    _vec(a.get('trigger_volume_extent')),bool(a.get('affects_ego',False)),
                    _LIGHT_NAMES.get(state,'UNKNOWN'),state,
                    tuple(self.maps.containing_lanes(center[:2])) if cls=='traffic_light' else ())
                (lights if cls=='traffic_light' else signs).append(control);continue
            if cls=='ego_vehicle':category='ego_vehicle'
            elif any(k in typ.lower() for k in _TWO_WHEELERS):category='two_wheeler'
            elif _OPEN_DOORS.get(self.scenario_name)==str(a.get('id')):category='open_door_vehicle'
            elif any(k in typ.lower() for k in ['ambulance','firetruck']):category='emergency_vehicle'
            elif cls=='walker':category='pedestrian'
            elif 'static.prop' in typ or cls in ['static','traffic_cone','barrier','generic_object']:category='static_object'
            else:category='vehicle'
            speed=float(a.get('speed',0.0))
            obj=ActorState(a['id'],cls,typ,position,_vec(a.get('center',position)),yaw,
                   _vec(a.get('rotation')),speed,speed*np.array([math.cos(yaw),math.sin(yaw),0.0]),
                   2*_vec(a.get('extent')),vertices,float(a.get('distance',np.linalg.norm(position-ego_position))),
                   category,a.get('state')=='static')
            if category=='static_object':static.append(obj)
            elif cls in ['ego_vehicle','vehicle','walker','bicycle']:actors.append(obj)
        ego=next(a for a in actors if a.actor_class=='ego_vehicle')
        nav={k:anno[k] for k in ['command_near','command_far','x_command_near','y_command_near','x_command_far','y_command_far'] if k in anno}
        state={'speed':float(anno.get('speed',ego.speed)),'acceleration':_vec(anno.get('acceleration')),
               'steer':float(anno.get('steer',0.0)),'angular_velocity':_vec(anno.get('angular_velocity')),
               'theta':float(anno.get('theta',0.0))}
        return SceneFrame(index,ego,actors,static,lights,signs,state,nav,{a.id:a for a in actors})

    def actor_sequence(self,current,indices):
        n,h=len(current),len(indices);position=np.zeros((n,h,3));heading=np.zeros((n,h))
        velocity=np.zeros((n,h,3));speed=np.zeros((n,h));size=np.zeros((n,h,3));valid=np.zeros((n,h),bool)
        observations=[[None]*h for _ in range(n)];ids=[a.id for a in current]
        for t,index in enumerate(indices):
            if not 0<=index<len(self):continue
            frame=self.observation(int(index))
            for j,ident in enumerate(ids):
                a=frame.by_id.get(ident)
                if a is None:continue
                position[j,t]=a.position;heading[j,t]=a.yaw;velocity[j,t]=a.velocity
                speed[j,t]=a.speed;size[j,t]=a.size;valid[j,t]=True;observations[j][t]=a
        return ActorSequence(ids,position,heading,velocity,speed,size,valid,observations,list(current),np.asarray(indices),self.frame_interval)

    def frame(self,index,*,include_targets=False):
        if not include_targets and self.route_is_demonstration:
            raise ValueError('Inference requires an explicit planned route_world in CARLA coordinates.')
        current=self.observation(index)
        history=self.actor_sequence(current.actors,np.arange(index-self.history_steps+1,index+1))
        nearby=self.maps.query(current.ego.position[:2],self.radius)
        rules={k:{'traffic_light_state':'UNKNOWN','traffic_light_id':None,
                  'speed_limit_mps':self.maps.speed_limit.get(k,0.0),
                  'has_speed_limit':self.maps.has_speed_limit.get(k,False)} for k in nearby['lane_ids']}
        for light in current.traffic_lights:
            if light.affects_ego:
                for key in light.lane_ids:
                    if key in rules:rules[key].update(traffic_light_state=light.light_state,traffic_light_id=light.id)
        return SceneRecord(self,index,current,history,nearby,self.route_lane_ids,rules,include_targets)

    def stationary_ids(self,end):
        """Dataset compatibility helper, based on parsed shared observations."""
        if end not in self._stationary_cache:
            first,last={},{}
            for i in range(end):
                for a in self.observation(i).actors:
                    if a.actor_class!='vehicle':continue
                    first.setdefault(a.id,a.position[:2]);last[a.id]=a.position[:2]
            self._stationary_cache[end]={k for k in first if np.linalg.norm(last[k]-first[k])<=1.0}
        return self._stationary_cache[end]


def town_from_name(name):
    match=re.search(r'Town\d+(?:HD)?',name)
    if not match:raise ValueError(f'No town name in {name!r}')
    return match.group()
