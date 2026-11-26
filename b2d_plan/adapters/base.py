"""Model-specific views of shared, already parsed scene records."""
from __future__ import annotations
import numpy as np
from shapely.geometry import Polygon


def reflect_xy(points):
    value=np.asarray(points).copy();value[...,1]*=-1
    return value


def rh_pose(record):
    pose=record.ego_pose.copy();pose[1:]*=-1
    return pose


def local_xy(points,record):
    pose=rh_pose(record);angle=pose[2]
    rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    return (reflect_xy(np.asarray(points)[...,:2])-pose[:2])@rot


def local_targets(record,steps=80):
    source=record.targets(steps);poses=source['trajectory'].copy()
    valid=source['valid_mask'];poses[:,:2]=local_xy(poses[:,:2],record)
    poses[:,2]=-poses[:,2]-rh_pose(record)[2]
    if not valid.any():poses[:]=0
    return {'trajectory':poses,'valid_mask':valid}


class PlannerContext:
    def bind(self,record):
        self.record=record;self.scene=record.scene
        self.log_file_path=self.scene.scenario_name
        maps=record.maps.right_handed()
        for key in ['lane_info','next_lane','crs_info','lane_polygons','lane_tree','crs_tree',
                    'speed_limit','has_speed_limit','speed_limit_tree','speed_limit_values','speed_limit_max_dist']:
            setattr(self,key,getattr(maps,key))
        self.radius=getattr(self,'configured_radius',self.scene.radius)
        self.route_ids=list(record.route_lane_ids)
        self._visible_length=len(self.scene) if record.include_targets else record.index+1
        self.trajectory=self.scene.ego_trajectory[:self._visible_length].copy()
        self.trajectory[:,1:]*=-1;self.trajectory=self.trajectory.tolist()
        self.tls={}
        return self

    def _lookup_lane_speed_limit(self,points):
        return self.record.maps.right_handed()._lookup_lane_speed_limit(points)

    def selected_actor_indices(self, limit=None):
        actors = self.record.actors
        indices = [j for j in range(len(actors['ids'])) if j != actors['ego_index']]
        return sorted(indices, key=lambda j: actors['distance'][j, -1])[:limit]

    def pluto_agents(self, limit=64):
        record = self.record
        actors = record.actors
        indices = [actors['ego_index']] + self.selected_actor_indices(limit)
        future = record.actor_future() if record.include_targets else None
        n, T = len(indices), 101
        position = np.zeros((n, T, 2)); heading = np.zeros((n, T))
        velocity = np.zeros((n, T, 2)); shape = np.zeros((n, T, 2))
        valid = np.zeros((n, T), bool)
        for offset, sequence in [(0, actors), (21, future)]:
            if sequence is None:
                continue
            count = sequence['position'].shape[1]
            sl = slice(offset, offset + count)
            position[:, sl] = reflect_xy(sequence['position'][indices, :, :2])
            heading[:, sl] = -sequence['heading'][indices]
            velocity[:, sl] = reflect_xy(sequence['velocity'][indices, :, :2])
            shape[:, sl] = sequence['size'][indices][:, :, [1, 0]]
            valid[:, sl] = sequence['valid_mask'][indices]
        categories = {'ego_vehicle': 0, 'vehicle': 1, 'pedestrian': 2,
                      'two_wheeler': 3, 'emergency_vehicle': 4, 'open_door_vehicle': 5}
        polygons = []
        for j in indices:
            vertices = actors['vertices'][j][-1]
            polygons.append(Polygon(reflect_xy(vertices[[0, 2, 4, 6], :2]))
                            if len(vertices) >= 8 else None)
        return {'position': position, 'heading': heading, 'velocity': velocity,
                'shape': shape, 'category': np.asarray(
                    [categories[actors['category'][j]] for j in indices], dtype=np.int8),
                'valid_mask': valid}, ['ego'] + [actors['ids'][j] for j in indices[1:]], polygons

    def get_static(self,index):
        items=[a for a in self.record.static_objects if a.actor_class=='traffic_sign' and a.distance<=self.radius]
        positions=np.zeros((len(items),2));heading=np.zeros(len(items));shape=np.zeros((len(items),2));category=np.zeros(len(items))
        for i,a in enumerate(items):
            positions[i]=reflect_xy(a.position[:2]);heading[i]=-a.yaw;shape[i]=a.size[[1,0]]
            category[i]=1 if 'barrier' in a.type_id.lower() else 2 if 'cone' in a.type_id.lower() else 3
        return {'position':positions,'heading':heading,'shape':shape,'category':category,'valid_mask':np.ones(len(items),bool)}


def numpy_to_torch(value):
    import torch
    if isinstance(value,dict):return {k:numpy_to_torch(v) for k,v in value.items()}
    if isinstance(value,np.ndarray):return torch.from_numpy(value)
    if isinstance(value,tuple):return tuple(numpy_to_torch(v) for v in value)
    return value
