"""Convert local RH planner outputs into CARLA-world trajectory waypoints."""
import numpy as np


def to_carla_world(trajectory_xy, ego_pose_world_rh):
    xy=np.asarray(trajectory_xy,dtype=np.float64)
    if xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all():
        raise ValueError('Expected a finite [T,2] position trajectory, not displacements.')
    x,y,yaw=ego_pose_world_rh
    c,s=np.cos(yaw),np.sin(yaw)
    world=xy @ np.array([[c,s],[-s,c]])+np.array([x,y])
    world[:,1]*=-1
    return world
