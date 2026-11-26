"""BEV-RGB and BEV-Mask adapters with their original, distinct rendering recipes."""
from __future__ import annotations
from collections import deque
from pathlib import Path
from ..base import local_targets
import cv2
import numpy as np
from . import mask_geometry as raster_mask, rgb_geometry as raster_rgb


class RasterMap:
    """Lazily read the original road/lane H5 maps without loading a whole town."""
    def __init__(self, path):
        import h5py
        self.path = str(path)
        self.file = h5py.File(path, 'r')
        self.road = self.file['road']
        self.lane = self.file['lane_marking_all']
        self.offset = np.asarray(self.file.attrs['world_offset_in_meters'], dtype=np.float32)

    @classmethod
    def from_scene_cache(cls, maps, town, cache_dir):
        """Build a town raster once; invalidate it when map geometry changes."""
        import hashlib
        import fcntl
        import os
        import uuid
        from b2d_plan.scene_pipeline.raster_maps import generate_square_map_h5, create_lane_polygon
        geometry=maps.right_handed()
        digest=hashlib.sha256(b'b2d-raster-v1-5ppm-85m-2px')
        for key,lines in sorted(geometry.lane_info.items()):
            digest.update(repr(key).encode())
            for line in lines:digest.update(line.wkb)
        for key,polygon in sorted(geometry.crs_info.items()):
            digest.update(repr(key).encode());digest.update(polygon.wkb)
        directory=Path(cache_dir)/'raster';directory.mkdir(parents=True,exist_ok=True)
        path=directory/f'{town}_{digest.hexdigest()[:20]}.h5'
        # Two processes can request the same town; only one generates the file.
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            if not path.exists():
                temporary=path.with_name(f'{path.stem}.{uuid.uuid4().hex}.tmp.h5')
                try:
                    polygons=[create_lane_polygon(lane[1],lane[2]) for lane in geometry.lane_info.values()]
                    generate_square_map_h5(polygons+list(geometry.crs_info.values()),list(geometry.lane_info.values()),temporary)
                    os.replace(temporary,path)
                finally:
                    if temporary.exists():temporary.unlink()
        return cls(path)

    def close(self):
        self.file.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


class RasterAdapter:
    mode = None
    def __init__(self, raster_map: RasterMap, *, stationary_policy='observed'):
        if stationary_policy not in ['observed','full_log']:
            raise ValueError('stationary_policy must be observed or full_log')
        self.raster_map=raster_map
        self.stationary_policy=stationary_policy

    def _stationary(self, record):
        # Original offline caches classify parked vehicles using the full log.
        # That is training-only; inference must use observed history or simulator
        # static flags, never future actor positions.
        if self.stationary_policy=='full_log' and not record.include_targets:
            raise ValueError('full_log stationary classification is training-only.')
        end=len(record.scene) if self.stationary_policy=='full_log' else record.index+1
        return record.scene.stationary_ids(end)

    def _groups(self,frame,stationary,lib):
        emer,vehicles,doors,obstacles,walkers,green,yellow,red,stops,ego=([] for _ in range(10))
        for light in frame.traffic_lights:
            if not light.affects_ego:continue
            lines=lib.get_stopline_from_trigger_volume(light.trigger_center[:2],np.degrees(light.trigger_yaw),light.trigger_extent[:2])
            target={'RED':red,'GREEN':green,'YELLOW':yellow}.get(light.light_state)
            if target is not None:target.append(lines)
        for sign in frame.traffic_signs:
            if 'traffic.stop' in sign.type_id and len(sign.vertices)>=8:
                stops.append(sign.vertices[[0,2,6,4],:2].tolist())
        for a in frame.actors+frame.static_objects:
            if len(a.vertices)<8:continue
            corners=a.vertices[[0,2,6,4],:2].tolist();category=a.semantic_category
            if category=='pedestrian':walkers.append(corners)
            elif category=='static_object':obstacles.append(corners)
            elif category=='ego_vehicle' and self.mode=='rgb':ego.append(corners)
            elif category=='emergency_vehicle':emer.append(corners)
            elif category=='open_door_vehicle':
                doors.append(lib.add_door_line(a.position[:2],np.degrees(a.yaw),a.size[:2]/2))
                vehicles.append(corners)
            elif a.id in stationary:obstacles.append(corners)
            else:vehicles.append(corners)
        return (emer,vehicles,doors,obstacles,walkers,green,yellow,red,stops),ego

    def __call__(self, record):
        lib=raster_rgb if self.mode=='rgb' else raster_mask
        actors=record.actors;j=actors['ego_index'];nav=record.navigation
        loc=actors['position'][j,-1,:2];yaw=np.degrees(actors['heading'][j,-1]);offset=self.raster_map.offset
        transform=lib._get_warp_transform(loc,yaw,offset)
        def warp(image):
            if lib.check_map_size(image):image,m=lib.prune_map(loc,yaw,image,offset)
            else:image,m=np.asarray(image),transform
            return cv2.warpAffine(np.asarray(image),m,(300,300)).astype(bool)
        road,lane=warp(self.raster_map.road),warp(self.raster_map.lane)
        route=np.zeros((300,300),np.uint8)
        pts=[(nav['x_command_far'],nav['y_command_far']),(nav['x_command_near'],nav['y_command_near'])]
        pts=np.asarray([[lib._world_to_pixel(p,offset)] for p in pts])
        for pt in cv2.transform(pts,transform):
            cv2.circle(route,tuple(int(round(v)) for v in pt[0]),4,1,-1)
        stationary=self._stationary(record)
        queue=deque(maxlen=21);ego=[]
        for t in range(max(0,record.index-20),record.index+1):
            groups,ego=self._groups(record.scene.observation(t),stationary,lib)
            queue.append(groups)
        masks=lib._get_history_masks(transform,queue,offset)
        emer,vehicles,doors,obstacles,walkers,green,yellow,red,stops=masks
        vehicles=[x+y for x,y in zip(vehicles,doors)]
        if self.mode=='mask':
            red_yellow=[x+y for x,y in zip(red,yellow)]
            image=np.stack([road*1,route*1,lane*1,*[v*1 for seq in
                           [vehicles,emer,obstacles,walkers,green,red_yellow,stops] for v in seq]],axis=-1)
            # Native mask dataset consumes CHW float32, with no /255 scaling.
            inputs={'raster':image.astype(np.float32).transpose(2,0,1)}
        else:
            image=np.zeros((300,300,3),np.uint8)
            image[road]=lib.COLOR_ALUMINIUM_5;image[route.astype(bool)]=lib.COLOR_ALUMINIUM_3
            image[lane]=lib.COLOR_MAGENTA
            for seq,color in [(stops,lib.COLOR_YELLOW_2),(green,lib.COLOR_GREEN),
                              (yellow,lib.COLOR_YELLOW),(red,lib.COLOR_RED),(emer,lib.COLOR_RED),
                              (obstacles,lib.COLOR_RED),(vehicles,lib.COLOR_BLUE),(walkers,lib.COLOR_CYAN)]:
                for i,mask in enumerate(seq):image[mask]=lib.tint(color,(20-i)*0.04)
            image[lib._get_mask_from_actor_list(ego,transform,offset)]=lib.COLOR_WHITE
            # Native RGB dataset consumes HWC RGB float32 in [0,1].
            inputs={'raster':image.astype(np.float32)/255.0}
        return {'inputs':inputs,'targets':local_targets(record) if record.include_targets else {},
                'format':'bev_'+self.mode}

    @staticmethod
    def save_sample(sample, path):
        from .cache import save_sample
        return save_sample(sample, path)


class BEVMaskAdapter(RasterAdapter):
    mode='mask'


class BEVRGBAdapter(RasterAdapter):
    mode='rgb'
