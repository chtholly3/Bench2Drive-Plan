"""BEV-RGB and BEV-Mask adapters with their original, distinct rendering recipes."""
from __future__ import annotations
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from b2d_plan._native import raster_mask, raster_rgb


class RasterMap:
    """Lazily read the original road/lane H5 maps without loading a whole town."""
    def __init__(self, path):
        import h5py
        self.path = str(path)
        self.file = h5py.File(path, 'r')
        self.road = self.file['road']
        self.lane = self.file['lane_marking_all']
        self.offset = np.asarray(self.file.attrs['world_offset_in_meters'], dtype=np.float32)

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
        initial,last={},{}
        for t in range(end):
            for a in record.scene.annotation(t)['bounding_boxes']:
                if a['class']!='vehicle':continue
                ident=a['id'];p=np.asarray(a['location'][:2])
                initial.setdefault(ident,p);last[ident]=p
        return {k for k in initial if np.linalg.norm(last[k]-initial[k])<=1.0}

    def _groups(self, anno, scenario, stationary, lib):
        emer,vehicles,doors,obstacles,walkers,green,yellow,red,stops,ego=([] for _ in range(10))
        for a in anno['bounding_boxes']:
            if a['class']=='traffic_light':
                if not a.get('affects_ego'):continue
                lines=lib.get_stopline_from_trigger_volume(a['trigger_volume_location'][:2],
                      a['trigger_volume_rotation'][2],a['trigger_volume_extent'][:2])
                dest={0:red,1:green,2:yellow}.get(a['state'])
                if dest is not None:dest.append(lines)
                continue
            if 'world_cord' not in a:continue
            corners=[(a['world_cord'][i][0],a['world_cord'][i][1]) for i in [0,2,6,4]]
            typ=a.get('type_id','')
            if 'traffic.stop' in typ:stops.append(corners)
            elif a['class']=='walker':walkers.append(corners)
            elif 'static.prop' in typ:obstacles.append(corners)
            elif a['class']=='ego_vehicle' and self.mode=='rgb':ego.append(corners)
            elif a['class'] in ['ego_vehicle','vehicle']:
                if 'ambulance' in typ or 'firetruck' in typ:emer.append(corners)
                elif lib.is_door(a['id'],scenario):
                    doors.append(lib.add_door_line(a['location'][:2],a['rotation'][2],a['extent'][:2]))
                    vehicles.append(corners)
                elif a['id'] in stationary:obstacles.append(corners)
                else:vehicles.append(corners)
        return (emer,vehicles,doors,obstacles,walkers,green,yellow,red,stops),ego

    def __call__(self, record):
        lib=raster_rgb if self.mode=='rgb' else raster_mask
        anno=record.annotation
        a=next(x for x in anno['bounding_boxes'] if x['class']=='ego_vehicle')
        loc=a['location'][:2];yaw=a['rotation'][2];offset=self.raster_map.offset
        transform=lib._get_warp_transform(loc,yaw,offset)
        def warp(image):
            if lib.check_map_size(image):image,m=lib.prune_map(loc,yaw,image,offset)
            else:image,m=np.asarray(image),transform
            return cv2.warpAffine(np.asarray(image),m,(300,300)).astype(bool)
        road,lane=warp(self.raster_map.road),warp(self.raster_map.lane)
        route=np.zeros((300,300),np.uint8)
        pts=[(anno['x_command_far'],anno['y_command_far']),(anno['x_command_near'],anno['y_command_near'])]
        pts=np.asarray([[lib._world_to_pixel(p,offset)] for p in pts])
        for pt in cv2.transform(pts,transform):
            cv2.circle(route,tuple(int(round(v)) for v in pt[0]),4,1,-1)
        stationary=self._stationary(record)
        queue=deque(maxlen=21);ego=[]
        for t in range(max(0,record.index-20),record.index+1):
            groups,ego=self._groups(record.scene.annotation(t),record.scene.scenario_name,stationary,lib)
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
        return {'inputs':inputs,'targets':record.targets() if record.include_targets else {},
                'format':'bev_'+self.mode,'rendered':image}


class BEVMaskAdapter(RasterAdapter):
    mode='mask'


class BEVRGBAdapter(RasterAdapter):
    mode='rgb'
