"""Offline dataset preparation: share each frame across all requested adapters."""
from __future__ import annotations
import argparse,json,pickle
from collections import OrderedDict
from pathlib import Path
from .scene_pipeline import MapStore,ScenePipeline,town_from_name
from .adapters import PlutoAdapter,DiffusionPlannerAdapter,InstructDriverAdapter,BEVMaskAdapter,BEVRGBAdapter,RasterMap


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',required=True,type=Path)
    p.add_argument('--maps',type=Path);p.add_argument('--legacy-map-cache-dir',type=Path)
    p.add_argument('--speed-limits',type=Path);p.add_argument('--raster-map-dir',type=Path)
    p.add_argument('--legacy-map-repairs',action='store_true')
    p.add_argument('--map-cache-dir',type=Path)
    p.add_argument('--split',type=Path,help='JSON with val route names; same route split for every planner')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--planners',default='pluto,diffusion,instructdriver,bev_mask,bev_rgb')
    p.add_argument('--stride',type=int,default=1);p.add_argument('--frame',type=int)
    p.add_argument('--max-routes',type=int)
    p.add_argument('--pluto-radius',type=float,default=120.0)
    p.add_argument('--stationary-policy',choices=['observed','full_log'],default='full_log')
    a=p.parse_args();planners=a.planners.split(',')
    if a.stride<1:p.error('--stride must be positive')
    valid={'pluto','diffusion','instructdriver','bev_mask','bev_rgb'}
    if not set(planners)<=valid:p.error('Unknown planner name')
    if set(planners)&{'bev_mask','bev_rgb'} and not a.raster_map_dir:p.error('Raster planners require --raster-map-dir')
    if not (a.maps or a.legacy_map_cache_dir):p.error('Supply --maps or --legacy-map-cache-dir')
    val=set()
    if a.split:
        split=json.loads(a.split.read_text())
        names=split.get('val',next(iter(split.values()))) if isinstance(split,dict) else split
        val={Path(n.removeprefix('v1/')).name for n in names}
    routes=sorted(x.parent for x in a.data_root.glob('*/anno') if x.is_dir())
    if a.max_routes is not None:routes=routes[:a.max_routes]
    allfiles={name:{'train':[],'val':[]} for name in planners};maps_cache=OrderedDict()
    for route in routes:
        town=town_from_name(route.name)
        if town not in maps_cache:
            if a.legacy_map_cache_dir:
                maps=MapStore.from_legacy_cache(a.legacy_map_cache_dir/f'{town}_HD_map_processed.pkl')
                if a.speed_limits:
                    maps.speed_limits_file_path=str(a.speed_limits);maps._init_speed_limit_lookup(town)
            else:
                maps=MapStore.from_npz(a.maps/f'{town}_HD_map.npz',legacy_repairs=a.legacy_map_repairs,
                                      speed_limits=a.speed_limits,cache_dir=a.map_cache_dir)
            maps_cache[town]=maps
            if len(maps_cache)>2:maps_cache.popitem(last=False)
        maps=maps_cache[town];maps_cache.move_to_end(town)
        scene=ScenePipeline.from_directory(route,maps)
        raster=RasterMap(a.raster_map_dir/f'{town}.h5') if set(planners)&{'bev_mask','bev_rgb'} else None
        adapters={}
        for name in planners:
            adapters[name]={'pluto':lambda:PlutoAdapter(radius=a.pluto_radius),'diffusion':DiffusionPlannerAdapter,
                'instructdriver':InstructDriverAdapter,'bev_mask':lambda:BEVMaskAdapter(raster,stationary_policy=a.stationary_policy),
                'bev_rgb':lambda:BEVRGBAdapter(raster,stationary_policy=a.stationary_policy)}[name]()
        indices=[a.frame] if a.frame is not None else range(0,len(scene),a.stride)
        try:
            for index in indices:
                record=scene.frame(index,include_targets=True)
                for name,adapter in adapters.items():
                    sample=adapter(record);sample.update(schema_version=2,scene=route.name,frame_index=index)
                    dest=a.output/name/route.name/f'{index:05d}.pkl';dest.parent.mkdir(parents=True,exist_ok=True)
                    with dest.open('wb') as f:pickle.dump(sample,f,protocol=4)
                    relative=str(dest.relative_to(a.output/name))
                    allfiles[name]['val' if route.name in val else 'train'].append(relative)
        finally:
            if raster:raster.close()
        print(f'Prepared {route.name}',flush=True)
    for name,split in allfiles.items():
        directory=a.output/name;directory.mkdir(parents=True,exist_ok=True)
        for key,files in split.items():
            (directory/f'{key}_manifest.json').write_text(json.dumps({'schema_version':2,'planner':name,'files':files},indent=2)+'\n')
        print(name,{key:len(files) for key,files in split.items()},flush=True)

if __name__=='__main__':main()
