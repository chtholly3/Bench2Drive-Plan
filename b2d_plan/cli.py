"""Prepare shared records or native adapter outputs without importing model code."""
from __future__ import annotations
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from .scene_pipeline import MapStore, ScenePipeline, town_from_name


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--route',required=True,type=Path,help='One extracted route directory containing anno/')
    p.add_argument('--maps',type=Path,help='Raw HD-map directory or one NPZ file')
    p.add_argument('--map-cache',type=Path,help='Explicit legacy AAmap_cache PKL, instead of raw maps')
    p.add_argument('--speed-limits',type=Path)
    p.add_argument('--cache-dir',type=Path,help='Cache for newly processed maps (keyed by source and repair flags)')
    p.add_argument('--legacy-map-repairs',action='store_true',help='Enable v0.0.3 duplicate/subset repairs')
    p.add_argument('--adapter',choices=['scene','pluto','diffusion','instructdriver','bev_mask','bev_rgb'],default='scene')
    p.add_argument('--raster-map',type=Path,help='Original town H5 map for the two raster baselines')
    p.add_argument('--route-world',type=Path,help='Planned route in CARLA world LH coordinates, NPY [N,2 or 3]')
    p.add_argument('--include-targets',action='store_true',help='Training only: read future labels; allow offline route extraction')
    p.add_argument('--stationary-policy',choices=['observed','full_log'],default='observed')
    p.add_argument('--frame',type=int,help='Process just this zero-based frame index')
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    if args.stride<1:p.error('--stride must be positive')
    if args.map_cache:
        maps=MapStore.from_legacy_cache(args.map_cache)
        if args.speed_limits:
            maps.speed_limits_file_path=str(args.speed_limits)
            maps._init_speed_limit_lookup(town_from_name(args.route.name))
    elif args.maps:
        raw=args.maps if args.maps.is_file() else args.maps/f'{town_from_name(args.route.name)}_HD_map.npz'
        maps=MapStore.from_npz(raw,legacy_repairs=args.legacy_map_repairs,
                              speed_limits=args.speed_limits,cache_dir=args.cache_dir)
    else:p.error('Supply --maps or --map-cache')
    route=np.load(args.route_world) if args.route_world else None
    scene=ScenePipeline.from_directory(args.route,maps,route_world=route)
    adapter=None;rm=None
    if args.adapter!='scene':
        from .adapters import PlutoAdapter,DiffusionPlannerAdapter,InstructDriverAdapter,BEVMaskAdapter,BEVRGBAdapter,RasterMap
        if args.adapter in ['bev_mask','bev_rgb']:
            if not args.raster_map:p.error('Raster adapters require --raster-map')
            rm=RasterMap(args.raster_map)
            adapter=(BEVMaskAdapter if args.adapter=='bev_mask' else BEVRGBAdapter)(rm,stationary_policy=args.stationary_policy)
        else:adapter={'pluto':PlutoAdapter,'diffusion':DiffusionPlannerAdapter,'instructdriver':InstructDriverAdapter}[args.adapter]()
    args.output.mkdir(parents=True,exist_ok=True)
    indices=[args.frame] if args.frame is not None else range(0,len(scene),args.stride)
    manifest=[]
    try:
        for i in indices:
            r=scene.frame(i,include_targets=args.include_targets)
            if adapter:
                result=adapter(r)
            else:
                lanes={str(k):{'center':np.asarray(maps.lane_info[k][0].coords),
                               'left':np.asarray(maps.lane_info[k][1].coords),
                               'right':np.asarray(maps.lane_info[k][2].coords),
                               'successors':maps.next_lane.get(k,[]),
                               'speed_limit':maps.speed_limit.get(k,0.0),
                               'has_speed_limit':maps.has_speed_limit.get(k,False)} for k in r.map_elements['lane_ids']}
                result={'inputs':{'ego_pose_carla_world':r.ego_pose,'ego_state':r.ego_state,
                                  'actors':r.actors,'static_objects':r.static_objects,
                                  'traffic_controls':r.traffic_controls,'navigation':r.navigation,
                                  'lanes_carla_world':lanes,'route_lane_ids':r.route_lane_ids,
                                  'crosswalks_carla_world':{str(k):np.asarray(maps.crs_info[k].exterior.coords) for k in r.map_elements['crosswalk_ids']}},
                        'targets':r.targets() if args.include_targets else {},'format':'scene_record_v2','coordinate_frame':'carla_world_lh'}
            dest=args.output/f'{i:05d}.pkl'
            with dest.open('wb') as f:pickle.dump(result,f,protocol=4)
            manifest.append(dest.name)
    finally:
        if rm:rm.close()
    (args.output/'manifest.json').write_text(json.dumps({'schema':2,'adapter':args.adapter,
        'route':args.route.name,'include_targets':args.include_targets,'files':manifest},indent=2)+'\n')
    print(f'Wrote {len(manifest)} {args.adapter} samples to {args.output}')


if __name__=='__main__':main()
