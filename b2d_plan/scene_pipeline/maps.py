"""Flatten Bench2Drive HD maps once, then share geometry across planner adapters."""
from __future__ import annotations

import copy
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from shapely.geometry import box
from shapely.affinity import scale
from scipy.spatial import cKDTree
from shapely.strtree import STRtree

from b2d_plan.scene_pipeline.geometry import (
    create_lane_polygon, fast_intersection_query_keys, filter_subsets,
    get_keys_for_points_in_polygons, interpolate_polyline,
)
from b2d_plan.scene_pipeline.map_processing import MapRecipe


class MapStore(MapRecipe):
    def __init__(self, *, legacy_repairs=False, speed_limits=None):
        self.legacy_repairs = legacy_repairs
        self.speed_limits_file_path = str(speed_limits) if speed_limits else ''
        self.speed_limit_tree = None
        self.speed_limit_values = None
        self.speed_limit_max_dist = 3.0
        self.lane_info, self.next_lane, self.crs_info = {}, {}, {}
        self.coordinate_frame = 'carla_world_lh'
        self._rh_view = None
        self.speed_limit, self.has_speed_limit = {}, {}

    def filter_segments(self, segments):
        # In Bench2Drive v0.0.3 we observed duplicated and overlapping lane
        # polylines, including shorter copies of longer segments. The original
        # pipeline removed approximate subsets before assembling lane geometry.
        # Bench2Drive v0.0.4 officially fixes duplicated lane points (not a
        # guarantee that every geometry issue is fixed). Enable legacy_repairs
        # when processing the old data or reproducing our v0.0.3 experiments.
        if self.legacy_repairs:
            return filter_subsets(segments)
        return [s for s in segments if len(s) >= 2]

    @classmethod
    def from_npz(cls, path, *, legacy_repairs=False, speed_limits=None, cache_dir=None):
        path = Path(path)
        obj = cls(legacy_repairs=legacy_repairs, speed_limits=speed_limits)
        obj.map_file_path = str(path)
        # The legacy repair algorithm has an RH intermediate; only the returned
        # public MapStore is CARLA LH. Its adapter RH view is cached once.
        obj.coordinate_frame = 'world_rh'
        town = path.name.split('_')[0]
        identity = {'schema': 2, 'path': str(path.resolve()), 'size': path.stat().st_size,
                    'mtime_ns': path.stat().st_mtime_ns, 'legacy_repairs': legacy_repairs}
        speed_file = Path(speed_limits) if speed_limits else None
        if speed_file and speed_file.is_dir():
            speed_file = speed_file / f'{town}_speed_limits.npy'
        identity['speed_limits'] = (str(speed_file.resolve()), speed_file.stat().st_size,
                                    speed_file.stat().st_mtime_ns) if speed_file and speed_file.exists() else None
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        cache = Path(cache_dir) / f'{town}_{key}.pkl' if cache_dir else None
        if cache and cache.exists():
            with cache.open('rb') as f:
                data = pickle.load(f)
            for name in ['lane_info', 'next_lane', 'crs_info', 'speed_limit', 'has_speed_limit']:
                setattr(obj, name, data[name])
            obj._init_speed_limit_lookup(town)
        else:
            obj.process_map_logic(town)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    pickle.dump({k: getattr(obj, k) for k in ['lane_info', 'next_lane', 'crs_info',
                                                            'speed_limit', 'has_speed_limit']}, f)
                tmp.replace(cache)
        obj._reflect_geometry()
        obj.coordinate_frame = 'carla_world_lh'
        obj._build_indexes()
        return obj

    @classmethod
    def from_legacy_cache(cls, path):
        """Read an existing AAmap_cache explicitly; no claim about its source version."""
        with Path(path).open('rb') as f:
            data = pickle.load(f)
        obj = cls(legacy_repairs=True)
        obj.coordinate_frame = 'world_rh'
        for k in ['lane_info', 'next_lane', 'crs_info']:
            setattr(obj, k, data[k])
        obj.has_speed_limit = data.get('has_speed_limit', {k: False for k in obj.lane_info})
        obj.speed_limit = data.get('speed_limit', {k: 0.0 for k in obj.lane_info})
        obj._reflect_geometry()
        obj.coordinate_frame = 'carla_world_lh'
        obj._build_indexes()
        return obj

    def _init_speed_limit_lookup(self, map_id):
        self._rh_view = None
        super()._init_speed_limit_lookup(map_id)
        if self.coordinate_frame == 'carla_world_lh' and self.speed_limit_tree is not None:
            points=self.speed_limit_tree.data.copy();points[:,1]*=-1
            self.speed_limit_tree=cKDTree(points)
        # Legacy geometry caches may predate per-lane speed metadata. Populate
        # it once at map load time, using this view's coordinates and tree.
        if self.speed_limit_tree is not None:
            for key,lines in self.lane_info.items():
                sampled=interpolate_polyline(np.asarray(lines[0].coords),20)
                self.speed_limit[key],self.has_speed_limit[key]=self._lookup_lane_speed_limit(sampled)

    def _reflect_geometry(self):
        self.lane_info={k:[scale(line,xfact=1,yfact=-1,origin=(0,0)) for line in lines]
                        for k,lines in self.lane_info.items()}
        self.crs_info={k:scale(poly,xfact=1,yfact=-1,origin=(0,0)) for k,poly in self.crs_info.items()}
        if self.speed_limit_tree is not None:
            points=self.speed_limit_tree.data.copy();points[:,1]*=-1
            self.speed_limit_tree=cKDTree(points)

    def right_handed(self):
        """Adapter-only view: construct once per loaded map, never once per frame."""
        if self.coordinate_frame == 'world_rh':return self
        if self._rh_view is None:
            view=copy.copy(self);view._rh_view=None
            view._reflect_geometry();view.coordinate_frame='world_rh';view._build_indexes()
            self._rh_view=view
        return self._rh_view

    def _build_indexes(self):
        self.lane_polygons = {k: create_lane_polygon(v[1], v[2]) for k, v in self.lane_info.items()}
        self.lane_tree = STRtree(list(self.lane_polygons.values()))
        self.crs_tree = STRtree(list(self.crs_info.values()))

    def query(self, xy, radius=120.0):
        x, y = xy
        patch = box(x-radius, y-radius, x+radius, y+radius)
        return {'lane_ids': fast_intersection_query_keys(self.lane_polygons, patch, self.lane_tree),
                'crosswalk_ids': fast_intersection_query_keys(self.crs_info, patch, self.crs_tree)}

    def containing_lanes(self, xy):
        return get_keys_for_points_in_polygons([xy], self.lane_polygons, self.lane_tree)[0]
