"""Bind native feature recipes to the common in-memory scene interface."""
from __future__ import annotations

import copy
import io
import json
import numpy as np


class NativeContext:
    def bind(self, record):
        self.record = record
        self.scene = record.scene
        self.log_file_path = self.scene.scenario_name
        self._cache_dir = None  # Caching belongs to the shared pipeline/CLI.
        self._log_file = list(range(len(self.scene) if record.include_targets else record.index+1))
        for field in ['lane_info','next_lane','crs_info','lane_polygons','lane_tree','crs_tree',
                      'speed_limit','has_speed_limit','speed_limit_tree','speed_limit_values',
                      'speed_limit_max_dist']:
            setattr(self, field, getattr(record.maps, field))
        self.radius = self.scene.radius
        self.route_ids = list(record.route_lane_ids)
        self.trajectory = self.scene.ego_trajectory[:len(self._log_file)].tolist()
        self.tls = {}  # Never carry a previous frame's red light into a new sample.
        self.interested_objects_types = ['ego_vehicle','vehicle','walker']
        self.door_open = {'VehicleOpensDoorTwoWays_Town12_Route1196_Weather0':1,
                          'VehicleOpensDoorTwoWays_Town12_Route1197_Weather1':2,
                          'VehicleOpensDoorTwoWays_Town12_Route1203_Weather7':3}.get(self.log_file_path,0)
        return self

    def _open_annotation(self, index, *args, **kwargs):
        if not 0 <= index < len(self._log_file):
            raise IndexError('Annotation outside the allowed input/label window.')
        # Preserve the native JSON reader interface without reopening frame files.
        return io.StringIO(json.dumps(self.scene.annotation(index)))

    def _lookup_lane_speed_limit(self, points):
        return self.record.maps._lookup_lane_speed_limit(points)


def numpy_to_torch(value):
    """Optional conversion; upstream model packages supply batching/collation."""
    import torch
    if isinstance(value,dict):return {k:numpy_to_torch(v) for k,v in value.items()}
    if isinstance(value,np.ndarray):return torch.from_numpy(value)
    return value
