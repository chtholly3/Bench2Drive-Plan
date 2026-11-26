"""Load prepared samples; never load maps or raw annotations during training."""
from __future__ import annotations
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def read_manifest(path):
    path=Path(path).resolve();data=json.loads(path.read_text())
    names=data['files'] if isinstance(data,dict) else data
    files=[Path(name) if Path(name).is_absolute() else path.parent/name for name in names]
    if not files:raise ValueError(f'Empty cache manifest: {path}')
    missing=[str(f) for f in files if not f.is_file()]
    if missing:raise FileNotFoundError(f'Missing cache file: {missing[0]} ({len(missing)} missing)')
    return files


def tensor(value):
    if isinstance(value,dict):return {k:tensor(v) for k,v in value.items()}
    if isinstance(value,np.ndarray):
        out=torch.from_numpy(value.copy())
        return out.float() if out.dtype==torch.float64 else out
    if isinstance(value,np.number):return torch.tensor(value).float()
    if isinstance(value,tuple) and len(value)==1:return tensor(value[0])
    return value


class CachedSamples(Dataset):
    def __init__(self,manifest,expected_format=None):
        self.files=read_manifest(manifest);self.expected_format=expected_format
    def __len__(self):return len(self.files)
    def __getitem__(self,index):
        path=self.files[index]
        if path.suffix=='.npz':
            from b2d_plan.adapters.raster.cache import load_sample
            sample=load_sample(path)
        else:
            with path.open('rb') as f:sample=pickle.load(f)
        if self.expected_format and sample['format']!=self.expected_format:
            raise ValueError(f'{self.files[index]}: expected {self.expected_format}, got {sample["format"]}')
        if not sample['targets']:raise ValueError('Training requires preprocessing with --include-targets.')
        return sample


class PlutoCacheDataset(CachedSamples):
    def __init__(self,manifest):super().__init__(manifest,'pluto_numpy')
    def __getitem__(self,index):
        from b2d_plan.adapters.pluto import PlutoAdapter
        from src.features.pluto_feature import PlutoFeature
        sample=super().__getitem__(index)
        data=tensor(PlutoAdapter.training_features(sample))
        return {'feature':PlutoFeature(data=data)}, {}, []


class RasterCacheDataset(CachedSamples):
    def __init__(self,manifest,planner):super().__init__(manifest,planner)
    def __getitem__(self,index):
        from nuplan.planning.training.preprocessing.features.raster import Raster
        from nuplan.planning.training.preprocessing.features.trajectory import Trajectory
        from .mask_feature import AvailabilityMask
        sample=super().__getitem__(index);targets=sample['targets']
        return {'raster':Raster(data=tensor(sample['inputs']['raster']))}, {
            'trajectory':Trajectory(data=tensor(targets['trajectory'])),
            'availability_mask':AvailabilityMask(data=tensor(targets['valid_mask']).float())},[]


class DiffusionCacheDataset(CachedSamples):
    def __init__(self,manifest,past_neighbor_num=32,predicted_neighbor_num=10,future_len=80):
        super().__init__(manifest,'diffusion_planner_numpy')
        self.past_neighbor_num=past_neighbor_num;self.predicted_neighbor_num=predicted_neighbor_num;self.future_len=future_len
    def __getitem__(self,index):
        sample=super().__getitem__(index);x=sample['inputs'];y=sample['targets'];P=self.predicted_neighbor_num;T=self.future_len
        # Exact tuple order used by the upstream Diffusion Planner train_epoch.
        return tuple(tensor(v) for v in [x['ego_current_state'],y['ego_agent_future'][:T],y['ego_future_mask'][:T],
            x['neighbor_agents_past'][:self.past_neighbor_num],y['neighbor_agents_future'][:P,:T],y['neighbor_future_mask'][:P,:T],
            x['lanes'],x['lanes_speed_limit'],x['lanes_has_speed_limit'],x['route_lanes'],
            x['route_lanes_speed_limit'],x['route_lanes_has_speed_limit'],x['static_objects']])
