import pytorch_lightning as pl
from torch.utils.data import DataLoader
from nuplan.planning.training.preprocessing.feature_collate import FeatureCollate
from nuplan.planning.training.modeling.types import move_features_type_to_device
from .data import PlutoCacheDataset,RasterCacheDataset


class CachedDataModule(pl.LightningDataModule):
    def __init__(self,planner,train_manifest,val_manifest=None,batch_size=8,num_workers=4):
        super().__init__();self.planner=planner;self.train_manifest=train_manifest;self.val_manifest=val_manifest
        self.batch_size=batch_size;self.num_workers=num_workers
    def _dataset(self,path):
        return PlutoCacheDataset(path) if self.planner=='pluto' else RasterCacheDataset(path,self.planner)
    def setup(self,stage=None):
        if stage in [None,'fit']:self.train_set=self._dataset(self.train_manifest)
        if self.val_manifest:self.val_set=self._dataset(self.val_manifest)
    def train_dataloader(self):
        return DataLoader(self.train_set,batch_size=self.batch_size,shuffle=True,num_workers=self.num_workers,collate_fn=FeatureCollate(),pin_memory=True)
    def val_dataloader(self):
        if not self.val_manifest:return []
        return DataLoader(self.val_set,batch_size=self.batch_size,shuffle=False,num_workers=self.num_workers,collate_fn=FeatureCollate(),pin_memory=True)
    def transfer_batch_to_device(self,batch,device,dataloader_idx):
        return move_features_type_to_device(batch[0],device),move_features_type_to_device(batch[1],device),batch[2]
