from dataclasses import dataclass
import torch
from nuplan.planning.training.preprocessing.features.abstract_model_feature import AbstractModelFeature


@dataclass
class AvailabilityMask(AbstractModelFeature):
    """Standard nuPlan feature wrapper for padded trajectory supervision."""
    data:torch.Tensor
    @classmethod
    def collate(cls,batch):return cls(torch.stack([x.data for x in batch]))
    def to_feature_tensor(self):return self
    def to_device(self,device):return type(self)(self.data.to(device))
    def serialize(self):return {'data':self.data}
    @classmethod
    def deserialize(cls,data):return cls(data['data'])
    def unpack(self):return [type(self)(x) for x in self.data]
