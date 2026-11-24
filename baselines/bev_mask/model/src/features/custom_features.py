from __future__ import annotations
import torch
from typing import List, Any, Dict
from nuplan.planning.training.preprocessing.features.abstract_model_feature import AbstractModelFeature

class MyCustomFeature(AbstractModelFeature):
    def __init__(self, data: torch.Tensor):
        # 确保数据是 Tensor
        self.data = data if isinstance(data, torch.Tensor) else torch.tensor(data)
    @classmethod
    def collate(cls, batch: List[MyCustomFeature]) -> MyCustomFeature:
        try:
            data_list = [item.data for item in batch]
            # 监控所有成员的形状
            shapes = [d.shape for d in data_list]
            if len(set(shapes)) > 1:
                print(f"\n[SHAPE CRITICAL] Detected inconsistent shapes: {shapes}")
                # 打印出到底是哪个 index 出了问题
                for i, s in enumerate(shapes):
                    if s != shapes[0]:
                        print(f"Index {i} is the outlier!")
            
            return cls(data=torch.stack(data_list))
        except Exception as e:
            print(f"\n[COLLATE ERROR] Detail: {e}")
            raise e

    # --- 必须实现的抽象方法 ---
    def to_device(self, device: torch.device) -> MyCustomFeature:
        return MyCustomFeature(data=self.data.to(device))

    def to_feature_tensor(self) -> torch.Tensor:
        return self.data

    def unpack(self) -> torch.Tensor:
        return self.data

    @classmethod
    def deserialize(cls, data: Dict[str, Any]) -> MyCustomFeature:
        return cls(data=data["data"])

    def serialize(self) -> Dict[str, Any]:
        return {"data": self.data}
    
    # 为了保险，显式覆盖掉基类的 to 方法
    def to(self, *args: Any, **kwargs: Any) -> MyCustomFeature:
        self.data = self.data.to(*args, **kwargs)
        return self