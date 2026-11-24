from typing import List

import timm
import torch

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType
from nuplan.planning.training.preprocessing.feature_builders.abstract_feature_builder import AbstractFeatureBuilder
from nuplan.planning.training.preprocessing.features.raster import Raster
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory
from nuplan.planning.training.preprocessing.target_builders.abstract_target_builder import AbstractTargetBuilder


def convert_predictions_to_trajectory(predictions: torch.Tensor) -> torch.Tensor:
    """
    Convert predictions tensor to Trajectory.data shape
    :param predictions: tensor from network
    :return: data suitable for Trajectory
    """
    num_batches = predictions.shape[0]
    return predictions.view(num_batches, -1, Trajectory.state_size())


class RasterModel(TorchModuleWrapper):
    """
    Wrapper around raster-based CNN model that consumes ego, agent and map data in rasterized format
    and regresses ego's future trajectory.
    """

    def __init__(
        self,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        model_name: str,
        pretrained: bool,
        num_input_channels: int,
        num_features_per_pose: int,
        future_trajectory_sampling: TrajectorySampling,
    ):
        """
        Initialize model.
        :param feature_builders: list of builders for features
        :param target_builders: list of builders for targets
        :param model_name: name of the model (e.g. resnet_50, efficientnet_b3)
        :param pretrained: whether the model will be pretrained
        :param num_input_channels: number of input channel of the raster model.
        :param num_features_per_pose: number of features per single pose
        :param future_trajectory_sampling: parameters of predicted trajectory
        """
        super().__init__(
            feature_builders=feature_builders,
            target_builders=target_builders,
            future_trajectory_sampling=future_trajectory_sampling,
        )
        num_output_features = 240#硬编码
        self._model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, in_chans=num_input_channels)

        # 当 in_chans != 3 时，TIMM 的 adapt_input_conv 会把 3 通道预训练权重
        # 在通道维上重复 ceil(in_chans/3) 次再截断。对于 binary mask 输入，
        # 这种"三种模式循环重复"的初始化比随机初始化更差，因为不同语义通道
        # （road vs vehicle vs walker）被强行分配了相同的初始滤波器。
        # 这里对 conv1 做 Kaiming 重初始化，同时保留 Layer2-4 的预训练权重。
        if pretrained and num_input_channels != 3:
            for n, m in self._model.named_modules():
                if n == 'conv1':
                    torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    break

        mlp = torch.nn.Linear(in_features=self._model.num_features, out_features=num_output_features)

        if hasattr(self._model, 'classifier'):
            self._model.classifier = mlp
        elif hasattr(self._model, 'fc'):
            self._model.fc = mlp
        else:
            raise NameError('Expected output layer named "classifier" or "fc" in model')

    def forward(self, features: FeaturesType) -> TargetsType:
        """
        Predict
        :param features: input features containing
                        {
                            "raster": Raster,
                        }
        :return: targets: predictions from network
                        {
                            "trajectory": Trajectory,
                        }
        """
        raster: Raster = features["raster"]
        #         # 打印数据设备
        # print(f"Raster data device: {raster.data.device}")
        # print(f"Model device: {next(self._model.parameters()).device}")
        x=raster.data
        x = x.to(
            device=next(self._model.parameters()).device
        ).float()
        predictions = self._model.forward(x)

        return {"trajectory": Trajectory(data=convert_predictions_to_trajectory(predictions))}