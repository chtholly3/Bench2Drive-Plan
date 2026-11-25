from typing import Dict, List, cast

import torch

from nuplan.planning.training.modeling.objectives.abstract_objective import AbstractObjective
from nuplan.planning.training.modeling.objectives.scenario_weight_utils import extract_scenario_type_weight
from nuplan.planning.training.modeling.types import FeaturesType, ScenarioListType, TargetsType
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory


class ImitationObjective(AbstractObjective):
    """
    Objective that drives the model to imitate the signals from expert behaviors/trajectories.
    """

    def __init__(self, scenario_type_loss_weighting: Dict[str, float], weight: float = 1.0):
        """
        Initializes the class

        :param name: name of the objective
        :param weight: weight contribution to the overall loss
        """
        self._name = 'imitation_objective'
        self._weight = weight
        self._fn_xy = torch.nn.modules.loss.MSELoss(reduction='none')
        self._fn_heading = torch.nn.modules.loss.L1Loss(reduction='none')
        self._scenario_type_loss_weighting = scenario_type_loss_weighting

    def name(self) -> str:
        """
        Name of the objective
        """
        return self._name

    def get_list_of_required_target_types(self) -> List[str]:
        """Implemented. See interface."""
        return ["trajectory"]

    def compute(self, predictions: FeaturesType, targets: TargetsType, scenarios: ScenarioListType) -> torch.Tensor:
        predicted_trajectory = cast(Trajectory, predictions["trajectory"])
        targets_trajectory = cast(Trajectory, targets["trajectory"])
        
        # --- 新增：获取掩码 ---
        # 假设 mask 形状为 [Batch, Num_poses]，1 表示有效，0 表示无效
        # 如果你没提供，默认全为 1
        mask_wrapper = targets.get("availability_mask")
        if mask_wrapper is not None:
            # 这里的 .data 对应你自定义类里的属性
            availability_mask = mask_wrapper.data 
        else:
            availability_mask = torch.ones_like(targets_trajectory.heading)
        # ---------------------

        # loss_weights = extract_scenario_type_weight(
        #     scenarios, self._scenario_type_loss_weighting, device=predicted_trajectory.xy.device
        # )
        loss_weights = torch.ones(predicted_trajectory.xy.shape[0], device=predicted_trajectory.xy.device)
        # 准备权重广播
        broadcast_loss_weights = loss_weights.view(-1, 1) # [Batch, 1]

        # 1. 计算原始损失 (形状均为 [Batch, Num_poses, 2] 或 [Batch, Num_poses])
        raw_xy_loss = self._fn_xy(predicted_trajectory.xy, targets_trajectory.xy)
        # print("比较",predicted_trajectory.xy[:10],targets_trajectory.xy[:10])
        # print("loss",raw_xy_loss)
        raw_heading_loss = self._fn_heading(predicted_trajectory.heading, targets_trajectory.heading)

        # 2. 应用场景权重和可用性掩码
        # 注意：xy_loss 最后一维是 2 (x,y)，mask 需要扩展维度
        mask_xy = availability_mask.unsqueeze(-1) # [Batch, Num_poses, 1]
        
        weighted_xy_loss = raw_xy_loss * broadcast_loss_weights.unsqueeze(-1) * mask_xy
        weighted_heading_loss = raw_heading_loss * broadcast_loss_weights * availability_mask

        # 3. 计算真正的平均值（只除以有效点的数量，而不是总点数）
        # 如果直接用 torch.mean，分母会包含无效点，导致 Loss 异常偏小
        num_valid_points = availability_mask.sum() + 1e-6 # 防止除零
        
        # 因为 XY 有两列，所以有效元素数是点数的两倍
        total_xy_loss = weighted_xy_loss.sum() / (num_valid_points * 2)
        total_heading_loss = weighted_heading_loss.sum() / num_valid_points
        print("损失",total_xy_loss)
        return self._weight * (total_xy_loss + total_heading_loss)