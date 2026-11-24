# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Stage 2 CameraEncoder: 包含 ResNet34 backbone，直接处理原始相机图像。

结构（与 Pluto Stage 2 对齐）:
  原始图像 (B, 3, H, W)
    → ResNet34 backbone → (B, 1000)
    → Linear(1000, hidden_dim) → GELU → LayerNorm  [从 Stage 1 加载]
    → gate * token → (B, 1, hidden_dim)

用法:
  # 从 Stage 1 checkpoint 加载投影层权重
  encoder = CameraEncoderStage2(hidden_dim=1536)
  encoder.load_stage1_projection("/path/to/stage1/checkpoint/camera_encoder.bin")
  # ResNet34 从 torchvision pretrained 初始化，Stage 2 训练时解冻
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from typing import Optional


class CameraEncoderStage2(nn.Module):
    """Stage 2: 含 ResNet34 backbone 的 CameraEncoder，处理原始图像。

    Args:
        hidden_dim: LLM 隐藏层维度
        feature_dim: ResNet34 输出维度，固定 1000
        gate_init: gate 初始值（Stage 2 应从 Stage 1 加载，此处为 fallback）
        freeze_backbone: 是否冻结 ResNet34（Stage 2 设为 False）
    """

    def __init__(
        self,
        hidden_dim: int = 1536,
        feature_dim: int = 1000,
        gate_init: float = 0.1,
        freeze_backbone: bool = False,
    ):
        super().__init__()

        # ResNet34 backbone（torchvision pretrained）
        self.backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 投影层（与 Stage 1 结构一致，权重从 Stage 1 加载）
        self.proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.gate = nn.Parameter(torch.tensor(gate_init))

        # 图像预处理（与 Pluto 一致：ImageNet 标准化）
        self.image_transform = transforms.Compose([
            transforms.Resize((256, 900)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def load_stage1_projection(self, checkpoint_path: str):
        """从 Stage 1 的 camera_encoder.bin 加载投影层 + gate 权重。"""
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        # Stage 1 的 key: proj.0.weight, proj.2.weight, gate 等
        # 结构与 Stage 2 的 proj + gate 完全一致
        self.proj.load_state_dict({
            "0.weight": state_dict["proj.0.weight"],
            "0.bias": state_dict["proj.0.bias"],
            "2.weight": state_dict["proj.2.weight"],
            "2.bias": state_dict["proj.2.bias"],
        })
        self.gate.data.copy_(state_dict["gate"])
        print(f"[CameraEncoderStage2] Loaded Stage 1 weights from {checkpoint_path}")
        print(f"  gate = {self.gate.item():.6f}")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            images: (B, 3, H, W) 原始相机图像，已在 collator 中做基础预处理

        Returns:
            camera_token: (B, 1, hidden_dim)
        """
        # ResNet34 提取特征
        feature = self.backbone(images)  # (B, 1000)

        # 投影（Stage 1 学到的权重）
        token = self.proj(feature.float())  # (B, hidden_dim)
        token = token.unsqueeze(1)  # (B, 1, hidden_dim)

        return self.gate * token

    def train(self, mode: bool = True):
        """覆盖 train() 以保持 freeze_backbone 行为。"""
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def set_freeze_backbone(self, freeze: bool):
        """运行时切换 ResNet34 冻结状态。"""
        self.freeze_backbone = freeze
        for param in self.backbone.parameters():
            param.requires_grad = not freeze
        if freeze:
            self.backbone.eval()
