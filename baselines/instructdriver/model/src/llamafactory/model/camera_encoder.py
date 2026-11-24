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
CameraEncoder: 将预提取的 ResNet34 特征（1000-dim）投影到 LLM 的 hidden_dim，
生成 1 个 camera token，结构与 Pluto 的 CameraEncoder 对齐。

Pluto 原版:
    Linear(1000, 128) → GELU → LayerNorm(128) → gate=0.1

Qwen 版本:
    Linear(1000, hidden_dim) → GELU → LayerNorm(hidden_dim) → gate=0.1
"""

import torch
import torch.nn as nn


class CameraEncoder(nn.Module):
    """将预提取的 ResNet34 相机特征投影为 LLM 可用的 token embedding。

    Args:
        feature_dim: ResNet34 输出维度，固定 1000
        hidden_dim: LLM 隐藏层维度（Qwen2.5-1.5B → 1536）
        gate_init: gate 参数初始值，默认 0.1（与 Pluto 对齐）
    """

    def __init__(self, feature_dim: int = 1000, hidden_dim: int = 1536, gate_init: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.gate = nn.Parameter(torch.tensor(gate_init))

    def forward(self, camera_features: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            camera_features: (B, 1000) 预提取的 ResNet34 特征

        Returns:
            camera_token: (B, 1, hidden_dim) 单个 camera token
        """
        # projector: 1000 → hidden_dim
        token = self.proj(camera_features.float())  # (B, hidden_dim)
        token = token.unsqueeze(1)  # (B, 1, hidden_dim)

        # gating: 控制视觉信息强度，训练初期压制噪声
        return self.gate * token
