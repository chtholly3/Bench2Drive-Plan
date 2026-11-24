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
CameraQwenWrapper: 包装 Qwen2.5-1.5B，在 forward 时将 camera token
prepend 到输入序列前面。

数据流:
  input_ids (B, L) + camera_features (B, 1000)
    → text_embeds = embed_tokens(input_ids)       (B, L, 1536)
    → camera_embed = CameraEncoder(camera_features)  (B, 1, 1536)
    → inputs_embeds = [camera_embed | text_embeds]   (B, 1+L, 1536)
    → Qwen model(inputs_embeds) → logits
"""

import torch
import torch.nn as nn
from typing import Optional

from ..extras.constants import IGNORE_INDEX


class CameraQwenWrapper(nn.Module):
    """包装 Qwen 模型，注入 camera token。

    对外接口兼容 HF model，可以直接传给 Trainer。

    Args:
        qwen_model: 已加载的 Qwen2ForCausalLM（可已带 LoRA adapter）
        camera_encoder: CameraEncoder 模块
    """

    def __init__(self, qwen_model: nn.Module, camera_encoder: nn.Module):
        super().__init__()
        self.qwen = qwen_model
        self.camera_encoder = camera_encoder

    # ---- 委托属性，保持 HF 兼容 ----
    @property
    def config(self):
        return self.qwen.config

    @config.setter
    def config(self, value):
        self.qwen.config = value

    @property
    def device(self):
        return next(self.qwen.parameters()).device

    @property
    def dtype(self):
        return next(self.qwen.parameters()).dtype

    def get_input_embeddings(self):
        return self.qwen.get_input_embeddings()

    # ---- 核心 forward ----
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        camera_features: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ):
        """Forward pass。

        有两种模式：
        1. camera_features 不为 None → 注入 camera token（训练模式）
        2. inputs_embeds 不为 None → 直接透传（标准推理/评估模式）
        """
        # 模式 2：标准路径（无 camera features，如 generate 时）
        if inputs_embeds is not None:
            return self.qwen(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
                **kwargs,
            )

        # 模式 1：注入 camera token
        if camera_features is None:
            raise ValueError(
                "camera_features must be provided when inputs_embeds is None. "
                "Either provide camera_features for camera-augmented forward, "
                "or provide inputs_embeds for standard forward."
            )

        # --- Step 1: 获取文本 embeddings ---
        embed_layer = self.get_input_embeddings()
        text_embeds = embed_layer(input_ids)  # (B, L, hidden_dim)

        # --- Step 2: 计算 camera embedding ---
        camera_embed = self.camera_encoder(camera_features)  # (B, 1, hidden_dim)

        # --- Step 3: Prepend camera token ---
        inputs_embeds = torch.cat([camera_embed, text_embeds], dim=1)  # (B, 1+L, hidden_dim)

        # --- Step 4: 调整 attention_mask ---
        # camera token 永远可见（mask = 1）
        bs = attention_mask.shape[0]
        cam_mask = torch.ones(
            bs, 1, dtype=attention_mask.dtype, device=attention_mask.device
        )
        new_attention_mask = torch.cat([cam_mask, attention_mask], dim=1)  # (B, 1+L)

        # --- Step 5: 调整 labels ---
        # camera token 位置不上 loss
        if labels is not None:
            cam_labels = torch.full(
                (bs, 1), IGNORE_INDEX, dtype=labels.dtype, device=labels.device
            )
            new_labels = torch.cat([cam_labels, labels], dim=1)  # (B, 1+L)
        else:
            new_labels = None

        # --- Step 6: Forward 基座模型 ---
        return self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=new_attention_mask,
            labels=new_labels,
            **kwargs,
        )

    # ---- 训练工具方法委托 ----
    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        if hasattr(self.qwen, "gradient_checkpointing_enable"):
            self.qwen.gradient_checkpointing_enable(
                **(gradient_checkpointing_kwargs or {})
            )

    def gradient_checkpointing_disable(self):
        if hasattr(self.qwen, "gradient_checkpointing_disable"):
            self.qwen.gradient_checkpointing_disable()

    def save_pretrained(self, save_directory, **kwargs):
        """保存 Qwen 模型（含 LoRA）+ CameraEncoder 权重。"""
        # 1. 用 save_pretrained 而非 save_model 避免 shared tensor 错误
        # Qwen 2.5 的 embed_tokens 和 lm_head 权重共享，safetensors 默认不允许
        self.qwen.save_pretrained(save_directory, safe_serialization=True, **kwargs)
        # 额外保存 CameraEncoder
        cam_path = f"{save_directory}/camera_encoder.bin"
        torch.save(self.camera_encoder.state_dict(), cam_path)

    def enable_input_require_grads(self):
        """使 input embeddings 可以计算梯度（gradient checkpointing 需要）。"""
        if hasattr(self.qwen, "enable_input_require_grads"):
            self.qwen.enable_input_require_grads()

    # ---- generate 支持 ----
    def generate(self, input_ids=None, attention_mask=None, camera_features=None, **kwargs):
        """生成模式：如果有 camera features，先 prepend 再生成。"""
        if camera_features is not None:
            embed_layer = self.get_input_embeddings()
            text_embeds = embed_layer(input_ids)
            camera_embed = self.camera_encoder(camera_features)
            inputs_embeds = torch.cat([camera_embed, text_embeds], dim=1)

            bs = attention_mask.shape[0]
            cam_mask = torch.ones(
                bs, 1, dtype=attention_mask.dtype, device=attention_mask.device
            )
            attention_mask = torch.cat([cam_mask, attention_mask], dim=1)

            return self.qwen.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                **kwargs,
            )
        else:
            return self.qwen.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs,
            )

    def __getattr__(self, name: str):
        """属性查找：先在 wrapper 自身找，然后委托给 qwen model。"""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.qwen, name)
