from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from ..layers.embedding import PointsEncoder
from ..layers.fourier_embedding import FourierEmbedding
from ..layers.mlp_layer import MLPLayer


class DecoderLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, dropout) -> None:
        super().__init__()
        self.dim = dim

        # 消融B：标准自注意力，处理 8 个 Query 之间的全局关系
        self.self_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        # 交叉注意力：Query 去 Memory（包含编码后的环境特征 + 参考线特征）中提取信息
        self.cross_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt,
        memory,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ):
        # 1. Self-Attention (Query 内部交互)
        tgt2 = self.norm1(tgt)
        tgt2 = self.self_attn(tgt2, tgt2, tgt2)[0]
        tgt = tgt + self.dropout1(tgt2)

        # 2. Cross-Attention (Query 从 Memory 提取信息)
        tgt2 = self.norm2(tgt)
        tgt2 = self.cross_attn(
            tgt2, memory, memory, key_padding_mask=memory_key_padding_mask
        )[0]
        tgt = tgt + self.dropout2(tgt2)

        # 3. FFN
        tgt2 = self.norm3(tgt)
        tgt2 = self.ffn(tgt2)
        tgt = tgt + self.dropout3(tgt2)

        return tgt


class PlanningDecoder(nn.Module):
    def __init__(
        self,
        num_mode,
        decoder_depth,
        dim,
        num_heads,
        mlp_ratio,
        dropout,
        future_steps,
        yaw_constraint=False,
        cat_x=False,
    ) -> None:
        super().__init__()

        self.future_steps = future_steps
        self.cat_x = cat_x
        
        # --- 消融B：定义 8 个可学习的固定查询 (Queries) ---
        self.num_queries = 8 
        self.decoder_blocks = nn.ModuleList(
            [
                DecoderLayer(dim, num_heads, mlp_ratio, dropout)
                for _ in range(decoder_depth)
            ]
        )

        # 可学习的 Query 内容和位置编码
        self.q_learnable = nn.Parameter(torch.Tensor(1, self.num_queries, dim))
        self.q_pos = nn.Parameter(torch.Tensor(1, self.num_queries, dim))
        nn.init.normal_(self.q_learnable, std=0.01)
        nn.init.normal_(self.q_pos, std=0.01)

        self.loc_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.yaw_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.vel_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.pi_head = MLPLayer(dim, dim, 1)

    def forward(self, data, enc_data):
        # --- 1. 仅提取环境特征作为 Memory ---
        combined_memory = enc_data["enc_emb"]             # (bs, N, dim)
        combined_mask = enc_data["enc_key_padding_mask"]  # (bs, N)
        bs = combined_memory.shape[0]

        # 【修改】：删除了原本在这里的所有参考线特征提取 (r_feature, r_emb 等) 逻辑

        # --- 2. 生成 Query 并进行交互 ---
        q = self.q_learnable.repeat(bs, 1, 1)
        q_pos = self.q_pos.repeat(bs, 1, 1)

        for blk in self.decoder_blocks:
            # 此时 Query 仅与环境特征交互
            q = blk(q + q_pos, combined_memory, memory_key_padding_mask=combined_mask)

        # --- 3. 动态对齐 R 维输出 (为了不改 Loss 函数，我们依然需要获取 R) ---
        # 即使模型没用到参考线，但 Loss 计算需要知道当前 Batch 有多少条参考线标签
        current_R = data["reference_line"]["position"].shape[1]
        
        if self.num_queries >= current_R:
            q_final = q[:, :current_R, :] 
        else:
            padding = torch.zeros(bs, current_R - self.num_queries, q.shape[-1]).to(q.device)
            q_final = torch.cat([q, padding], dim=1)

        # --- 4. 投影到输出空间 ---
        loc = self.loc_head(q_final).view(bs, current_R, 1, self.future_steps, 2)
        yaw = self.yaw_head(q_final).view(bs, current_R, 1, self.future_steps, 2)
        vel = self.vel_head(q_final).view(bs, current_R, 1, self.future_steps, 2)
        pi = self.pi_head(q_final) 

        traj = torch.cat([loc, yaw, vel], dim=-1)
        return traj, pi