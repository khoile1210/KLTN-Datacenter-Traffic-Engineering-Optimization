#!/usr/bin/env python3
"""
Edge-Aware Multi-Head Graph Attention Network (Pure PyTorch - WP06).

Thiết kế bất biến Topo (Zero-Shot Topology Generalization):
  - Không dùng Raw DPID hay Embedding cố định theo ID nút.
  - Đầu vào:
      * x          : [N, node_in_dim] (5D: tier_norm, cpu_0_1, ram_0_1, tcam_0_1, drop_norm)
      * edge_index : [2, E] (src_idx -> dst_idx có hướng trên đồ thị Switch)
      * edge_attr  : [E, edge_in_dim] (4D: util_0_1, cap_norm, drop_norm, err_norm)
  - Đầu ra:
      * node_emb   : [N, hidden_dim]
      * edge_emb   : [E, edge_hidden_dim]
      * graph_emb  : [hidden_dim] (Global Mean + Max Pooling bất biến số lượng nút N)
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeAwareGATLayer(nn.Module):
    """
    Một lớp Graph Attention tích hợp đặc trưng cạnh e_ij (utilization, capacity, drop, error)
    tính toán hoàn toàn bằng Tensor scatter/index_add của PyTorch (không cần PyG).
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        out_dim_per_head: int,
        num_heads: int = 4,
        dropout: float = 0.05,
        concat: bool = True,
    ):
        super().__init__()
        self.num_heads = int(num_heads)
        self.out_dim_per_head = int(out_dim_per_head)
        self.concat = bool(concat)
        total_head_dim = self.num_heads * self.out_dim_per_head

        self.W_node = nn.Linear(node_in_dim, total_head_dim, bias=False)
        self.W_edge = nn.Linear(edge_in_dim, total_head_dim, bias=False)
        self.W_self = nn.Linear(node_in_dim, total_head_dim if concat else out_dim_per_head, bias=True)

        # Vector chú ý riêng cho từng head trên cặp [h_src || h_dst || e_ij]
        self.att_src = nn.Parameter(torch.empty(self.num_heads, self.out_dim_per_head))
        self.att_dst = nn.Parameter(torch.empty(self.num_heads, self.out_dim_per_head))
        self.att_edge = nn.Parameter(torch.empty(self.num_heads, self.out_dim_per_head))
        self.bias = nn.Parameter(torch.zeros(total_head_dim if concat else out_dim_per_head))

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(total_head_dim if concat else out_dim_per_head)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_node.weight)
        nn.init.xavier_uniform_(self.W_edge.weight)
        nn.init.xavier_uniform_(self.W_self.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        nn.init.xavier_uniform_(self.att_edge)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """
        x          : [N, node_in_dim]
        edge_index : [2, E] (row 0 = src, row 1 = dst -> truyền thông điệp src -> dst)
        edge_attr  : [E, edge_in_dim]
        """
        num_nodes = x.size(0)
        if num_nodes == 0:
            out_d = self.num_heads * self.out_dim_per_head if self.concat else self.out_dim_per_head
            return x.new_zeros((0, out_d))

        h_proj = self.W_node(x).view(num_nodes, self.num_heads, self.out_dim_per_head)
        res_self = self.W_self(x)

        num_edges = edge_index.size(1) if edge_index.numel() > 0 else 0
        if num_edges == 0:
            return self.norm(F.gelu(res_self + self.bias))

        src = edge_index[0] if edge_index.dtype == torch.long else edge_index[0].long()
        dst = edge_index[1] if edge_index.dtype == torch.long else edge_index[1].long()

        e_proj = self.W_edge(edge_attr).view(num_edges, self.num_heads, self.out_dim_per_head)

        # Logit chú ý e_ij = LeakyReLU(a_src^T h_i + a_dst^T h_j + a_edge^T e_ij) / sqrt(d)
        # Tính trước trên [N, H] rồi lập chỉ mục [src]/[dst] thay vì tạo 2 tensor trung gian [E, H, D_h] (bảo toàn 100% giá trị số học)
        score_src_n = (h_proj * self.att_src).sum(dim=-1)          # [N, H]
        score_dst_n = (h_proj * self.att_dst).sum(dim=-1)          # [N, H]
        score_edge = (e_proj * self.att_edge).sum(dim=-1)          # [E, H]
        logits = self.leaky_relu(score_src_n[src] + score_dst_n[dst] + score_edge) * (1.0 / math.sqrt(self.out_dim_per_head))

        # Scatter-Softmax ổn định số theo nút đích dst:
        # Khởi tạo max theo nút đích để tránh exp overflow
        max_per_dst = x.new_full((num_nodes, self.num_heads), -1e9)
        dst_expand = dst.unsqueeze(-1).expand(-1, self.num_heads)
        max_per_dst.scatter_reduce_(0, dst_expand, logits, reduce="amax", include_self=True)
        exp_logits = torch.exp(logits - max_per_dst[dst])

        sum_exp = x.new_zeros((num_nodes, self.num_heads))
        sum_exp.index_add_(0, dst, exp_logits)
        alpha = exp_logits / (sum_exp[dst] + 1e-9)  # [E, H]
        if self.training:
            alpha = self.dropout(alpha)

        # Tổng hợp thông điệp cạnh lân cận về nút đích (kết hợp thông tin cả nút nguồn & cạnh)
        msg = (h_proj[src] + 0.5 * e_proj) * alpha.unsqueeze(-1)  # [E, H, D_h]
        agg = x.new_zeros((num_nodes, self.num_heads, self.out_dim_per_head))
        agg.index_add_(0, dst, msg)

        if self.concat:
            out = agg.reshape(num_nodes, self.num_heads * self.out_dim_per_head)
        else:
            out = agg.mean(dim=1)

        out = self.norm(F.gelu(out + res_self + self.bias))
        return out


class EdgeAwareGAT(nn.Module):
    """
    Mạng GAT 2 tầng mã hóa trạng thái toàn đồ thị Switch-to-Switch.
    """

    def __init__(
        self,
        node_in_dim: int = 5,
        edge_in_dim: int = 6,
        hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.05,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim phải chia hết cho num_heads"
        head_dim = hidden_dim // num_heads

        self.node_in_dim = int(node_in_dim)
        self.edge_in_dim = int(edge_in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)

        edge_enc_dim = max(hidden_dim // 2, 8)
        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in_dim, edge_enc_dim),
            nn.LayerNorm(edge_enc_dim),
            nn.GELU(),
        )

        self.gat1 = EdgeAwareGATLayer(
            node_in_dim=hidden_dim,
            edge_in_dim=edge_enc_dim,
            out_dim_per_head=head_dim,
            num_heads=num_heads,
            dropout=dropout,
            concat=True,
        )
        self.gat2 = EdgeAwareGATLayer(
            node_in_dim=hidden_dim,
            edge_in_dim=edge_enc_dim,
            out_dim_per_head=head_dim,
            num_heads=num_heads,
            dropout=dropout,
            concat=True,
        )

        self.graph_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Trả về:
          - node_emb  : [N, hidden_dim]
          - edge_emb  : [E, hidden_dim // 2]
          - graph_emb : [hidden_dim]
        """
        if node_features.size(0) == 0:
            z_g = node_features.new_zeros((self.hidden_dim,))
            z_n = node_features.new_zeros((0, self.hidden_dim))
            z_e = node_features.new_zeros((0, max(self.hidden_dim // 2, 8)))
            return z_n, z_e, z_g

        h0 = self.node_encoder(node_features)
        if edge_attr.numel() > 0:
            e_emb = self.edge_encoder(edge_attr)
        else:
            e_emb = node_features.new_zeros((0, max(self.hidden_dim // 2, 8)))

        h1 = h0 + self.gat1(h0, edge_index, e_emb)
        h2 = h1 + self.gat2(h1, edge_index, e_emb)

        g_mean = h2.mean(dim=0)
        g_max = h2.max(dim=0).values
        graph_emb = self.graph_proj(torch.cat([g_mean, g_max], dim=-1))
        return h2, e_emb, graph_emb

    def forward_msg_and_edge(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast hot-path cho Actor: chỉ tính h_msg = h2 - h0 và e_emb (bỏ qua graph_proj không dùng)."""
        if node_features.size(0) == 0:
            z_n = node_features.new_zeros((0, self.hidden_dim))
            z_e = node_features.new_zeros((0, max(self.hidden_dim // 2, 8)))
            return z_n, z_e
        h0 = self.node_encoder(node_features)
        if edge_attr.numel() > 0:
            e_emb = self.edge_encoder(edge_attr)
        else:
            e_emb = node_features.new_zeros((0, max(self.hidden_dim // 2, 8)))
        d1 = self.gat1(h0, edge_index, e_emb)
        h1 = h0 + d1
        d2 = self.gat2(h1, edge_index, e_emb)
        return d1 + d2, e_emb
