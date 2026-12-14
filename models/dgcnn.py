"""
DGCNN (Dynamic Graph CNN) for Point Cloud Segmentation
Reference: Wang et al., "Dynamic Graph CNN for Learning on Point Clouds", ACM TOG 2019

Uses EdgeConv with dynamic graph construction in feature space.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def knn(x, k):
    """
    k-Nearest Neighbors in feature space.
    x: [B, C, N]
    Returns: [B, N, k] indices
    """
    inner = -2 * torch.matmul(x.transpose(2, 1), x)  # [B, N, N]
    xx = torch.sum(x ** 2, dim=1, keepdim=True)  # [B, 1, N]
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx = pairwise_distance.topk(k=k, dim=-1)[1]  # [B, N, k]
    return idx


def get_graph_feature(x, k=20, idx=None):
    """
    Construct edge features for EdgeConv.
    x: [B, C, N]
    Returns: [B, 2*C, N, k] edge features
    """
    B, C, N = x.shape
    device = x.device

    if idx is None:
        idx = knn(x, k=k)  # [B, N, k]

    idx_base = torch.arange(0, B, device=device).view(-1, 1, 1) * N
    idx = idx + idx_base
    idx = idx.view(-1)

    x = x.transpose(2, 1).contiguous()  # [B, N, C]
    feature = x.view(B * N, -1)[idx, :]
    feature = feature.view(B, N, k, C)

    x = x.view(B, N, 1, C).repeat(1, 1, k, 1)
    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()

    return feature  # [B, 2*C, N, k]


class EdgeConv(nn.Module):
    """EdgeConv block with dynamic graph."""

    def __init__(self, in_channels, out_channels, k=20):
        super().__init__()
        self.k = k
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2),
        )

    def forward(self, x):
        """x: [B, C, N] -> [B, C', N]"""
        feature = get_graph_feature(x, k=self.k)  # [B, 2C, N, k]
        feature = self.conv(feature)  # [B, C', N, k]
        return feature.max(dim=-1)[0]  # [B, C', N]


class DGCNNSeg(nn.Module):
    """DGCNN segmentation network."""

    def __init__(self, num_classes=2, in_channels=6, k=20):
        super().__init__()
        self.name = "DGCNN"
        self.k = k

        self.edge_conv1 = EdgeConv(in_channels, 64, k)
        self.edge_conv2 = EdgeConv(64, 64, k)
        self.edge_conv3 = EdgeConv(64, 128, k)
        self.edge_conv4 = EdgeConv(128, 256, k)

        # Aggregate all EdgeConv outputs
        self.conv_agg = nn.Sequential(
            nn.Conv1d(64 + 64 + 128 + 256, 1024, kernel_size=1, bias=False),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(negative_slope=0.2),
        )

        # Segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv1d(1024 + 64 + 64 + 128 + 256, 512, 1, bias=False),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Dropout(0.5),
            nn.Conv1d(512, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Dropout(0.5),
            nn.Conv1d(256, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(128, num_classes, 1),
        )

    def forward(self, x):
        """
        x: [B, N, C] input point cloud
        Returns: [B, num_classes, N] per-point predictions
        """
        x = x.transpose(1, 2)  # [B, C, N]
        B, C, N = x.shape

        # EdgeConv layers with skip connections
        x1 = self.edge_conv1(x)   # [B, 64, N]
        x2 = self.edge_conv2(x1)  # [B, 64, N]
        x3 = self.edge_conv3(x2)  # [B, 128, N]
        x4 = self.edge_conv4(x3)  # [B, 256, N]

        # Concatenate multi-scale features
        cat_feat = torch.cat([x1, x2, x3, x4], dim=1)  # [B, 512, N]

        # Global feature via aggregation + max pool
        global_feat = self.conv_agg(cat_feat)  # [B, 1024, N]
        global_max = global_feat.max(dim=-1, keepdim=True)[0]  # [B, 1024, 1]
        global_max = global_max.repeat(1, 1, N)  # [B, 1024, N]

        # Concat global + local features
        seg_input = torch.cat([global_max, x1, x2, x3, x4], dim=1)  # [B, 1024+512, N]

        # Segmentation head
        out = self.seg_head(seg_input)  # [B, num_classes, N]

        return out, None  # None for API compatibility
