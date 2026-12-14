"""
PointNet++ for Point Cloud Segmentation
Reference: Qi et al., "PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space", NeurIPS 2017

Implements Multi-Scale Grouping (MSG) variant with Set Abstraction and Feature Propagation layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def square_distance(src, dst):
    """
    Calculate squared Euclidean distance between two point sets.
    src: [B, N, 3], dst: [B, M, 3]
    Returns: [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, dim=-1).unsqueeze(2)
    dist += torch.sum(dst ** 2, dim=-1).unsqueeze(1)
    return dist


def farthest_point_sample(xyz, npoint):
    """
    Farthest Point Sampling.
    xyz: [B, N, 3]
    Returns: [B, npoint] indices
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.ones(B, N, device=device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        distance = torch.min(distance, dist)
        farthest = torch.max(distance, -1)[1]

    return centroids


def index_points(points, idx):
    """
    Index into points tensor.
    points: [B, N, C], idx: [B, S] or [B, S, K]
    Returns: [B, S, C] or [B, S, K, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    Ball query: find all points within radius.
    xyz: [B, N, 3], new_xyz: [B, S, 3]
    Returns: [B, S, nsample] group indices
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long, device=device).view(1, 1, N).repeat(B, S, 1)
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat(1, 1, nsample)
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx


class SetAbstraction(nn.Module):
    """
    PointNet++ Set Abstraction Layer.
    Samples centroids via FPS, groups neighbors via ball query, applies mini-PointNet.
    """

    def __init__(self, npoint, radius, nsample, in_channel, mlp):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample

        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel

    def forward(self, xyz, points):
        """
        xyz: [B, N, 3] coordinates
        points: [B, N, D] features (or None)
        Returns: new_xyz [B, npoint, 3], new_points [B, npoint, D']
        """
        B, N, C = xyz.shape

        # Farthest point sampling
        fps_idx = farthest_point_sample(xyz, self.npoint)
        new_xyz = index_points(xyz, fps_idx)  # [B, npoint, 3]

        # Ball query grouping
        idx = query_ball_point(self.radius, self.nsample, xyz, new_xyz)
        grouped_xyz = index_points(xyz, idx)  # [B, npoint, nsample, 3]
        grouped_xyz_norm = grouped_xyz - new_xyz.unsqueeze(2)  # relative coordinates

        if points is not None:
            grouped_points = index_points(points, idx)  # [B, npoint, nsample, D]
            grouped_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)
        else:
            grouped_points = grouped_xyz_norm

        # Mini-PointNet: [B, npoint, nsample, D] -> [B, D', npoint, nsample]
        grouped_points = grouped_points.permute(0, 3, 1, 2)  # [B, D, npoint, nsample]
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            grouped_points = F.relu(bn(conv(grouped_points)))

        # Max pool over group
        new_points = torch.max(grouped_points, -1)[0]  # [B, D', npoint]
        new_points = new_points.permute(0, 2, 1)  # [B, npoint, D']

        return new_xyz, new_points


class FeaturePropagation(nn.Module):
    """
    PointNet++ Feature Propagation Layer.
    Upsamples features from sparse set to dense set via distance-weighted interpolation.
    """

    def __init__(self, in_channel, mlp):
        super().__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        """
        xyz1: [B, N, 3] dense points
        xyz2: [B, S, 3] sparse points
        points1: [B, N, D1] dense features (skip connection)
        points2: [B, S, D2] sparse features to propagate
        Returns: [B, N, D'] upsampled features
        """
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            dists = square_distance(xyz1, xyz2)  # [B, N, S]
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]  # top-3 nearest

            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm  # [B, N, 3]

            interpolated_points = torch.sum(
                index_points(points2, idx) * weight.unsqueeze(-1), dim=2
            )  # [B, N, D2]

        # Skip connection
        if points1 is not None:
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points

        # MLP
        new_points = new_points.permute(0, 2, 1)  # [B, D, N]
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)))
        new_points = new_points.permute(0, 2, 1)  # [B, N, D']

        return new_points


class PointNet2Seg(nn.Module):
    """PointNet++ segmentation network with SSG (Single-Scale Grouping)."""

    def __init__(self, num_classes=2, in_channels=6):
        super().__init__()
        self.name = "PointNet++"
        extra_feat_channels = in_channels - 3  # RGB channels = 3

        # Encoder (Set Abstraction layers)
        self.sa1 = SetAbstraction(1024, 0.1, 32, 3 + extra_feat_channels, [32, 32, 64])
        self.sa2 = SetAbstraction(256, 0.2, 32, 64 + 3, [64, 64, 128])
        self.sa3 = SetAbstraction(64, 0.4, 32, 128 + 3, [128, 128, 256])
        self.sa4 = SetAbstraction(16, 0.8, 32, 256 + 3, [256, 256, 512])

        # Decoder (Feature Propagation layers)
        self.fp4 = FeaturePropagation(512 + 256, [256, 256])
        self.fp3 = FeaturePropagation(256 + 128, [256, 256])
        self.fp2 = FeaturePropagation(256 + 64, [256, 128])
        self.fp1 = FeaturePropagation(128 + extra_feat_channels, [128, 128, 128])

        # Segmentation head
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, x):
        """
        x: [B, N, C] where C = XYZ + RGB (6)
        Returns: [B, num_classes, N] per-point predictions
        """
        xyz = x[:, :, :3]  # [B, N, 3]
        feat = x[:, :, 3:]  # [B, N, 3] (RGB)

        # Encoder
        l1_xyz, l1_points = self.sa1(xyz, feat)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)

        # Decoder
        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(xyz, l1_xyz, feat, l1_points)

        # Segmentation head
        x = l0_points.permute(0, 2, 1)  # [B, 128, N]
        x = self.drop1(F.relu(self.bn1(self.conv1(x))))
        x = self.conv2(x)  # [B, num_classes, N]

        return x, None  # None for API compatibility (no regularization term)
