"""
Point Transformer for Point Cloud Segmentation
Reference: Zhao et al., "Point Transformer", ICCV 2021

Implements vector self-attention with positional encoding for point clouds.
Uses a U-Net-like encoder-decoder architecture with Point Transformer blocks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def knn_query(xyz, new_xyz, k):
    """
    k-Nearest Neighbors query.
    xyz: [B, N, 3], new_xyz: [B, M, 3]
    Returns: [B, M, k] indices into xyz
    """
    dist = torch.cdist(new_xyz, xyz)  # [B, M, N]
    _, idx = dist.topk(k, dim=-1, largest=False)  # [B, M, k]
    return idx


def index_points(points, idx):
    """
    Index into points tensor.
    points: [B, N, C], idx: [B, M, k]
    Returns: [B, M, k, C]
    """
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, device=points.device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]


class PointTransformerBlock(nn.Module):
    """
    Point Transformer layer with vector self-attention.
    Uses k-NN to define local neighborhoods.
    """

    def __init__(self, dim, k=16):
        super().__init__()
        self.k = k

        # Linear projections for Q, K, V
        self.fc_q = nn.Linear(dim, dim)
        self.fc_k = nn.Linear(dim, dim)
        self.fc_v = nn.Linear(dim, dim)

        # Positional encoding MLP (applied to relative positions)
        self.fc_pos = nn.Sequential(
            nn.Linear(3, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

        # Attention weight MLP (vector attention)
        self.fc_attn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

        # Output projection
        self.fc_out = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, xyz, features):
        """
        xyz: [B, N, 3] coordinates
        features: [B, N, D] input features
        Returns: [B, N, D] output features
        """
        B, N, D = features.shape
        residual = features

        features = self.norm1(features)

        # Compute Q, K, V
        q = self.fc_q(features)  # [B, N, D]
        k = self.fc_k(features)  # [B, N, D]
        v = self.fc_v(features)  # [B, N, D]

        # Find k-nearest neighbors
        knn_idx = knn_query(xyz, xyz, self.k)  # [B, N, k]

        # Gather neighbor K, V, and positions
        k_grouped = index_points(k, knn_idx)    # [B, N, k, D]
        v_grouped = index_points(v, knn_idx)    # [B, N, k, D]
        xyz_grouped = index_points(xyz, knn_idx)  # [B, N, k, 3]

        # Relative positions
        rel_pos = xyz_grouped - xyz.unsqueeze(2)  # [B, N, k, 3]
        pos_enc = self.fc_pos(rel_pos)  # [B, N, k, D]

        # Vector attention: attention = MLP(q - k + pos_enc)
        q_expanded = q.unsqueeze(2).expand_as(k_grouped)  # [B, N, k, D]
        attn = self.fc_attn(q_expanded - k_grouped + pos_enc)  # [B, N, k, D]
        attn = F.softmax(attn, dim=2)  # softmax over neighbors

        # Weighted sum of values + positional encoding
        out = torch.sum(attn * (v_grouped + pos_enc), dim=2)  # [B, N, D]
        out = self.fc_out(out)

        # Residual connection
        out = out + residual

        # FFN with residual
        out = out + self.ffn(self.norm2(out))

        return out


class TransitionDown(nn.Module):
    """
    Downsampling layer: reduces point count via farthest point sampling + local aggregation.
    """

    def __init__(self, in_dim, out_dim, npoint, k=16):
        super().__init__()
        self.npoint = npoint
        self.k = k
        self.mlp = nn.Sequential(
            nn.Linear(in_dim + 3, out_dim),  # +3 for relative xyz
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, xyz, features):
        """
        xyz: [B, N, 3], features: [B, N, D]
        Returns: new_xyz [B, npoint, 3], new_features [B, npoint, D']
        """
        B, N, _ = xyz.shape

        # Farthest point sampling
        fps_idx = self._fps(xyz, self.npoint)  # [B, npoint]
        batch_idx = torch.arange(B, device=xyz.device).unsqueeze(1)
        new_xyz = xyz[batch_idx, fps_idx]  # [B, npoint, 3]

        # kNN grouping
        knn_idx = knn_query(xyz, new_xyz, self.k)  # [B, npoint, k]
        grouped_xyz = index_points(xyz, knn_idx)  # [B, npoint, k, 3]
        grouped_feat = index_points(features, knn_idx)  # [B, npoint, k, D]

        # Relative positions
        rel_xyz = grouped_xyz - new_xyz.unsqueeze(2)  # [B, npoint, k, 3]

        # Concatenate and aggregate
        grouped = torch.cat([rel_xyz, grouped_feat], dim=-1)  # [B, npoint, k, D+3]
        grouped = self.mlp(grouped)  # [B, npoint, k, D']
        new_features = grouped.max(dim=2)[0]  # [B, npoint, D']
        new_features = self.norm(new_features)

        return new_xyz, new_features

    def _fps(self, xyz, npoint):
        """Simple farthest point sampling."""
        B, N, _ = xyz.shape
        device = xyz.device
        centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
        distance = torch.ones(B, N, device=device) * 1e10
        farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
        batch_idx = torch.arange(B, device=device)
        for i in range(npoint):
            centroids[:, i] = farthest
            centroid = xyz[batch_idx, farthest, :].unsqueeze(1)
            dist = torch.sum((xyz - centroid) ** 2, -1)
            distance = torch.min(distance, dist)
            farthest = distance.max(-1)[1]
        return centroids


class TransitionUp(nn.Module):
    """
    Upsampling layer: propagates features from sparse to dense via interpolation.
    """

    def __init__(self, in_dim, skip_dim, out_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim + skip_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, xyz_dense, xyz_sparse, feat_dense, feat_sparse):
        """
        Interpolate sparse features to dense points, concatenate with skip features.
        """
        B, N, _ = xyz_dense.shape
        _, S, _ = xyz_sparse.shape

        if S == 1:
            interp = feat_sparse.repeat(1, N, 1)
        else:
            dist = torch.cdist(xyz_dense, xyz_sparse)  # [B, N, S]
            _, idx = dist.topk(3, dim=-1, largest=False)  # [B, N, 3]
            dist_k = torch.gather(dist, 2, idx)  # [B, N, 3]
            weight = 1.0 / (dist_k + 1e-8)
            weight = weight / weight.sum(dim=-1, keepdim=True)

            gathered = index_points(feat_sparse, idx)  # [B, N, 3, D]
            interp = (gathered * weight.unsqueeze(-1)).sum(dim=2)  # [B, N, D]

        # Skip connection + MLP
        concat = torch.cat([interp, feat_dense], dim=-1)
        out = self.fc(concat)
        out = self.norm(out)

        return out


class PointTransformerSeg(nn.Module):
    """
    Point Transformer segmentation network.
    U-Net architecture: Encoder (downsample + transformer) -> Decoder (upsample + transformer)
    """

    def __init__(self, num_classes=2, in_channels=6):
        super().__init__()
        self.name = "PointTransformer"
        k = 16  # k for kNN

        # Input embedding
        self.input_mlp = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
        )

        # Encoder
        self.enc_block1 = PointTransformerBlock(64, k=k)
        self.down1 = TransitionDown(64, 128, npoint=1024, k=k)

        self.enc_block2 = PointTransformerBlock(128, k=k)
        self.down2 = TransitionDown(128, 256, npoint=256, k=k)

        self.enc_block3 = PointTransformerBlock(256, k=k)
        self.down3 = TransitionDown(256, 512, npoint=64, k=k)

        # Bottleneck
        self.bottleneck = PointTransformerBlock(512, k=k)

        # Decoder
        self.up3 = TransitionUp(512, 256, 256)
        self.dec_block3 = PointTransformerBlock(256, k=k)

        self.up2 = TransitionUp(256, 128, 128)
        self.dec_block2 = PointTransformerBlock(128, k=k)

        self.up1 = TransitionUp(128, 64, 64)
        self.dec_block1 = PointTransformerBlock(64, k=k)

        # Segmentation head
        self.seg_head = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        """
        x: [B, N, C] input point cloud (XYZ + RGB)
        Returns: [B, num_classes, N] per-point predictions
        """
        xyz = x[:, :, :3]  # [B, N, 3]

        # Input embedding
        feat = self.input_mlp(x)  # [B, N, 64]

        # Encoder
        feat1 = self.enc_block1(xyz, feat)  # [B, N, 64]
        xyz2, feat2 = self.down1(xyz, feat1)  # [B, 1024, 128]

        feat2 = self.enc_block2(xyz2, feat2)
        xyz3, feat3 = self.down2(xyz2, feat2)  # [B, 256, 256]

        feat3 = self.enc_block3(xyz3, feat3)
        xyz4, feat4 = self.down3(xyz3, feat3)  # [B, 64, 512]

        # Bottleneck
        feat4 = self.bottleneck(xyz4, feat4)

        # Decoder
        dec3 = self.up3(xyz3, xyz4, feat3, feat4)  # [B, 256, 256]
        dec3 = self.dec_block3(xyz3, dec3)

        dec2 = self.up2(xyz2, xyz3, feat2, dec3)  # [B, 1024, 128]
        dec2 = self.dec_block2(xyz2, dec2)

        dec1 = self.up1(xyz, xyz2, feat1, dec2)  # [B, N, 64]
        dec1 = self.dec_block1(xyz, dec1)

        # Segmentation head
        out = self.seg_head(dec1)  # [B, N, num_classes]
        out = out.transpose(1, 2)  # [B, num_classes, N]

        return out, None  # None for API compatibility
