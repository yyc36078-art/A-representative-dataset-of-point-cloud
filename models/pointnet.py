"""
PointNet for Point Cloud Segmentation
Reference: Qi et al., "PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation", CVPR 2017
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TNet(nn.Module):
    """Spatial Transformer Network (T-Net) for input/feature alignment."""

    def __init__(self, k=3):
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        B = x.size(0)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2)[0]  # Global max pooling

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        # Initialize as identity matrix
        iden = torch.eye(self.k, device=x.device).flatten().unsqueeze(0).repeat(B, 1)
        x = x + iden
        x = x.view(-1, self.k, self.k)
        return x


class PointNetEncoder(nn.Module):
    """PointNet encoder with T-Net alignment."""

    def __init__(self, in_channels=6, feature_transform=True):
        super().__init__()
        self.feature_transform = feature_transform

        self.tnet_input = TNet(k=in_channels)

        self.conv1 = nn.Conv1d(in_channels, 64, 1)
        self.conv2 = nn.Conv1d(64, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)

        if feature_transform:
            self.tnet_feat = TNet(k=64)

        self.conv3 = nn.Conv1d(64, 64, 1)
        self.conv4 = nn.Conv1d(64, 128, 1)
        self.conv5 = nn.Conv1d(128, 1024, 1)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(1024)

    def forward(self, x):
        """
        x: [B, C, N] - input point cloud features
        Returns: global_feat [B, 1024], point_feat [B, 1088, N], transforms
        """
        B, C, N = x.shape

        # Input transform
        trans_input = self.tnet_input(x)
        x = torch.bmm(trans_input, x)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        # Feature transform
        trans_feat = None
        if self.feature_transform:
            trans_feat = self.tnet_feat(x)
            x = torch.bmm(trans_feat, x)

        point_feat = x  # [B, 64, N] - per-point features

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))

        # Global feature
        global_feat = torch.max(x, 2)[0]  # [B, 1024]

        # Concatenate global + local features for segmentation
        global_feat_expand = global_feat.unsqueeze(2).repeat(1, 1, N)  # [B, 1024, N]
        concat_feat = torch.cat([point_feat, global_feat_expand], dim=1)  # [B, 1088, N]

        return global_feat, concat_feat, trans_input, trans_feat


class PointNetSeg(nn.Module):
    """PointNet segmentation network."""

    def __init__(self, num_classes=2, in_channels=6):
        super().__init__()
        self.name = "PointNet"
        self.encoder = PointNetEncoder(in_channels=in_channels, feature_transform=True)

        self.conv1 = nn.Conv1d(1088, 512, 1)
        self.conv2 = nn.Conv1d(512, 256, 1)
        self.conv3 = nn.Conv1d(256, 128, 1)
        self.conv4 = nn.Conv1d(128, num_classes, 1)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)
        self.dp1 = nn.Dropout(0.3)

    def forward(self, x):
        """
        x: [B, N, C] - batch of point clouds
        Returns: [B, num_classes, N] - per-point class scores
        """
        x = x.transpose(1, 2)  # [B, C, N]

        global_feat, concat_feat, trans_input, trans_feat = self.encoder(x)

        x = F.relu(self.bn1(self.conv1(concat_feat)))
        x = self.dp1(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)  # [B, num_classes, N]

        return x, trans_feat


def pointnet_regularization_loss(trans_feat):
    """
    Regularization loss for the feature transform matrix.
    Encourages the transform to be close to orthogonal.
    """
    if trans_feat is None:
        return 0
    d = trans_feat.size(1)
    I = torch.eye(d, device=trans_feat.device).unsqueeze(0)
    diff = torch.bmm(trans_feat, trans_feat.transpose(1, 2)) - I
    loss = torch.mean(torch.norm(diff, dim=(1, 2)))
    return loss
