"""
Training and evaluation utilities for point cloud segmentation models.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from models.pointnet import pointnet_regularization_loss


class Trainer:
    """Training and evaluation engine for segmentation models."""

    def __init__(self, model, train_loader, val_loader, class_weights=None,
                 lr=0.001, weight_decay=1e-4, device='cpu', reg_weight=0.001):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.reg_weight = reg_weight
        self.model_name = getattr(model, 'name', model.__class__.__name__)

        # Loss with class weights for imbalanced data
        if class_weights is not None:
            class_weights = class_weights.to(device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        # Optimizer and scheduler
        self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=50, eta_min=1e-5)

        # History
        self.history = {
            'train_loss': [], 'train_acc': [], 'train_iou': [],
            'val_loss': [], 'val_acc': [], 'val_iou': [],
        }
        self.best_val_iou = 0.0

    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        total_correct = 0
        total_points = 0
        all_preds = []
        all_labels = []

        for features, labels in self.train_loader:
            features = features.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            outputs, trans_feat = self.model(features)  # [B, C, N]

            loss = self.criterion(outputs, labels)

            # PointNet regularization loss
            if trans_feat is not None:
                loss += self.reg_weight * pointnet_regularization_loss(trans_feat)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item() * features.size(0)
            preds = outputs.argmax(dim=1)  # [B, N]
            total_correct += (preds == labels).sum().item()
            total_points += labels.numel()

            all_preds.append(preds.cpu().numpy().flatten())
            all_labels.append(labels.cpu().numpy().flatten())

        self.scheduler.step()

        avg_loss = total_loss / len(self.train_loader.dataset)
        accuracy = total_correct / total_points
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        miou = compute_miou(all_preds, all_labels)

        return avg_loss, accuracy, miou

    @torch.no_grad()
    def evaluate(self, loader=None):
        """Evaluate on validation/test set."""
        if loader is None:
            loader = self.val_loader

        self.model.eval()
        total_loss = 0
        total_correct = 0
        total_points = 0
        all_preds = []
        all_labels = []

        for features, labels in loader:
            features = features.to(self.device)
            labels = labels.to(self.device)

            outputs, _ = self.model(features)
            loss = self.criterion(outputs, labels)

            total_loss += loss.item() * features.size(0)
            preds = outputs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_points += labels.numel()

            all_preds.append(preds.cpu().numpy().flatten())
            all_labels.append(labels.cpu().numpy().flatten())

        avg_loss = total_loss / len(loader.dataset)
        accuracy = total_correct / total_points
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        miou = compute_miou(all_preds, all_labels)
        class_ious = compute_class_iou(all_preds, all_labels)

        return avg_loss, accuracy, miou, class_ious

    def train(self, num_epochs=50, save_path=None, verbose=True):
        """Full training loop."""
        print(f"\n{'='*60}")
        print(f"Training {self.model_name}")
        print(f"{'='*60}")
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Parameters: {n_params:,}")
        print(f"Device: {self.device}")
        print()

        start_time = time.time()

        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()
            train_loss, train_acc, train_iou = self.train_epoch()
            val_loss, val_acc, val_iou, val_class_ious = self.evaluate()
            epoch_time = time.time() - epoch_start

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['train_iou'].append(train_iou)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['val_iou'].append(val_iou)

            # Save best model
            if val_iou > self.best_val_iou:
                self.best_val_iou = val_iou
                if save_path:
                    torch.save(self.model.state_dict(), save_path)

            if verbose and (epoch % 5 == 0 or epoch == 1):
                lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch:3d}/{num_epochs} ({epoch_time:.1f}s) | "
                      f"LR: {lr:.2e} | "
                      f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, mIoU: {train_iou:.4f} | "
                      f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, mIoU: {val_iou:.4f}")

        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time:.1f}s")
        print(f"Best validation mIoU: {self.best_val_iou:.4f}")

        return self.history


def compute_miou(preds, labels, num_classes=2):
    """Compute mean Intersection over Union."""
    ious = []
    for cls in range(num_classes):
        pred_cls = (preds == cls)
        label_cls = (labels == cls)
        intersection = (pred_cls & label_cls).sum()
        union = (pred_cls | label_cls).sum()
        if union == 0:
            ious.append(1.0)  # If class not present, IoU is perfect
        else:
            ious.append(intersection / union)
    return np.mean(ious)


def compute_class_iou(preds, labels, num_classes=2):
    """Compute per-class IoU."""
    class_ious = {}
    for cls in range(num_classes):
        pred_cls = (preds == cls)
        label_cls = (labels == cls)
        intersection = (pred_cls & label_cls).sum()
        union = (pred_cls | label_cls).sum()
        if union == 0:
            class_ious[cls] = float('nan')
        else:
            class_ious[cls] = intersection / union
    return class_ious
