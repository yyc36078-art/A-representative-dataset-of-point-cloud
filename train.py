"""
Main script: Train and compare PointNet, PointNet++, DGCNN, and Point Transformer
on point cloud segmentation.

Usage:
    python train.py --data_dir ./data/txt1 --epochs 50 --batch_size 4 --num_points 4096

The script will:
1. Load and split data into train/val/test
2. Train all 4 models sequentially
3. Evaluate on the test set
4. Generate comparison charts and visualizations
5. Print a summary table
"""

import argparse
import os
import sys
import time
import json
import numpy as np
import torch

from utils.dataset import prepare_dataloaders
from utils.trainer import Trainer
from utils.visualization import (
    plot_training_history,
    plot_comparison_bar,
    plot_segmentation_results,
    print_summary_table,
)
from models.pointnet import PointNetSeg
from models.pointnet2 import PointNet2Seg
from models.dgcnn import DGCNNSeg
from models.point_transformer import PointTransformerSeg


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_test_predictions(model, test_loader, device):
    """Get predictions on the entire test set."""
    model.eval()
    all_preds = []
    all_labels = []
    all_features = []

    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs, _ = model(features)
            preds = outputs.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.numpy())
            all_features.append(features.cpu().numpy())

    return (
        np.concatenate(all_preds, axis=0),      # [num_samples, N]
        np.concatenate(all_labels, axis=0),      # [num_samples, N]
        np.concatenate(all_features, axis=0),    # [num_samples, N, 6]
    )


def main():
    parser = argparse.ArgumentParser(description='Point Cloud Segmentation Comparison')
    parser.add_argument('--data_dir', type=str, required=True, help='Directory containing .txt point cloud files')
    parser.add_argument('--output_dir', type=str, default='./results', help='Directory for output files')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--num_points', type=int, default=4096, help='Number of points per sample')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--device', type=str, default='auto', help='Device: cpu, cuda, mps, or auto')
    parser.add_argument('--models', nargs='+', default=['pointnet', 'pointnet2', 'dgcnn', 'point_transformer'],
                        help='Models to train')
    parser.add_argument('--k_dgcnn', type=int, default=20, help='k for DGCNN kNN')
    args = parser.parse_args()

    # Device selection
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # Prepare data
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)
    train_loader, val_loader, test_loader, class_weights = prepare_dataloaders(
        args.data_dir,
        num_points=args.num_points,
        batch_size=args.batch_size,
    )

    # Define models
    model_registry = {
        'pointnet': lambda: PointNetSeg(num_classes=2, in_channels=6),
        'pointnet2': lambda: PointNet2Seg(num_classes=2, in_channels=6),
        'dgcnn': lambda: DGCNNSeg(num_classes=2, in_channels=6, k=args.k_dgcnn),
        'point_transformer': lambda: PointTransformerSeg(num_classes=2, in_channels=6),
    }

    # Train and evaluate each model
    all_histories = []
    all_model_names = []
    all_results = {}
    trained_models = {}

    for model_key in args.models:
        if model_key not in model_registry:
            print(f"Unknown model: {model_key}, skipping")
            continue

        model = model_registry[model_key]()
        model_name = model.name
        n_params = count_parameters(model)
        save_path = os.path.join(args.output_dir, f'{model_key}_best.pth')

        trainer = Trainer(
            model, train_loader, val_loader,
            class_weights=class_weights,
            lr=args.lr,
            device=device,
        )

        start_time = time.time()
        history = trainer.train(num_epochs=args.epochs, save_path=save_path)
        train_time = time.time() - start_time

        # Load best model and evaluate on test set
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        model.to(device)
        test_loss, test_acc, test_miou, test_class_ious = trainer.evaluate(test_loader)

        print(f"\n{model_name} Test Results:")
        print(f"  Accuracy:    {test_acc:.4f}")
        print(f"  mIoU:        {test_miou:.4f}")
        for cls, iou in test_class_ious.items():
            print(f"  Class {cls} IoU: {iou:.4f}")

        all_histories.append(history)
        all_model_names.append(model_name)
        trained_models[model_name] = model

        all_results[model_name] = {
            'accuracy': test_acc,
            'miou': test_miou,
            'class_0_iou': test_class_ious.get(0, 0.0),
            'class_1_iou': test_class_ious.get(1, 0.0),
            'params': n_params,
            'time': train_time,
            'best_val_iou': trainer.best_val_iou,
        }

    # Print summary
    print_summary_table(all_results)

    # Save results as JSON
    results_json = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in all_results.items()}
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results_json, f, indent=2)

    # Generate plots
    if len(all_histories) > 0:
        plot_training_history(
            all_histories, all_model_names,
            save_path=os.path.join(args.output_dir, 'training_curves.png')
        )
        plot_comparison_bar(
            all_results,
            save_path=os.path.join(args.output_dir, 'model_comparison.png')
        )

    # Segmentation visualization on test data
    if len(trained_models) > 0:
        model_preds = {}
        test_xyz = None
        test_gt = None

        for name, model in trained_models.items():
            preds, labels, feats = get_test_predictions(model, test_loader, device)
            # Take first test sample for visualization
            model_preds[name] = preds[0]
            if test_xyz is None:
                test_xyz = feats[0, :, :3]  # XYZ of first sample
                test_gt = labels[0]

        plot_segmentation_results(
            model_preds, test_xyz, test_gt,
            save_path=os.path.join(args.output_dir, 'segmentation_viz.png')
        )

    print(f"\nAll results saved to: {args.output_dir}/")
    print("Files:")
    for f in os.listdir(args.output_dir):
        print(f"  {f}")


if __name__ == '__main__':
    main()
