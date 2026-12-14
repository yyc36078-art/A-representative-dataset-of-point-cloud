"""
Visualization utilities for point cloud segmentation results.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os


def plot_training_history(histories, model_names, save_path=None):
    """Plot training curves for all models side by side."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Training Comparison', fontsize=16, fontweight='bold')

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    metrics = [
        ('train_loss', 'Train Loss'),
        ('val_loss', 'Val Loss'),
        ('val_acc', 'Val Accuracy'),
        ('train_iou', 'Train mIoU'),
        ('val_iou', 'Val mIoU'),
    ]

    for idx, (key, title) in enumerate(metrics):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]
        for i, (hist, name) in enumerate(zip(histories, model_names)):
            ax.plot(hist[key], label=name, color=colors[i % len(colors)], linewidth=2)
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Remove the last empty subplot
    axes[1, 2].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    plt.close()


def plot_comparison_bar(results, save_path=None):
    """
    Bar chart comparing models on key metrics.
    results: dict of {model_name: {accuracy, miou, class_0_iou, class_1_iou, params, time}}
    """
    model_names = list(results.keys())
    n = len(model_names)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Model Comparison', fontsize=16, fontweight='bold')

    x = np.arange(n)
    bar_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:n]

    # Overall Accuracy
    ax = axes[0]
    accs = [results[m]['accuracy'] * 100 for m in model_names]
    bars = ax.bar(x, accs, color=bar_colors, width=0.6, edgecolor='black', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha='right', fontsize=9)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Overall Accuracy')
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_ylim(0, max(accs) * 1.15)
    ax.grid(axis='y', alpha=0.3)

    # mIoU
    ax = axes[1]
    mious = [results[m]['miou'] * 100 for m in model_names]
    bars = ax.bar(x, mious, color=bar_colors, width=0.6, edgecolor='black', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha='right', fontsize=9)
    ax.set_ylabel('mIoU (%)')
    ax.set_title('Mean IoU')
    for bar, val in zip(bars, mious):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_ylim(0, max(mious) * 1.15)
    ax.grid(axis='y', alpha=0.3)

    # Per-class IoU grouped bars
    ax = axes[2]
    width = 0.35
    cls0 = [results[m]['class_0_iou'] * 100 for m in model_names]
    cls1 = [results[m]['class_1_iou'] * 100 for m in model_names]
    bars1 = ax.bar(x - width/2, cls0, width, label='Class 0', color='#4ECDC4', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, cls1, width, label='Class 1', color='#FF6B6B', edgecolor='black', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha='right', fontsize=9)
    ax.set_ylabel('IoU (%)')
    ax.set_title('Per-Class IoU')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparison chart saved to {save_path}")
    plt.close()


def plot_segmentation_results(model_predictions, xyz, ground_truth, save_path=None):
    """
    Visualize segmentation results from multiple models.
    model_predictions: dict of {model_name: predictions_array}
    xyz: [N, 3] coordinates
    ground_truth: [N] labels
    """
    n_models = len(model_predictions) + 1  # +1 for ground truth
    fig = plt.figure(figsize=(6 * n_models, 10))

    colors_map = {0: [0.2, 0.7, 0.9], 1: [0.9, 0.3, 0.3]}

    def get_colors(labels):
        return np.array([colors_map[int(l)] for l in labels])

    # Subsample for visualization
    n_pts = len(xyz)
    max_vis = min(n_pts, 20000)
    idx = np.random.choice(n_pts, max_vis, replace=False)

    # Plot ground truth
    ax = fig.add_subplot(1, n_models, 1, projection='3d')
    c = get_colors(ground_truth[idx])
    ax.scatter(xyz[idx, 0], xyz[idx, 1], xyz[idx, 2], c=c, s=0.5, alpha=0.6)
    ax.set_title('Ground Truth', fontsize=12, fontweight='bold')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

    # Plot each model's predictions
    for i, (name, preds) in enumerate(model_predictions.items(), 2):
        ax = fig.add_subplot(1, n_models, i, projection='3d')
        c = get_colors(preds[idx])
        acc = (preds[idx] == ground_truth[idx]).mean() * 100
        ax.scatter(xyz[idx, 0], xyz[idx, 1], xyz[idx, 2], c=c, s=0.5, alpha=0.6)
        ax.set_title(f'{name}\nAcc: {acc:.1f}%', fontsize=12, fontweight='bold')
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Segmentation visualization saved to {save_path}")
    plt.close()


def print_summary_table(results):
    """Print a formatted comparison table."""
    print("\n" + "=" * 90)
    print(f"{'MODEL COMPARISON SUMMARY':^90}")
    print("=" * 90)
    header = f"{'Model':<18} {'Accuracy':>10} {'mIoU':>10} {'Class 0 IoU':>12} {'Class 1 IoU':>12} {'Params':>12} {'Time (s)':>10}"
    print(header)
    print("-" * 90)

    for name, r in results.items():
        print(f"{name:<18} {r['accuracy']*100:>9.2f}% {r['miou']*100:>9.2f}% "
              f"{r['class_0_iou']*100:>11.2f}% {r['class_1_iou']*100:>11.2f}% "
              f"{r['params']:>12,} {r['time']:>9.1f}")

    print("=" * 90)

    # Find best model
    best_model = max(results, key=lambda m: results[m]['miou'])
    print(f"\n>>> Best model by mIoU: {best_model} ({results[best_model]['miou']*100:.2f}%)")
    print()
