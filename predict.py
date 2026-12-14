"""
Inference script: Run a trained model on new (unlabeled) point clouds.

Usage:
    python predict.py --model_path results/pointnet_best.pth \
                      --model_type pointnet \
                      --input_file new_cloud.txt \
                      --output_file predictions.txt

Output format: X Y Z R G B PredictedLabel
"""

import argparse
import numpy as np
import torch

from models.pointnet import PointNetSeg
from models.pointnet2 import PointNet2Seg
from models.dgcnn import DGCNNSeg
from models.point_transformer import PointTransformerSeg


MODEL_REGISTRY = {
    'pointnet': lambda: PointNetSeg(num_classes=2, in_channels=6),
    'pointnet2': lambda: PointNet2Seg(num_classes=2, in_channels=6),
    'dgcnn': lambda: DGCNNSeg(num_classes=2, in_channels=6),
    'point_transformer': lambda: PointTransformerSeg(num_classes=2, in_channels=6),
}


def predict(model, points, num_points=4096, device='cpu'):
    """
    Run segmentation on a full point cloud (handles arbitrary sizes via chunking).
    points: [N, 6] numpy array (XYZ + RGB)
    Returns: [N] predicted labels
    """
    model.eval()
    N = len(points)
    all_preds = np.zeros(N, dtype=np.int64)
    all_counts = np.zeros(N, dtype=np.int64)

    # Process in overlapping chunks for better coverage
    n_passes = max(1, N // num_points * 2)  # Overlap for robustness

    with torch.no_grad():
        for _ in range(n_passes):
            if N >= num_points:
                choice = np.random.choice(N, num_points, replace=False)
            else:
                choice = np.random.choice(N, num_points, replace=True)

            batch = torch.from_numpy(points[choice]).float().unsqueeze(0).to(device)
            outputs, _ = model(batch)
            preds = outputs.argmax(dim=1).squeeze(0).cpu().numpy()

            # Map predictions back (only for unique indices)
            unique_idx = choice[:min(N, num_points)]
            all_preds[unique_idx] += preds[:len(unique_idx)]
            all_counts[unique_idx] += 1

    # Majority vote
    all_counts[all_counts == 0] = 1
    final_preds = (all_preds / all_counts > 0.5).astype(np.int64)
    return final_preds


def main():
    parser = argparse.ArgumentParser(description='Point Cloud Segmentation Inference')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained .pth model')
    parser.add_argument('--model_type', type=str, required=True, choices=MODEL_REGISTRY.keys())
    parser.add_argument('--input_file', type=str, required=True, help='Input .txt point cloud (X Y Z R G B [Label])')
    parser.add_argument('--output_file', type=str, required=True, help='Output .txt with predictions')
    parser.add_argument('--num_points', type=int, default=4096, help='Points per inference batch')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    # Device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    # Load model
    model = MODEL_REGISTRY[args.model_type]()
    model.load_state_dict(torch.load(args.model_path, map_location=device, weights_only=True))
    model.to(device)
    print(f"Loaded {model.name} from {args.model_path}")

    # Load point cloud
    data = np.loadtxt(args.input_file, dtype=np.float32)
    print(f"Loaded {len(data)} points from {args.input_file}")

    points = data[:, :6]  # XYZ + RGB (ignore label if present)

    # Run inference
    predictions = predict(model, points, args.num_points, device)

    # Save output: X Y Z R G B PredictedLabel
    output = np.column_stack([points, predictions.astype(np.float32)])
    np.savetxt(args.output_file, output, fmt='%.8f')
    print(f"Predictions saved to {args.output_file}")

    # Stats
    unique, counts = np.unique(predictions, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Class {u}: {c} points ({100*c/len(predictions):.1f}%)")

    # If ground truth labels exist, compute accuracy
    if data.shape[1] >= 7:
        gt = data[:, 6].astype(np.int64)
        acc = (predictions == gt).mean()
        print(f"\n  Accuracy vs ground truth: {acc:.4f} ({acc*100:.2f}%)")


if __name__ == '__main__':
    main()
