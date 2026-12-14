# Point Cloud Segmentation: Model Comparison

Train and compare **PointNet**, **PointNet++**, **DGCNN**, and **Point Transformer** on binary point cloud segmentation.

## Project Structure

```
pointcloud_seg/
├── train.py                     # Main training & comparison script
├── requirements.txt
├── models/
│   ├── pointnet.py              # PointNet with T-Net (Qi et al., CVPR 2017)
│   ├── pointnet2.py             # PointNet++ SSG (Qi et al., NeurIPS 2017)
│   ├── dgcnn.py                 # DGCNN with EdgeConv (Wang et al., TOG 2019)
│   └── point_transformer.py     # Point Transformer (Zhao et al., ICCV 2021)
├── utils/
│   ├── dataset.py               # Data loading, splitting, augmentation
│   ├── trainer.py               # Training loop, evaluation, metrics
│   └── visualization.py         # Plots, charts, 3D visualizations
└── results/                     # Output directory (created automatically)
    ├── results.json             # Numeric results for all models
    ├── training_curves.png      # Training loss/accuracy/IoU curves
    ├── model_comparison.png     # Bar chart comparison
    ├── segmentation_viz.png     # 3D segmentation visualization
    └── *_best.pth               # Best model weights
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```
For GPU support, install PyTorch with CUDA: https://pytorch.org/get-started/locally/

### 2. Prepare your data
Place your `.txt` point cloud files in a directory. Each file should have this format (space-separated, one point per line):
```
X Y Z R G B Label
0.307 0.446 0.725 0.756 0.643 0.747 0.0
0.307 0.437 0.728 0.479 0.869 0.829 1.0
...
```

### 3. Train all models
```bash
# Train all 4 models with default settings
python train.py --data_dir ./data/txt1 --epochs 50

# Custom settings
python train.py --data_dir ./data/txt \
    --epochs 100 \
    --batch_size 8 \
    --num_points 4096 \
    --lr 0.001 \
    --device cuda

# Train only specific models
python train.py --data_dir ./data/txt --models pointnet dgcnn
```

### 4. View results
Results are saved to `./results/` by default (change with `--output_dir`).

## Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_dir` | (required) | Directory with .txt point cloud files |
| `--output_dir` | `./results` | Where to save outputs |
| `--epochs` | `50` | Training epochs per model |
| `--batch_size` | `4` | Batch size |
| `--num_points` | `4096` | Points sampled per cloud |
| `--lr` | `0.001` | Learning rate |
| `--device` | `auto` | `cpu`, `cuda`, `mps`, or `auto` |
| `--models` | all four | Space-separated list: `pointnet pointnet2 dgcnn point_transformer` |
| `--k_dgcnn` | `20` | k for DGCNN's kNN graph |

## Model Details

### PointNet
The foundational architecture for deep learning on point clouds. Uses shared MLPs and a symmetric function (max pooling) to achieve permutation invariance. Includes T-Net spatial transformers for input and feature alignment.

### PointNet++
Extends PointNet with hierarchical feature learning. Uses Farthest Point Sampling (FPS) for centroid selection, ball query for local grouping, and a U-Net-style encoder-decoder with feature propagation for dense prediction.

### DGCNN (Dynamic Graph CNN)
Constructs dynamic k-NN graphs in feature space at each layer. EdgeConv computes edge features between a point and its neighbors, then aggregates via max pooling. The graph is recomputed at every layer, allowing the receptive field to evolve.

### Point Transformer
Applies vector self-attention to point cloud processing. Uses k-NN neighborhoods with learned positional encodings and a U-Net architecture with TransitionDown/TransitionUp layers for multi-scale processing.

## Handling Class Imbalance

The pipeline automatically computes inverse-frequency class weights and applies them to the CrossEntropyLoss function. This helps the model pay more attention to the minority class (Class 0 in your data, ~15-20% of points).

## Tips for Better Results

- **More data**: Add more labeled point clouds if possible
- **More epochs**: Try 100-200 epochs for convergence
- **Tune num_points**: Try 2048, 4096, or 8192 depending on point cloud density
- **Learning rate**: Try 0.0005 or 0.0001 if training is unstable
- **DGCNN k value**: Try k=10, 20, or 40 for different neighborhood sizes
- **GPU**: All models train significantly faster with CUDA

## Output Metrics

- **Accuracy**: Overall percentage of correctly classified points
- **mIoU**: Mean Intersection over Union across both classes (primary metric)
- **Per-class IoU**: IoU for Class 0 and Class 1 separately
- **Parameters**: Number of trainable parameters
- **Training time**: Wall-clock time in seconds
