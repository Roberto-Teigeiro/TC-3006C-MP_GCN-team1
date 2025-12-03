# MP-GCN: Playground Activity Recognition

Multi-Person Graph Convolutional Network for recognizing activities in playground surveillance videos.

## 📋 Overview

This model performs skeleton-based activity recognition using:
- **YOLOv8-pose** for skeleton extraction (17 COCO keypoints)
- **MP-GCN** (Multi-Person Graph Convolutional Network) for activity classification
- **Multi-stream architecture**: Joint, Bone, and Velocity streams
- **Static object integration**: Playground equipment as additional graph nodes

## 🎯 Supported Activities

| Class | Description |
|-------|-------------|
| `Adult_Assisting` | Adult helping/supervising children |
| `Play_Object_Normal` | Normal play with playground equipment |
| `Play_Object_Risk` | Risky play behavior with equipment |
| `Social_People` | Social interaction between people |
| `Transit` | People walking/transitioning through area |

## 📁 Project Structure

```
Finalmodel/
├── checkpoints/
│   └── best_model.pth          # Trained model weights
├── config/
│   ├── annotations.json        # Training annotations
│   └── objects.yaml            # Static object configurations per camera
├── data/
│   ├── class_info.json         # Class mapping information
│   ├── train_data.npy          # Training data
│   ├── train_label.pkl         # Training labels
│   ├── eval_data.npy           # Validation data
│   └── eval_label.pkl          # Validation labels
├── scripts/
│   ├── prepare_data.py         # Data preparation script
│   └── train.py                # Training script
├── src/
│   ├── __init__.py
│   ├── model.py                # MP-GCN architecture
│   ├── preprocessing.py        # Data preprocessing utilities
│   └── inference.py            # Inference pipeline
├── yolov8m-pose.pt             # YOLO pose estimation model
└── README.md
```

## 🚀 Quick Start

### Installation

```bash
pip install torch torchvision
pip install ultralytics
pip install opencv-python numpy pyyaml
```

### Inference

```python
from src.inference import ActivityRecognizer

# Initialize recognizer
recognizer = ActivityRecognizer(
    model_path='checkpoints/best_model.pth',
    yolo_path='yolov8m-pose.pt',
    objects_path='config/objects.yaml'
)

# Run prediction on a video
result = recognizer.predict('path/to/video.mp4')

print(f"Activity: {result['predicted']}")
print(f"Confidence: {result['confidence']:.1f}%")
```

### Command Line

```bash
python -m src.inference video.mp4 --model checkpoints/best_model.pth
```

## 🏗️ Model Architecture

### Input Format
- Shape: `(N, 3, 4, 48, 25, 4)`
  - `N`: Batch size
  - `3`: Number of streams (Joint, Bone, Velocity)
  - `4`: Feature channels (x, y, rel_x, rel_y)
  - `48`: Temporal frames (window size)
  - `25`: Nodes (17 skeleton joints + 8 static objects)
  - `4`: Maximum persons tracked

### Network Structure
```
Input (3 streams)
    │
    ├── Stream 1 (Joint) ──┐
    ├── Stream 2 (Bone) ───┼── 5x ST-GCN Blocks each
    └── Stream 3 (Velocity)┘
                           │
                    Global Avg Pool
                           │
                    Concatenate
                           │
                    FC Classifier
                           │
                       Output
```

### ST-GCN Block
Each block contains:
1. **Spatial Graph Convolution**: Models joint relationships using learnable adjacency
2. **Temporal Convolution**: 1D convolution over time dimension
3. **Residual Connection**: Skip connection for gradient flow

## 📊 Training

### Prepare Data

```bash
cd scripts
python prepare_data.py
```

This will:
1. Load annotations from `config/annotations.json`
2. Extract poses from videos using YOLO
3. Create sliding windows (48 frames, stride 24)
4. Generate multi-stream representations
5. Apply data augmentation (mirror, noise, scale, temporal shift)
6. Save to `data/` folder

### Train Model

```bash
python train.py
```

Training parameters:
- Epochs: 100
- Batch size: 16
- Learning rate: 0.001
- Optimizer: Adam
- Scheduler: ReduceLROnPlateau
- Early stopping: 20 epochs patience

## 📈 Performance

| Metric | Value |
|--------|-------|
| Validation Accuracy | ~76% |
| F1-macro | ~0.65 |
| Training Samples | 920 (augmented) |
| Validation Samples | 79 |

## 🔧 Configuration

### objects.yaml Structure

```yaml
camera_name:
  objects:
    - name: "swing_1"
      centroid: [0.25, 0.5]  # Normalized [x, y] coordinates
    - name: "slide_1"
      centroid: [0.75, 0.6]
```

### Supported Cameras
- `columpios_cam4` (columpios_tierra)
- `columpiosCam1`
- `columpiosCam2`
- `columpiosCam3`
- `hundido_cam4`
- `hundido_cam5`
- `hundido_cam7`

## 📝 Data Augmentation

The following augmentations are applied during training:
- **Mirror**: Horizontal flip with joint swap
- **Noise**: Gaussian noise (σ=0.01)
- **Scale**: Random scaling (0.9-1.1)
- **Temporal Shift**: Random frame shift (±5 frames)
- **Person Dropout**: Random person removal (20% probability)

## 📄 License

MIT License

## 🙏 Acknowledgments

- YOLO pose estimation: [Ultralytics](https://github.com/ultralytics/ultralytics)
- ST-GCN architecture inspiration: [st-gcn](https://github.com/yysijie/st-gcn)
