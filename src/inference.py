"""
Inference module for MP-GCN Playground Activity Recognition.

This module provides utilities for:
- Loading the trained model
- Extracting poses from videos using YOLO
- Running inference with sliding windows
- Getting activity predictions with confidence scores
"""

import torch
import numpy as np
import cv2
import yaml
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple, Optional
from ultralytics import YOLO

from .model import MPGCN, load_model
from .preprocessing import build_graph, generate_streams


class ActivityRecognizer:
    """
    End-to-end activity recognition pipeline.
    
    Combines YOLO pose estimation with MP-GCN classification
    for playground activity recognition.
    """
    
    def __init__(self, 
                 model_path: str,
                 yolo_path: str,
                 objects_path: str,
                 device: str = None,
                 window_size: int = 48,
                 window_stride: int = 24,
                 max_persons: int = 4):
        """
        Initialize the activity recognizer.
        
        Args:
            model_path: Path to trained MP-GCN checkpoint
            yolo_path: Path to YOLOv8-pose model
            objects_path: Path to objects.yaml configuration
            device: Device to use ('cuda' or 'cpu', auto-detect if None)
            window_size: Temporal window size (default: 48)
            window_stride: Window stride (default: 24)
            max_persons: Maximum persons to track (default: 4)
        """
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🖥️ Using device: {self.device}")
        
        # Load MP-GCN model
        self.model, self.class_info = load_model(model_path, self.device)
        self.idx_to_label = self.class_info['idx_to_label']
        self.num_objects = self.class_info['num_nodes'] - 17
        
        print(f"✅ Loaded MP-GCN model with {self.class_info['num_classes']} classes")
        print(f"   Classes: {list(self.class_info['label_to_idx'].keys())}")
        
        # Load YOLO
        self.yolo = YOLO(yolo_path)
        self.yolo.to(self.device)
        print(f"✅ Loaded YOLO pose model")
        
        # Load objects configuration
        with open(objects_path, 'r') as f:
            self.all_objects = yaml.safe_load(f)
        print(f"✅ Loaded objects for {len(self.all_objects)} cameras")
        
        # Configuration
        self.window_size = window_size
        self.window_stride = window_stride
        self.max_persons = max_persons
    
    def extract_poses(self, video_path: str) -> Tuple[np.ndarray, float]:
        """
        Extract skeleton poses from video using YOLO.
        
        Args:
            video_path: Path to video file
        
        Returns:
            Tuple of (poses array of shape (T, M, 17, 2), fps)
        """
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        poses = []
        
        for _ in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run YOLO pose detection
            results = self.yolo(frame, verbose=False)
            
            # Initialize frame poses
            frame_poses = np.zeros((self.max_persons, 17, 2), dtype=np.float32)
            
            if results[0].keypoints is not None:
                keypoints = results[0].keypoints.xy.cpu().numpy()
                
                for i, kp in enumerate(keypoints[:self.max_persons]):
                    # Normalize coordinates to [0, 1]
                    frame_poses[i, :, 0] = kp[:, 0] / w
                    frame_poses[i, :, 1] = kp[:, 1] / h
            
            poses.append(frame_poses)
        
        cap.release()
        return np.array(poses), fps
    
    def get_camera_objects(self, video_path: str) -> List[Dict]:
        """
        Get static objects for the camera based on video path.
        
        Args:
            video_path: Path to video file
        
        Returns:
            List of object dictionaries
        """
        path_str = str(video_path).lower()
        
        # Map path to camera name
        camera_map = {
            'columpios_cam4': ['columpios_tierra', 'columpios_cam4'],
            'columpiosCam1': ['columpioscam1'],
            'columpiosCam2': ['columpioscam2'],
            'columpiosCam3': ['columpioscam3'],
            'hundido_cam4': ['hundido_cam4', 'hundidocam4'],
            'hundido_cam5': ['hundido_cam5', 'hundidocam5'],
            'hundido_cam7': ['hundido_cam7', 'hundidocam7'],
        }
        
        for camera, patterns in camera_map.items():
            for pattern in patterns:
                if pattern in path_str:
                    if camera in self.all_objects:
                        return self.all_objects[camera].get('objects', [])
        
        return []
    
    def predict(self, video_path: str, verbose: bool = True) -> Dict:
        """
        Run full inference pipeline on a video.
        
        Args:
            video_path: Path to video file
            verbose: Whether to print progress
        
        Returns:
            Dictionary with prediction results:
            - 'predicted': predicted class label
            - 'confidence': confidence percentage
            - 'all_predictions': list of per-window predictions
            - 'num_frames': total frames in video
            - 'num_windows': number of sliding windows
        """
        if verbose:
            print(f"\n📹 Processing: {Path(video_path).name}")
        
        # Get objects for this camera
        objects = self.get_camera_objects(video_path)
        if verbose:
            print(f"   Objects: {len(objects)}")
        
        # Extract poses
        poses, fps = self.extract_poses(video_path)
        if verbose:
            print(f"   Frames: {len(poses)}, FPS: {fps:.1f}")
        
        if len(poses) < self.window_size:
            return {
                'predicted': 'TOO_SHORT',
                'confidence': 0,
                'all_predictions': [],
                'num_frames': len(poses),
                'num_windows': 0,
                'error': f'Video too short ({len(poses)} frames < {self.window_size})'
            }
        
        # Build graph
        data = build_graph(poses, objects, self.num_objects)
        
        # Run sliding window inference
        predictions = []
        
        with torch.no_grad():
            for start in range(0, data.shape[1] - self.window_size + 1, self.window_stride):
                window = data[:, start:start + self.window_size]
                
                # Generate streams and prepare input
                streams = generate_streams(window)
                x = torch.tensor(streams, dtype=torch.float32).unsqueeze(0).to(self.device)
                
                # Get prediction
                logits = self.model(x)
                pred_idx = logits.argmax(dim=1).item()
                pred_label = self.idx_to_label[str(pred_idx)]
                predictions.append(pred_label)
        
        # Majority voting
        counts = Counter(predictions)
        predicted, count = counts.most_common(1)[0]
        confidence = count / len(predictions) * 100
        
        if verbose:
            print(f"   ✅ Prediction: {predicted} ({confidence:.0f}% confidence)")
        
        return {
            'predicted': predicted,
            'confidence': confidence,
            'all_predictions': predictions,
            'num_frames': len(poses),
            'num_windows': len(predictions)
        }
    
    def predict_batch(self, video_paths: List[str], verbose: bool = True) -> List[Dict]:
        """
        Run inference on multiple videos.
        
        Args:
            video_paths: List of video file paths
            verbose: Whether to print progress
        
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for i, video_path in enumerate(video_paths):
            if verbose:
                print(f"\n[{i+1}/{len(video_paths)}]", end="")
            
            try:
                result = self.predict(video_path, verbose=verbose)
                result['video'] = str(video_path)
                result['status'] = 'success'
            except Exception as e:
                result = {
                    'video': str(video_path),
                    'status': 'error',
                    'error': str(e),
                    'predicted': 'ERROR',
                    'confidence': 0
                }
            
            results.append(result)
        
        return results


def main():
    """Example usage of the ActivityRecognizer."""
    import argparse
    
    parser = argparse.ArgumentParser(description='MP-GCN Activity Recognition Inference')
    parser.add_argument('video', help='Path to video file')
    parser.add_argument('--model', default='checkpoints/best_model.pth', help='Model checkpoint path')
    parser.add_argument('--yolo', default='yolov8m-pose.pt', help='YOLO model path')
    parser.add_argument('--objects', default='config/objects.yaml', help='Objects config path')
    parser.add_argument('--device', default=None, help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Initialize recognizer
    recognizer = ActivityRecognizer(
        model_path=args.model,
        yolo_path=args.yolo,
        objects_path=args.objects,
        device=args.device
    )
    
    # Run prediction
    result = recognizer.predict(args.video)
    
    print(f"\n{'='*50}")
    print(f"Final Prediction: {result['predicted']}")
    print(f"Confidence: {result['confidence']:.1f}%")
    print(f"Windows analyzed: {result['num_windows']}")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
