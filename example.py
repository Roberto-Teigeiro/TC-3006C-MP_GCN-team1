#!/usr/bin/env python3
"""
Example script demonstrating how to use the MP-GCN activity recognizer.

Usage:
    python example.py /path/to/video.mp4
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.inference import ActivityRecognizer


def main():
    if len(sys.argv) < 2:
        print("Usage: python example.py <video_path>")
        print("\nExample:")
        print("  python example.py /path/to/playground_video.mp4")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    if not os.path.exists(video_path):
        print(f"Error: Video not found: {video_path}")
        sys.exit(1)
    
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Initialize the recognizer
    print("=" * 60)
    print("MP-GCN Playground Activity Recognition")
    print("=" * 60)
    
    recognizer = ActivityRecognizer(
        model_path=os.path.join(script_dir, 'checkpoints', 'best_model.pth'),
        yolo_path=os.path.join(script_dir, 'yolov8m-pose.pt'),
        objects_path=os.path.join(script_dir, 'config', 'objects.yaml'),
    )
    
    # Run prediction
    result = recognizer.predict(video_path, verbose=True)
    
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Video: {os.path.basename(video_path)}")
    print(f"Frames analyzed: {result['num_frames']}")
    print(f"Windows processed: {result['num_windows']}")
    print("-" * 60)
    print(f"🎯 Predicted Activity: {result['predicted']}")
    print(f"📊 Confidence: {result['confidence']:.1f}%")
    print("=" * 60)
    
    # Show per-window predictions if verbose
    if result['all_predictions']:
        from collections import Counter
        print("\nPer-window predictions:")
        counts = Counter(result['all_predictions'])
        for label, count in counts.most_common():
            pct = count / len(result['all_predictions']) * 100
            bar = "█" * int(pct / 5)
            print(f"  {label:20s}: {bar} {count} ({pct:.0f}%)")


if __name__ == '__main__':
    main()
