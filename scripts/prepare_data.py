#!/usr/bin/env python3
"""
Prepare All Classes Dataset - V4 (Sliding Windows)
===================================================
Key improvements over v3:
- Reads from runs/pose_batch/ (frame-by-frame YOLO poses)
- Creates sliding windows of 48 frames from each video
- Each window gets the video's label (more training data!)
- Builds panoramic graph per window (skeleton + objects)
- Excludes 'no_activity' and 'sliding' classes
- Split BEFORE augmentation (no data leakage)

Usage:
    python prepare_all_classes_v4.py
"""

import json
import numpy as np
import pickle
import re
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import yaml
import random

# ============================================================
# Configuration
# ============================================================
WINDOW_SIZE = 48  # frames per window
WINDOW_STRIDE = 24  # stride for sliding window (50% overlap)
MAX_PERSONS = 4  # max persons per window
NUM_JOINTS = 17  # COCO keypoints
NUM_OBJECTS = 8  # static objects from objects.yaml

EXCLUDED_CLASSES = ['no_activity', 'sliding']
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent.parent  # newshit/
POSE_BATCH_DIR = PROJECT_DIR / 'runs' / 'pose_batch'
OBJECTS_FILE = PROJECT_DIR / 'objects.yaml'
ANNOTATIONS_FILE = SCRIPT_DIR.parent / 'annotationsv2.json'
OUTPUT_DIR = SCRIPT_DIR / 'data_v4'

# COCO mirror pairs for horizontal flip
MIRROR_PAIRS = [
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16)
]


# ============================================================
# Helper Functions
# ============================================================

def normalize_camera(camera: str) -> str:
    """Normalize camera name to match pose_batch folder names."""
    camera_map = {
        'columpios_tierra': 'columpios_cam4',
        'columpios_cam4': 'columpios_cam4',
        'columpioscam1': 'columpiosCam1',
        'columpiosCam1': 'columpiosCam1',
        'columpioscam2': 'columpiosCam2',
        'columpiosCam2': 'columpiosCam2',
        'columpioscam3': 'columpiosCam3',
        'columpiosCam3': 'columpiosCam3',
        'hundido_cam4': 'hundido_cam4',
        'hundidocam1': 'hundido_cam4',
        'hundido_cam5': 'hundido_cam5',
        'hundido_cam7': 'hundido_cam7',
    }
    
    camera_lower = camera.lower().replace(' ', '').replace('_', '')
    for key, value in camera_map.items():
        if key.lower().replace('_', '') == camera_lower:
            return value
    return camera


def normalize_video_name(name: str) -> str:
    """Normalize video name for matching."""
    return name.replace(':', '-').replace(' ', '_')


def load_objects_yaml():
    """Load static objects from objects.yaml."""
    with open(OBJECTS_FILE, 'r') as f:
        objects_config = yaml.safe_load(f)
    
    camera_objects = {}
    for cam_name, cam_data in objects_config.items():
        objs = cam_data.get('objects', [])
        norm_cam = cam_name.lower().replace('_', '')
        camera_objects[norm_cam] = {
            'count': len(objs),
            'centroids': [(obj['centroid'][0], obj['centroid'][1]) for obj in objs]
        }
    return camera_objects


def load_annotations():
    """Load annotations from Label Studio JSON export."""
    with open(ANNOTATIONS_FILE, 'r') as f:
        data = json.load(f)
    
    annotations = {}
    label_counts = Counter()
    
    for task in data:
        if 'annotations' not in task or not task['annotations']:
            continue
        
        result = task['annotations'][0].get('result', [])
        if not result:
            continue
        
        # Get the label
        for r in result:
            if r.get('type') == 'choices':
                choices = r.get('value', {}).get('choices', [])
                if choices:
                    label = choices[0]
                    break
        else:
            continue
        
        if label in EXCLUDED_CLASSES:
            continue
        
        task_data = task.get('data', {})
        video_name = task_data.get('video_name', '')
        camera = task_data.get('camera', '')
        
        if video_name and camera:
            norm_camera = normalize_camera(camera)
            norm_video = normalize_video_name(video_name)
            key = f"{norm_camera}/{norm_video}"
            
            annotations[key] = {
                'label': label,
                'camera': norm_camera,
                'video_name': video_name,
                'video_name_normalized': norm_video,
            }
            label_counts[label] += 1
    
    print(f"Loaded {len(annotations)} annotations (excluding {EXCLUDED_CLASSES})")
    print("Label distribution:")
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        print(f"  {label}: {count}")
    
    return annotations


def find_pose_batch_folder(camera: str, video_name: str) -> Path:
    """Find the pose batch folder for a video."""
    camera_dir = POSE_BATCH_DIR / camera
    if not camera_dir.exists():
        return None
    
    # Try exact match first
    video_dir = camera_dir / video_name
    if video_dir.exists():
        return video_dir
    
    # Try normalized name
    norm_video = normalize_video_name(video_name)
    video_dir = camera_dir / norm_video
    if video_dir.exists():
        return video_dir
    
    # Try fuzzy match
    video_base = video_name.split('.')[0].replace(':', '-').replace(' ', '_').lower()
    for folder in camera_dir.iterdir():
        if folder.is_dir():
            folder_base = folder.name.lower()
            if video_base in folder_base or folder_base in video_base:
                return folder
    
    return None


def load_skeleton_from_labels(labels_dir: Path) -> np.ndarray:
    """
    Load skeleton data from YOLO pose labels directory.
    
    Returns:
        skeleton: (T, M, V, C) where T=num_frames, M=max_persons, V=17, C=3
    """
    # Find all label files
    label_files = sorted(labels_dir.glob('*.txt'))
    if not label_files:
        return None
    
    # Sort by frame number
    def get_frame_num(f):
        match = re.search(r'_(\d+)\.txt$', f.name)
        return int(match.group(1)) if match else 0
    
    label_files = sorted(label_files, key=get_frame_num)
    num_frames = len(label_files)
    
    skeleton = np.zeros((num_frames, MAX_PERSONS, NUM_JOINTS, 3), dtype=np.float32)
    
    for frame_idx, label_file in enumerate(label_files):
        try:
            with open(label_file, 'r') as f:
                lines = f.read().strip().split('\n')
            
            person_idx = 0
            for line in lines:
                if person_idx >= MAX_PERSONS:
                    break
                
                parts = line.strip().split()
                if len(parts) < 56:  # class + bbox(4) + 17*3 keypoints
                    continue
                
                # Parse keypoints (after class_id and bbox)
                # Format: class_id cx cy w h kp1_x kp1_y kp1_conf kp2_x ...
                for joint_idx in range(NUM_JOINTS):
                    base_idx = 5 + joint_idx * 3
                    if base_idx + 2 < len(parts):
                        x = float(parts[base_idx])
                        y = float(parts[base_idx + 1])
                        conf = float(parts[base_idx + 2])
                        skeleton[frame_idx, person_idx, joint_idx] = [x, y, conf]
                
                person_idx += 1
        except Exception as e:
            continue
    
    return skeleton


def create_sliding_windows(skeleton: np.ndarray) -> list:
    """
    Create sliding windows from skeleton sequence.
    
    Args:
        skeleton: (T, M, V, C) skeleton data
    
    Returns:
        List of (WINDOW_SIZE, M, V, C) arrays
    """
    num_frames = skeleton.shape[0]
    windows = []
    
    if num_frames < WINDOW_SIZE:
        # Pad if too short
        padded = np.zeros((WINDOW_SIZE, *skeleton.shape[1:]), dtype=skeleton.dtype)
        padded[:num_frames] = skeleton
        windows.append(padded)
    else:
        # Sliding window
        for start in range(0, num_frames - WINDOW_SIZE + 1, WINDOW_STRIDE):
            window = skeleton[start:start + WINDOW_SIZE]
            windows.append(window)
        
        # Add last window if not aligned
        last_start = num_frames - WINDOW_SIZE
        if last_start % WINDOW_STRIDE != 0:
            windows.append(skeleton[-WINDOW_SIZE:])
    
    return windows


def add_object_nodes(skeleton_window: np.ndarray, camera: str, camera_objects: dict) -> np.ndarray:
    """
    Add static object nodes to skeleton data to create panoramic graph.
    
    Args:
        skeleton_window: (T, M, V, C) = (48, 4, 17, 3)
        camera: camera name
        camera_objects: from load_objects_yaml()
    
    Returns:
        panoramic: (T, M, V', C) where V' = 17 + 8 = 25
    """
    T, M, V, C = skeleton_window.shape
    V_prime = V + NUM_OBJECTS  # 17 + 8 = 25
    
    panoramic = np.zeros((T, M, V_prime, C), dtype=skeleton_window.dtype)
    panoramic[:, :, :V, :] = skeleton_window
    
    # Add object positions (same for all frames and persons)
    norm_cam = camera.lower().replace('_', '')
    if norm_cam in camera_objects:
        centroids = camera_objects[norm_cam]['centroids'][:NUM_OBJECTS]
        for obj_idx, (cx, cy) in enumerate(centroids):
            panoramic[:, :, V + obj_idx, 0] = cx  # x
            panoramic[:, :, V + obj_idx, 1] = cy  # y
            panoramic[:, :, V + obj_idx, 2] = 1.0  # confidence
    
    return panoramic


def prepare_sample(panoramic: np.ndarray) -> np.ndarray:
    """
    Prepare sample for model input.
    
    Args:
        panoramic: (T, M, V', C) = (48, 4, 25, 3)
    
    Returns:
        sample: (2, T, V', M) = (2, 48, 25, 4) - only x, y channels
    """
    T, M, V_prime, C = panoramic.shape
    
    # Take only x, y (drop confidence)
    xy = panoramic[:, :, :, :2]  # (T, M, V', 2)
    
    # Transpose to (2, T, V', M)
    sample = xy.transpose(3, 0, 2, 1)  # (2, T, V', M)
    
    return sample.astype(np.float32)


def augment_sample(data: np.ndarray) -> np.ndarray:
    """
    Apply augmentation - NO ROTATION.
    Only: mirroring, noise, scale, temporal shift, person dropout.
    """
    augmented = data.copy()
    C, T, V, M = augmented.shape
    
    # Mirror (50% chance)
    if random.random() < 0.5:
        augmented[0] = 1.0 - augmented[0]
        for left, right in MIRROR_PAIRS:
            if left < NUM_JOINTS and right < NUM_JOINTS:
                augmented[:, :, left, :], augmented[:, :, right, :] = \
                    augmented[:, :, right, :].copy(), augmented[:, :, left, :].copy()
    
    # Gaussian noise (60% chance)
    if random.random() < 0.6:
        noise = np.random.randn(*augmented.shape).astype(np.float32) * 0.015
        augmented = np.clip(augmented + noise, 0, 1)
    
    # Scale (40% chance)
    if random.random() < 0.4:
        scale = np.random.uniform(0.92, 1.08)
        augmented[0] = 0.5 + (augmented[0] - 0.5) * scale
        augmented[1] = 0.5 + (augmented[1] - 0.5) * scale
        augmented = np.clip(augmented, 0, 1)
    
    # Temporal shift (40% chance)
    if random.random() < 0.4:
        shift = np.random.randint(-3, 4)
        augmented = np.roll(augmented, shift, axis=1)
    
    # Person dropout (20% chance)
    if random.random() < 0.2 and M > 1:
        person_idx = random.randint(0, M - 1)
        if np.any(augmented[:, :, :NUM_JOINTS, person_idx] > 0):
            augmented[:, :, :, person_idx] = 0
    
    return augmented


def augment_training_data(data_list, labels, names, target_per_class):
    """Augment ONLY training data to balance classes."""
    class_data = defaultdict(list)
    class_names = defaultdict(list)
    
    for d, l, n in zip(data_list, labels, names):
        class_data[l].append(d)
        class_names[l].append(n)
    
    augmented_data = []
    augmented_labels = []
    augmented_names = []
    
    for label in class_data:
        samples = class_data[label]
        sample_names = class_names[label]
        current_count = len(samples)
        
        # Add all original samples
        augmented_data.extend(samples)
        augmented_labels.extend([label] * current_count)
        augmented_names.extend(sample_names)
        
        # Augment to reach target
        while len([l for l in augmented_labels if l == label]) < target_per_class:
            idx = random.randint(0, current_count - 1)
            aug_sample = augment_sample(samples[idx])
            augmented_data.append(aug_sample)
            augmented_labels.append(label)
            augmented_names.append(f"aug_{sample_names[idx]}")
    
    return np.array(augmented_data), augmented_labels, augmented_names


# ============================================================
# Main
# ============================================================

def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    
    print("=" * 70)
    print("All-Class Classifier Data Preparation v4 (Sliding Windows)")
    print("=" * 70)
    print(f"- Reading from: {POSE_BATCH_DIR}")
    print(f"- Window size: {WINDOW_SIZE} frames")
    print(f"- Window stride: {WINDOW_STRIDE} frames (50% overlap)")
    print(f"- Excluding classes: {EXCLUDED_CLASSES}")
    print("=" * 70)
    
    # Step 1: Load annotations
    print("\n[1/6] Loading annotations...")
    annotations = load_annotations()
    
    # Step 2: Load objects
    print("\n[2/6] Loading objects.yaml...")
    camera_objects = load_objects_yaml()
    print(f"Loaded objects for {len(camera_objects)} cameras")
    
    # Step 3: Scan pose_batch directory
    print("\n[3/6] Scanning pose_batch directory...")
    available_videos = {}
    for camera_dir in POSE_BATCH_DIR.iterdir():
        if camera_dir.is_dir():
            for video_dir in camera_dir.iterdir():
                if video_dir.is_dir():
                    labels_dir = video_dir / 'labels'
                    if labels_dir.exists() and list(labels_dir.glob('*.txt')):
                        key = f"{camera_dir.name}/{video_dir.name}"
                        available_videos[key] = labels_dir
    print(f"Found {len(available_videos)} videos with pose labels")
    
    # Step 4: Match annotations with pose data
    print("\n[4/6] Matching annotations with pose data...")
    matched = []
    not_found = []
    
    for key, ann in annotations.items():
        camera = ann['camera']
        video_name = ann['video_name']
        norm_video = ann['video_name_normalized']
        
        # Try different key formats
        possible_keys = [
            f"{camera}/{video_name}",
            f"{camera}/{norm_video}",
        ]
        
        found = False
        for pkey in possible_keys:
            if pkey in available_videos:
                matched.append({
                    'key': pkey,
                    'camera': camera,
                    'video_name': video_name,
                    'label': ann['label'],
                    'labels_dir': available_videos[pkey]
                })
                found = True
                break
        
        if not found:
            # Try fuzzy match
            video_base = norm_video.lower()
            for avail_key, labels_dir in available_videos.items():
                avail_camera, avail_video = avail_key.split('/', 1)
                if avail_camera == camera and video_base in avail_video.lower():
                    matched.append({
                        'key': avail_key,
                        'camera': camera,
                        'video_name': video_name,
                        'label': ann['label'],
                        'labels_dir': labels_dir
                    })
                    found = True
                    break
        
        if not found:
            not_found.append(key)
    
    print(f"Matched: {len(matched)}")
    print(f"Not found: {len(not_found)}")
    if not_found and len(not_found) <= 10:
        print("  Not found:")
        for nf in not_found:
            print(f"    - {nf}")
    
    # Step 5: Create sliding windows
    print("\n[5/6] Creating sliding windows from videos...")
    all_samples = []
    all_labels = []
    all_names = []
    
    for item in tqdm(matched, desc="Processing videos"):
        # Load skeleton from labels
        skeleton = load_skeleton_from_labels(item['labels_dir'])
        
        if skeleton is None or skeleton.shape[0] == 0:
            continue
        
        # Create sliding windows
        windows = create_sliding_windows(skeleton)
        
        # Process each window
        for win_idx, window in enumerate(windows):
            # Add object nodes
            panoramic = add_object_nodes(window, item['camera'], camera_objects)
            # Prepare sample
            sample = prepare_sample(panoramic)
            all_samples.append(sample)
            all_labels.append(item['label'])
            all_names.append(f"{item['camera']}_{item['video_name']}_w{win_idx}")
    
    print(f"\nTotal windows created: {len(all_samples)}")
    print(f"Class distribution: {Counter(all_labels)}")
    
    if len(all_samples) == 0:
        print("\n❌ No samples created! Check your pose_batch directory.")
        return
    
    # Create label mapping
    unique_labels = sorted(set(all_labels))
    label_to_idx = {l: i for i, l in enumerate(unique_labels)}
    idx_to_label = {str(i): l for l, i in label_to_idx.items()}
    
    print(f"\nLabel mapping ({len(unique_labels)} classes):")
    for label, idx in label_to_idx.items():
        print(f"  {idx}: {label}")
    
    # Step 6: Split and augment
    print("\n[6/6] Splitting and augmenting data...")
    
    # Convert labels to numeric
    numeric_labels = [label_to_idx[l] for l in all_labels]
    
    # Handle rare classes (put them all in training)
    label_counts = Counter(all_labels)
    min_samples_for_split = 2
    
    rare_indices = []
    normal_indices = []
    for i, label in enumerate(all_labels):
        if label_counts[label] < min_samples_for_split:
            rare_indices.append(i)
        else:
            normal_indices.append(i)
    
    if rare_indices:
        print(f"\n  Note: {len(rare_indices)} samples from rare classes → training")
    
    # Stratified split on normal samples
    normal_labels = [numeric_labels[i] for i in normal_indices]
    
    if normal_indices:
        train_normal_idx, val_normal_idx = train_test_split(
            normal_indices, test_size=1-TRAIN_RATIO, 
            stratify=normal_labels, random_state=RANDOM_SEED
        )
    else:
        train_normal_idx, val_normal_idx = [], []
    
    # Combine
    train_idx = train_normal_idx + rare_indices
    val_idx = val_normal_idx
    
    # Split data
    train_data = [all_samples[i] for i in train_idx]
    train_labels = [all_labels[i] for i in train_idx]
    train_names = [all_names[i] for i in train_idx]
    
    val_data = [all_samples[i] for i in val_idx]
    val_labels = [all_labels[i] for i in val_idx]
    val_names = [all_names[i] for i in val_idx]
    
    print(f"\nBefore augmentation:")
    print(f"  Train: {len(train_data)} samples")
    print(f"  Val: {len(val_data)} samples")
    print(f"  Train class dist: {Counter(train_labels)}")
    print(f"  Val class dist: {Counter(val_labels)}")
    
    # Augment training data
    train_class_counts = Counter(train_labels)
    target_per_class = max(train_class_counts.values())
    
    print(f"\nAugmenting training data (target: {target_per_class} per class)...")
    train_data_aug, train_labels_aug, train_names_aug = augment_training_data(
        train_data, train_labels, train_names, target_per_class
    )
    
    print(f"\nAfter augmentation:")
    print(f"  Train: {len(train_data_aug)} samples")
    print(f"  Train class dist: {Counter(train_labels_aug)}")
    
    # Convert to numpy
    val_data = np.array(val_data)
    
    # Create label tuples
    train_labels_final = [(label_to_idx[l], n) for l, n in zip(train_labels_aug, train_names_aug)]
    val_labels_final = [(label_to_idx[l], n) for l, n in zip(val_labels, val_names)]
    
    # Save
    print(f"\nSaving to {OUTPUT_DIR}...")
    np.save(OUTPUT_DIR / 'train_data.npy', train_data_aug)
    np.save(OUTPUT_DIR / 'eval_data.npy', val_data)
    
    with open(OUTPUT_DIR / 'train_label.pkl', 'wb') as f:
        pickle.dump(train_labels_final, f)
    with open(OUTPUT_DIR / 'eval_label.pkl', 'wb') as f:
        pickle.dump(val_labels_final, f)
    
    # Save class info
    V_prime = NUM_JOINTS + NUM_OBJECTS
    class_info = {
        'label_to_idx': label_to_idx,
        'idx_to_label': idx_to_label,
        'num_classes': len(unique_labels),
        'num_nodes': V_prime,
        'num_frames': WINDOW_SIZE,
        'num_persons': MAX_PERSONS,
        'num_channels': 2,
        'max_objects': NUM_OBJECTS,
        'window_size': WINDOW_SIZE,
        'window_stride': WINDOW_STRIDE,
        'train_original_count': len(train_data),
        'train_augmented_count': len(train_data_aug),
        'val_count': len(val_data),
        'excluded_classes': EXCLUDED_CLASSES,
        'train_class_dist': dict(Counter([l[0] for l in train_labels_final])),
        'val_class_dist': dict(Counter([l[0] for l in val_labels_final])),
    }
    
    with open(OUTPUT_DIR / 'class_info.json', 'w') as f:
        json.dump(class_info, f, indent=2)
    
    print("\n" + "=" * 70)
    print("✓ DATA PREPARED SUCCESSFULLY")
    print("=" * 70)
    print(f"  - Classes: {len(unique_labels)}")
    print(f"  - Train original: {len(train_data)} → augmented: {len(train_data_aug)}")
    print(f"  - Val: {len(val_data)} (NO augmentation)")
    print(f"  - Data shape: (N, 2, {WINDOW_SIZE}, {V_prime}, {MAX_PERSONS})")
    print(f"  - Saved to: {OUTPUT_DIR}")
    print("=" * 70)
    print("\nNext step: python train_all_classes_v4.py")


if __name__ == '__main__':
    main()
