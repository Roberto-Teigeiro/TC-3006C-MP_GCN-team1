"""
Data Preprocessing for MP-GCN

This module handles:
- Stream generation (Joint, Bone, Velocity)
- Graph construction from skeleton data
- Data augmentation utilities
"""

import numpy as np
from typing import List, Dict, Tuple, Optional


# COCO skeleton bone connections (parent joint for each joint)
BONE_CONNECTIONS = [
    0,   # 0: nose -> nose (self)
    0,   # 1: left_eye -> nose
    0,   # 2: right_eye -> nose
    1,   # 3: left_ear -> left_eye
    2,   # 4: right_ear -> right_eye
    0,   # 5: left_shoulder -> nose (torso connection)
    0,   # 6: right_shoulder -> nose (torso connection)
    5,   # 7: left_elbow -> left_shoulder
    6,   # 8: right_elbow -> right_shoulder
    7,   # 9: left_wrist -> left_elbow
    8,   # 10: right_wrist -> right_elbow
    0,   # 11: left_hip -> nose (torso connection)
    0,   # 12: right_hip -> nose (torso connection)
    11,  # 13: left_knee -> left_hip
    12,  # 14: right_knee -> right_hip
    13,  # 15: left_ankle -> left_knee
    14,  # 16: right_ankle -> right_knee
]


def generate_streams(data: np.ndarray) -> np.ndarray:
    """
    Generate multi-stream representation from skeleton data.
    
    Creates 3 streams:
    1. Joint stream: absolute + relative positions
    2. Bone stream: bone vectors + angles
    3. Velocity stream: first + second order motion
    
    Args:
        data: Skeleton data of shape (C, T, V, M)
              C=2 (x, y), T=frames, V=nodes, M=persons
    
    Returns:
        Multi-stream data of shape (3, 4, T, V, M)
        where 4 = original channels * 2 (with relative/derived features)
    """
    C, T, V, M = data.shape
    
    # =========================================================================
    # Joint Stream: absolute positions + relative to root
    # =========================================================================
    joint = np.zeros((C * 2, T, V, M), dtype=np.float32)
    
    # Original coordinates
    joint[:C] = data
    
    # Relative to root joint (joint 0 for skeleton, self for objects)
    for i in range(V):
        root_idx = 0 if i < 17 else i  # Objects are relative to themselves
        joint[C:, :, i, :] = data[:, :, i, :] - data[:, :, root_idx, :]
    
    # =========================================================================
    # Bone Stream: bone vectors + angles
    # =========================================================================
    bone = np.zeros((C * 2, T, V, M), dtype=np.float32)
    
    # Bone vectors for skeleton joints
    for i in range(17):
        parent = BONE_CONNECTIONS[i]
        bone[:C, :, i, :] = data[:, :, i, :] - data[:, :, parent, :]
    
    # Object nodes: relative to mid-hip (joint 9, average of hips)
    for i in range(17, V):
        bone[:C, :, i, :] = data[:, :, i, :] - data[:, :, 9, :]
    
    # Bone angles (normalized direction)
    bone_length = np.sqrt(np.sum(bone[:C] ** 2, axis=0, keepdims=True)) + 1e-6
    for c in range(C):
        bone[C + c] = np.arccos(np.clip(bone[c:c+1] / bone_length, -1, 1)).squeeze(0)
    
    # =========================================================================
    # Velocity Stream: motion features
    # =========================================================================
    vel = np.zeros((C * 2, T, V, M), dtype=np.float32)
    
    # First-order velocity (frame-to-frame difference)
    vel[:C, 1:] = data[:, 1:] - data[:, :-1]
    
    # Second-order velocity (acceleration-like)
    vel[C:, 2:] = data[:, 2:] - data[:, :-2]
    
    # Stack all streams: (3, 4, T, V, M)
    return np.stack([joint, bone, vel], axis=0)


def build_graph(poses: np.ndarray, objects: List[Dict], 
                num_objects: int = 8) -> np.ndarray:
    """
    Build a panoramic graph combining skeleton poses with static objects.
    
    Args:
        poses: Skeleton poses of shape (T, M, 17, 2)
               T=frames, M=persons, 17=COCO joints, 2=(x,y)
        objects: List of object dictionaries with 'centroid' key
        num_objects: Number of object nodes to include (default: 8)
    
    Returns:
        Graph data of shape (2, T, V', M)
        where V' = 17 + num_objects
    """
    T, M, num_joints, C = poses.shape
    V = num_joints + num_objects
    
    # Initialize graph: (C, T, V, M)
    data = np.zeros((C, T, V, M), dtype=np.float32)
    
    # Fill skeleton joints: transpose from (T, M, J, C) to (C, T, J, M)
    data[:, :, :num_joints, :] = poses.transpose(3, 0, 2, 1)
    
    # Fill object nodes (static positions, same for all persons)
    for i, obj in enumerate(objects[:num_objects]):
        if 'centroid' in obj:
            data[0, :, num_joints + i, :] = obj['centroid'][0]  # x
            data[1, :, num_joints + i, :] = obj['centroid'][1]  # y
    
    return data


def create_sliding_windows(data: np.ndarray, window_size: int = 48, 
                           stride: int = 24) -> List[np.ndarray]:
    """
    Create sliding windows from temporal data.
    
    Args:
        data: Input data of shape (C, T, V, M)
        window_size: Number of frames per window (default: 48)
        stride: Window stride (default: 24, 50% overlap)
    
    Returns:
        List of window arrays, each of shape (C, window_size, V, M)
    """
    T = data.shape[1]
    windows = []
    
    for start in range(0, T - window_size + 1, stride):
        window = data[:, start:start + window_size]
        windows.append(window)
    
    return windows


# ============================================================================
# Data Augmentation Functions
# ============================================================================

def augment_mirror(data: np.ndarray) -> np.ndarray:
    """
    Horizontal flip augmentation.
    
    Args:
        data: Input of shape (C, T, V, M)
    
    Returns:
        Mirrored data with x-coordinates flipped
    """
    aug = data.copy()
    aug[0] = 1.0 - aug[0]  # Flip x-coordinate
    
    # Swap left-right joint pairs (COCO format)
    swap_pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
    for left, right in swap_pairs:
        aug[:, :, left, :], aug[:, :, right, :] = aug[:, :, right, :].copy(), aug[:, :, left, :].copy()
    
    return aug


def augment_noise(data: np.ndarray, std: float = 0.01) -> np.ndarray:
    """
    Add Gaussian noise augmentation.
    
    Args:
        data: Input of shape (C, T, V, M)
        std: Standard deviation of noise (default: 0.01)
    
    Returns:
        Data with added noise
    """
    noise = np.random.randn(*data.shape).astype(np.float32) * std
    return data + noise


def augment_scale(data: np.ndarray, scale_range: Tuple[float, float] = (0.9, 1.1)) -> np.ndarray:
    """
    Random scale augmentation.
    
    Args:
        data: Input of shape (C, T, V, M)
        scale_range: Tuple of (min_scale, max_scale)
    
    Returns:
        Scaled data
    """
    scale = np.random.uniform(*scale_range)
    aug = data.copy()
    aug[:2] = aug[:2] * scale  # Scale x, y coordinates
    return aug


def augment_temporal_shift(data: np.ndarray, max_shift: int = 5) -> np.ndarray:
    """
    Random temporal shift augmentation.
    
    Args:
        data: Input of shape (C, T, V, M)
        max_shift: Maximum frames to shift
    
    Returns:
        Temporally shifted data
    """
    shift = np.random.randint(-max_shift, max_shift + 1)
    aug = np.roll(data, shift, axis=1)
    
    # Zero-pad the shifted region
    if shift > 0:
        aug[:, :shift] = 0
    elif shift < 0:
        aug[:, shift:] = 0
    
    return aug


def augment_person_dropout(data: np.ndarray, drop_prob: float = 0.2) -> np.ndarray:
    """
    Randomly drop persons (set to zero) for robustness.
    
    Args:
        data: Input of shape (C, T, V, M)
        drop_prob: Probability of dropping each person
    
    Returns:
        Data with some persons potentially zeroed out
    """
    aug = data.copy()
    M = data.shape[3]
    
    for m in range(1, M):  # Don't drop person 0 (main subject)
        if np.random.random() < drop_prob:
            aug[:, :, :, m] = 0
    
    return aug


def apply_augmentations(data: np.ndarray, augmentations: List[str] = None) -> np.ndarray:
    """
    Apply a random subset of augmentations.
    
    Args:
        data: Input of shape (C, T, V, M)
        augmentations: List of augmentation names to apply randomly
                      Options: 'mirror', 'noise', 'scale', 'temporal', 'dropout'
    
    Returns:
        Augmented data
    """
    if augmentations is None:
        augmentations = ['mirror', 'noise', 'scale', 'temporal', 'dropout']
    
    aug_funcs = {
        'mirror': augment_mirror,
        'noise': augment_noise,
        'scale': augment_scale,
        'temporal': augment_temporal_shift,
        'dropout': augment_person_dropout,
    }
    
    result = data.copy()
    
    for aug_name in augmentations:
        if aug_name in aug_funcs and np.random.random() > 0.5:
            result = aug_funcs[aug_name](result)
    
    return result
