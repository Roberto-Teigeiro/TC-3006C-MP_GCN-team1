#!/usr/bin/env python3
"""
Train MP-GCN on all activity classes - VERSION 4
- Uses data from panoramic_graphs + annotationsv2.json
- T=48 frames (MP-GCN standard)
- 3 streams: J (joints), B (bones), V (velocity) - like MP-GCN
- V' = 17 joints + objects from objects.yaml
- NO rotation augmentation (only mirroring)
- Proper graph structure for MP-GCN
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import json
import random
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from collections import Counter


# COCO skeleton connections (for bone computation)
COCO_BONES = [
    (0, 1), (0, 2), (1, 3), (2, 4),  # head
    (0, 5), (0, 6),                   # shoulders
    (5, 7), (7, 9),                   # left arm
    (6, 8), (8, 10),                  # right arm
    (5, 11), (6, 12),                 # torso
    (11, 12),                         # hip
    (11, 13), (13, 15),               # left leg
    (12, 14), (14, 16)                # right leg
]

# Connect objects to hands (indices 9 and 10 are wrists in COCO)
# Objects start at index 17
OBJECT_HAND_CONNECTIONS = lambda n_obj: [
    (17 + i, 9) for i in range(n_obj)  # left wrist
] + [
    (17 + i, 10) for i in range(n_obj)  # right wrist
]

# COCO mirror pairs for horizontal flip
MIRROR_PAIRS = [
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16)
]


class PlaygroundDataset(Dataset):
    """
    Dataset for playground activity recognition.
    Uses 3 streams (JBV) like MP-GCN.
    """
    
    def __init__(self, data, labels, num_nodes, augment=False):
        """
        Args:
            data: shape (N, C=2, T=48, V', M=4)
            labels: list of (label_idx, name) tuples
            num_nodes: V' = 17 + n_objects
            augment: whether to apply online augmentation
        """
        self.data = data.astype(np.float32)
        self.labels = np.array([l[0] if isinstance(l, tuple) else l for l in labels])
        self.num_nodes = num_nodes
        self.augment = augment
        
    def __len__(self):
        return len(self.data)
    
    def _augment(self, data):
        """Apply online augmentation - NO ROTATION."""
        aug = data.copy()
        C, T, V, M = aug.shape
        n_joints = 17
        
        # Mirror (40% chance)
        if random.random() < 0.4:
            aug[0] = 1.0 - aug[0]  # Flip X
            for left, right in MIRROR_PAIRS:
                if left < n_joints and right < n_joints:
                    aug[:, :, left, :], aug[:, :, right, :] = \
                        aug[:, :, right, :].copy(), aug[:, :, left, :].copy()
        
        # Gaussian noise (50% chance)
        if random.random() < 0.5:
            noise = np.random.randn(*aug.shape).astype(np.float32) * 0.01
            aug = np.clip(aug + noise, 0, 1)
        
        # Scale (30% chance)
        if random.random() < 0.3:
            scale = np.random.uniform(0.95, 1.05)
            aug[0] = 0.5 + (aug[0] - 0.5) * scale
            aug[1] = 0.5 + (aug[1] - 0.5) * scale
            aug = np.clip(aug, 0, 1)
        
        # Temporal shift (30% chance)
        if random.random() < 0.3:
            shift = np.random.randint(-2, 3)
            aug = np.roll(aug, shift, axis=1)
        
        return aug
    
    def _generate_streams(self, data):
        """
        Generate 3 streams: J (joints), B (bones), V (velocity)
        Matches MP-GCN's multi_input function.
        
        Args:
            data: (C=2, T, V, M)
        Returns:
            (3, C*2, T, V, M) - 3 streams with extended channels
        """
        C, T, V, M = data.shape
        
        # Stream 1: Joint positions + relative to center (nose=0)
        joint = np.zeros((C * 2, T, V, M), dtype=np.float32)
        joint[:C] = data
        for i in range(V):
            center = 0 if i < 17 else i  # Objects are their own center
            joint[C:, :, i, :] = data[:, :, i, :] - data[:, :, center, :]
        
        # Stream 2: Bone vectors + angles
        bone = np.zeros((C * 2, T, V, M), dtype=np.float32)
        conn = self._get_connections(V)
        for i in range(V):
            parent = conn[i]
            if parent >= 0 and parent < V:
                bone[:C, :, i, :] = data[:, :, i, :] - data[:, :, parent, :]
        # Compute bone angles
        bone_length = np.sqrt(np.sum(bone[:C] ** 2, axis=0, keepdims=True)) + 1e-6
        for c in range(C):
            bone[C + c] = np.arccos(np.clip(bone[c:c+1] / bone_length, -1, 1)).squeeze(0)
        
        # Stream 3: Velocity (motion)
        velocity = np.zeros((C * 2, T, V, M), dtype=np.float32)
        velocity[:C, 1:] = data[:, 1:] - data[:, :-1]  # First order
        velocity[C:, 2:] = data[:, 2:] - data[:, :-2]  # Second order
        
        return np.stack([joint, bone, velocity], axis=0)  # (3, C*2, T, V, M)
    
    def _get_connections(self, V):
        """Get parent connections for bone computation."""
        conn = np.zeros(V, dtype=int) - 1  # -1 means no parent
        
        # COCO bone parents
        coco_conn = [0, 0, 0, 1, 2, 0, 0, 5, 6, 7, 8, 0, 0, 11, 12, 13, 14]
        for i, parent in enumerate(coco_conn):
            if i < V:
                conn[i] = parent
        
        # Objects connect to wrists (for intra-person edges)
        for i in range(17, V):
            conn[i] = 9  # Connect to left wrist
        
        return conn
    
    def __getitem__(self, idx):
        data = self.data[idx].copy()
        label = self.labels[idx]
        
        if self.augment:
            data = self._augment(data)
        
        x = self._generate_streams(data)  # (3, 4, T, V, M)
        return torch.tensor(x, dtype=torch.float32), label


class SpatialGraphConv(nn.Module):
    """Spatial Graph Convolution layer."""
    
    def __init__(self, in_channels, out_channels, num_nodes, num_subsets=3):
        super().__init__()
        self.num_subsets = num_subsets
        
        # Learnable adjacency subsets
        self.A = nn.Parameter(torch.randn(num_subsets, num_nodes, num_nodes) * 0.01)
        
        self.conv = nn.Conv2d(in_channels * num_subsets, out_channels, 1)
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        # x: (N, C, T, V)
        N, C, T, V = x.shape
        
        # Apply graph convolution for each subset
        outputs = []
        for k in range(self.num_subsets):
            # Normalize adjacency
            A_k = F.softmax(self.A[k], dim=-1)
            # Graph conv: X * A
            out = torch.einsum('nctv,vw->nctw', x, A_k)
            outputs.append(out)
        
        x = torch.cat(outputs, dim=1)  # (N, C*num_subsets, T, V)
        x = self.conv(x)
        x = self.bn(x)
        return F.relu(x)


class TemporalConv(nn.Module):
    """Temporal Convolution layer."""
    
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1, dilation=1):
        super().__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(in_channels, out_channels, (kernel_size, 1),
                             stride=(stride, 1), padding=(pad, 0), dilation=(dilation, 1))
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class STGCNBlock(nn.Module):
    """Spatial-Temporal GCN block."""
    
    def __init__(self, in_channels, out_channels, num_nodes, stride=1):
        super().__init__()
        
        self.spatial = SpatialGraphConv(in_channels, out_channels, num_nodes)
        self.temporal = TemporalConv(out_channels, out_channels, stride=stride)
        
        # Residual connection
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Identity()
        
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        res = self.residual(x)
        x = self.spatial(x)
        x = self.temporal(x)
        x = self.dropout(x)
        return F.relu(x + res)


class MPGCN(nn.Module):
    """
    Multi-Person GCN for activity recognition.
    3 streams (J, B, V), processes multi-person graph.
    """
    
    def __init__(self, num_classes, num_nodes, num_persons=4, 
                 in_channels=4, hidden_channels=64, num_streams=3):
        super().__init__()
        
        self.num_streams = num_streams
        self.num_persons = num_persons
        self.num_nodes = num_nodes
        
        # Total nodes in panoramic graph: V' * M (all persons combined)
        total_nodes = num_nodes * num_persons
        
        # Per-stream backbone
        self.streams = nn.ModuleList([
            nn.Sequential(
                STGCNBlock(in_channels, hidden_channels, total_nodes),
                STGCNBlock(hidden_channels, hidden_channels, total_nodes),
                STGCNBlock(hidden_channels, hidden_channels * 2, total_nodes, stride=2),
                STGCNBlock(hidden_channels * 2, hidden_channels * 2, total_nodes),
                STGCNBlock(hidden_channels * 2, hidden_channels * 4, total_nodes, stride=2),
            )
            for _ in range(num_streams)
        ])
        
        # Fusion and classification
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(hidden_channels * 4 * num_streams, num_classes)
        )
        
    def forward(self, x):
        # x: (N, num_streams, C, T, V, M)
        N = x.shape[0]
        
        stream_features = []
        for s in range(self.num_streams):
            xs = x[:, s]  # (N, C, T, V, M)
            C, T, V, M = xs.shape[1], xs.shape[2], xs.shape[3], xs.shape[4]
            
            # Reshape to panoramic: (N, C, T, V*M)
            xs = xs.permute(0, 1, 2, 4, 3).contiguous()  # (N, C, T, M, V)
            xs = xs.view(N, C, T, V * M)  # (N, C, T, V*M)
            
            # Apply ST-GCN blocks
            xs = self.streams[s](xs)  # (N, C', T', V*M)
            
            # Global pooling
            xs = self.pool(xs).view(N, -1)  # (N, C')
            stream_features.append(xs)
        
        # Concatenate streams
        x = torch.cat(stream_features, dim=1)  # (N, C' * num_streams)
        x = self.fc(x)
        
        return x


class FocalLoss(nn.Module):
    """Focal Loss for class imbalance."""
    
    def __init__(self, alpha=1.0, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        
    def forward(self, inputs, targets):
        # Label smoothing
        n_classes = inputs.shape[1]
        targets_smooth = torch.zeros_like(inputs)
        targets_smooth.fill_(self.label_smoothing / (n_classes - 1))
        targets_smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        
        # Focal loss
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        return focal_loss.mean()


def mixup_data(x, y, alpha=0.2):
    """Mixup augmentation."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_epoch(model, loader, optimizer, scheduler, criterion, device, use_mixup=True):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Train')
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        
        if use_mixup and random.random() < 0.5:
            x, y_a, y_b, lam = mixup_data(x, y, alpha=0.2)
            outputs = model(x)
            loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
        else:
            outputs = model(x)
            loss = criterion(outputs, y)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.1f}%'})
    
    if scheduler is not None:
        scheduler.step()
    
    return total_loss / len(loader), correct / total


def evaluate(model, loader, criterion, device, idx_to_label):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    accuracy = (all_preds == all_labels).mean()
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    # Per-class metrics - use labels parameter to handle missing classes
    num_classes = len(idx_to_label)
    class_names = [idx_to_label[str(i)] for i in range(num_classes)]
    labels = list(range(num_classes))
    report = classification_report(all_labels, all_preds, labels=labels, 
                                   target_names=class_names, digits=3, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds, labels=labels)
    
    return total_loss / len(loader), accuracy, f1, report, cm


def main():
    # Paths
    data_dir = Path(__file__).parent / 'data_v4'
    checkpoint_dir = Path(__file__).parent / 'checkpoints_v4'
    checkpoint_dir.mkdir(exist_ok=True)
    
    print("="*60)
    print("MP-GCN Training - Corrected Version")
    print("- T=48 frames")
    print("- 3 streams (J, B, V)")
    print("- V' = 17 joints + objects")
    print("- NO rotation augmentation")
    print("="*60)
    
    # Check if data exists
    if not data_dir.exists():
        print(f"\nERROR: Data directory {data_dir} not found!")
        print("Please run prepare_all_classes_v4.py first.")
        return
    
    # Load data
    print("\nLoading data...")
    train_data = np.load(data_dir / 'train_data.npy')
    eval_data = np.load(data_dir / 'eval_data.npy')
    
    with open(data_dir / 'train_label.pkl', 'rb') as f:
        train_labels = pickle.load(f)
    with open(data_dir / 'eval_label.pkl', 'rb') as f:
        eval_labels = pickle.load(f)
    
    with open(data_dir / 'class_info.json', 'r') as f:
        class_info = json.load(f)
    
    num_classes = class_info['num_classes']
    num_nodes = class_info['num_nodes']
    idx_to_label = class_info['idx_to_label']
    
    print(f"Train data: {train_data.shape}")
    print(f"Eval data: {eval_data.shape}")
    print(f"Classes: {class_info['label_to_idx']}")
    print(f"Nodes (V'): {num_nodes}")
    
    # Create datasets
    train_dataset = PlaygroundDataset(train_data, train_labels, num_nodes, augment=True)
    eval_dataset = PlaygroundDataset(eval_data, eval_labels, num_nodes, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, 
                             num_workers=2, drop_last=True)
    eval_loader = DataLoader(eval_dataset, batch_size=16, shuffle=False, num_workers=2)
    
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    model = MPGCN(
        num_classes=num_classes,
        num_nodes=num_nodes,
        num_persons=4,
        in_channels=4,  # C*2 from stream generation
        hidden_channels=64,
        num_streams=3  # J, B, V
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    # Loss and optimizer
    criterion = FocalLoss(alpha=1.0, gamma=2.0, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, epochs=100, steps_per_epoch=len(train_loader),
        pct_start=0.1, anneal_strategy='cos'
    )
    
    # Training
    print("\nStarting training...")
    best_f1 = 0
    patience = 25
    patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
    
    for epoch in range(1, 101):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/100")
        print(f"{'='*60}")
        
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device
        )
        val_loss, val_acc, val_f1, report, cm = evaluate(
            model, eval_loader, criterion, device, idx_to_label
        )
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        
        print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {100*train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {100*val_acc:.2f}%, F1-macro: {val_f1:.4f}")
        
        # Save best model
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_acc': val_acc,
                'class_info': class_info
            }, checkpoint_dir / 'best_model.pth')
            
            print(f"\n*** New best model! F1: {val_f1:.4f} ***")
            print("\nClassification Report:")
            print(report)
            print("\nConfusion Matrix:")
            print(cm)
        else:
            patience_counter += 1
            
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping after {epoch} epochs")
            break
        
        # Periodic checkpoint
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'history': history
            }, checkpoint_dir / f'checkpoint_epoch_{epoch}.pth')
    
    # Save history
    with open(checkpoint_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "="*60)
    print("Training Complete!")
    print(f"Best F1-macro: {best_f1:.4f}")
    print(f"Model saved to: {checkpoint_dir / 'best_model.pth'}")
    print("="*60)


if __name__ == '__main__':
    main()
