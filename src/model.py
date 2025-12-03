"""
MP-GCN: Multi-Person Graph Convolutional Network for Playground Activity Recognition

This model performs skeleton-based action recognition using:
- Spatial Graph Convolution (modeling relationships between joints)
- Temporal Convolution (modeling motion over time)
- Multi-stream architecture (Joint, Bone, Velocity)

Architecture:
    Input: (N, 3, C, T, V, M) where:
        - N: batch size
        - 3: number of streams (joint, bone, velocity)
        - C: input channels (4 = x, y, rel_x, rel_y)
        - T: temporal frames (48)
        - V: number of nodes (25 = 17 joints + 8 objects)
        - M: max persons (4)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialGraphConv(nn.Module):
    """
    Spatial Graph Convolution Layer.
    
    Applies graph convolution over the spatial dimension (joints/nodes).
    Uses learnable adjacency matrices to model relationships between nodes.
    """
    
    def __init__(self, in_channels: int, out_channels: int, num_nodes: int, num_subsets: int = 3):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            num_nodes: Total number of nodes (V * M = joints * persons)
            num_subsets: Number of adjacency matrix subsets (default: 3)
        """
        super().__init__()
        self.num_subsets = num_subsets
        
        # Learnable adjacency matrices for different spatial relationships
        self.A = nn.Parameter(torch.randn(num_subsets, num_nodes, num_nodes) * 0.01)
        
        # Convolution to combine subset outputs
        self.conv = nn.Conv2d(in_channels * num_subsets, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (N, C, T, V)
        Returns:
            Output tensor of shape (N, C', T, V)
        """
        N, C, T, V = x.shape
        
        # Apply graph convolution for each adjacency subset
        outputs = []
        for k in range(self.num_subsets):
            # Softmax to normalize adjacency weights
            A_k = F.softmax(self.A[k], dim=-1)
            # Graph convolution: aggregate neighbor features
            out = torch.einsum('nctv,vw->nctw', x, A_k)
            outputs.append(out)
        
        # Concatenate and apply 1x1 convolution
        x = torch.cat(outputs, dim=1)
        x = self.conv(x)
        x = self.bn(x)
        
        return F.relu(x)


class TemporalConv(nn.Module):
    """
    Temporal Convolution Layer.
    
    Applies 1D convolution over the temporal dimension with configurable
    kernel size, stride, and dilation for multi-scale temporal modeling.
    """
    
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int = 9, stride: int = 1, dilation: int = 1):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Temporal kernel size (default: 9)
            stride: Temporal stride (default: 1)
            dilation: Temporal dilation (default: 1)
        """
        super().__init__()
        
        # Calculate padding to maintain temporal dimension (when stride=1)
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(kernel_size, 1),
            stride=(stride, 1),
            padding=(pad, 0),
            dilation=(dilation, 1)
        )
        self.bn = nn.BatchNorm2d(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (N, C, T, V)
        Returns:
            Output tensor of shape (N, C', T', V)
        """
        return F.relu(self.bn(self.conv(x)))


class STGCNBlock(nn.Module):
    """
    Spatial-Temporal Graph Convolutional Block.
    
    Combines spatial graph convolution with temporal convolution,
    plus a residual connection for better gradient flow.
    """
    
    def __init__(self, in_channels: int, out_channels: int, num_nodes: int, stride: int = 1):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            num_nodes: Total number of nodes
            stride: Temporal stride for downsampling (default: 1)
        """
        super().__init__()
        
        self.spatial = SpatialGraphConv(in_channels, out_channels, num_nodes)
        self.temporal = TemporalConv(out_channels, out_channels, stride=stride)
        
        # Residual connection (with projection if dimensions change)
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Identity()
        
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (N, C, T, V)
        Returns:
            Output tensor of shape (N, C', T', V)
        """
        res = self.residual(x)
        x = self.spatial(x)
        x = self.temporal(x)
        x = self.dropout(x)
        return F.relu(x + res)


class MPGCN(nn.Module):
    """
    Multi-Person Graph Convolutional Network for Activity Recognition.
    
    Features:
    - 3-stream architecture (Joint, Bone, Velocity)
    - 5-layer ST-GCN backbone per stream
    - Global average pooling + FC classifier
    
    Input shape: (N, 3, 4, 48, 25, 4)
        - N: batch size
        - 3: streams
        - 4: channels (x, y, rel_x, rel_y)
        - 48: frames
        - 25: nodes (17 joints + 8 objects)
        - 4: max persons
    """
    
    def __init__(self, num_classes: int, num_nodes: int = 25, 
                 num_persons: int = 4, in_channels: int = 4,
                 hidden_channels: int = 64, num_streams: int = 3):
        """
        Args:
            num_classes: Number of activity classes
            num_nodes: Number of nodes per person (default: 25)
            num_persons: Maximum number of persons (default: 4)
            in_channels: Input feature channels (default: 4)
            hidden_channels: Base hidden channel size (default: 64)
            num_streams: Number of input streams (default: 3)
        """
        super().__init__()
        
        self.num_streams = num_streams
        total_nodes = num_nodes * num_persons  # Flatten persons into nodes
        
        # Create separate ST-GCN backbone for each stream
        self.streams = nn.ModuleList([
            nn.Sequential(
                STGCNBlock(in_channels, hidden_channels, total_nodes),
                STGCNBlock(hidden_channels, hidden_channels, total_nodes),
                STGCNBlock(hidden_channels, hidden_channels * 2, total_nodes, stride=2),
                STGCNBlock(hidden_channels * 2, hidden_channels * 2, total_nodes),
                STGCNBlock(hidden_channels * 2, hidden_channels * 4, total_nodes, stride=2),
            ) for _ in range(num_streams)
        ])
        
        # Global pooling and classifier
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(hidden_channels * 4 * num_streams, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (N, S, C, T, V, M)
               S=streams, C=channels, T=frames, V=nodes, M=persons
        Returns:
            Class logits of shape (N, num_classes)
        """
        N = x.shape[0]
        
        stream_features = []
        for s in range(self.num_streams):
            # Extract stream: (N, C, T, V, M)
            xs = x[:, s]
            
            # Reshape to merge V and M: (N, C, T, V*M)
            xs = xs.permute(0, 1, 2, 4, 3).contiguous()
            xs = xs.view(N, xs.shape[1], xs.shape[2], -1)
            
            # Apply ST-GCN backbone
            xs = self.streams[s](xs)
            
            # Global pooling: (N, C', 1, 1) -> (N, C')
            xs = self.pool(xs).view(N, -1)
            stream_features.append(xs)
        
        # Concatenate stream features and classify
        x = torch.cat(stream_features, dim=1)
        x = self.fc(x)
        
        return x


def load_model(checkpoint_path: str, device: torch.device = None) -> tuple:
    """
    Load a trained MP-GCN model from checkpoint.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        device: Device to load model on (default: auto-detect)
    
    Returns:
        Tuple of (model, class_info dict)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_info = checkpoint['class_info']
    
    model = MPGCN(
        num_classes=class_info['num_classes'],
        num_nodes=class_info['num_nodes'],
        num_persons=4,
        in_channels=4,
        hidden_channels=64,
        num_streams=3
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, class_info
