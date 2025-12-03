"""
MP-GCN: Multi-Person Graph Convolutional Network for Playground Activity Recognition
"""

from .model import MPGCN, load_model
from .preprocessing import generate_streams, build_graph, create_sliding_windows
from .inference import ActivityRecognizer

__version__ = '1.0.0'
__all__ = [
    'MPGCN',
    'load_model',
    'generate_streams',
    'build_graph',
    'create_sliding_windows',
    'ActivityRecognizer',
]
