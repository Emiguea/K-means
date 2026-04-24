# -*- coding: utf-8 -*-
"""
客户细分系统
"""

from .data_loader import DataLoader
from .rfm_model import RFMModel
from .clustering import KMeansClustering
from .visualization import Visualizer
from .analysis import ResultAnalyzer
from .main import CustomerSegmentation

# 深度聚类模块
try:
    from .deep_clustering import Autoencoder, DEC, DECTrainer
    from .dec_clustering import DECClustering
    DEEP_CLUSTERING_AVAILABLE = True
except ImportError:
    DEEP_CLUSTERING_AVAILABLE = False

__all__ = [
    'DataLoader',
    'RFMModel',
    'KMeansClustering',
    'Visualizer',
    'ResultAnalyzer',
    'CustomerSegmentation',
    'Autoencoder',
    'DEC',
    'DECTrainer',
    'DECClustering',
    'DEEP_CLUSTERING_AVAILABLE'
]
