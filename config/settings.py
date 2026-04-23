# -*- coding: utf-8 -*-
"""
配置文件
"""

import os


def get_project_root():
    """
    获取项目根目录

    Returns:
        str: 项目根目录的绝对路径
    """
    # 当前文件路径: config/settings.py
    # 向上两级是项目根目录
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_data_dir():
    """获取数据目录"""
    return os.path.join(get_project_root(), 'data')


def get_output_dir():
    """获取输出目录"""
    return os.path.join(get_project_root(), 'output')


def ensure_dirs():
    """确保必要的目录存在"""
    os.makedirs(get_output_dir(), exist_ok=True)
    os.makedirs(get_data_dir(), exist_ok=True)


# 项目根目录
BASE_DIR = get_project_root()

# 数据目录
DATA_DIR = get_data_dir()

# 输出目录
OUTPUT_DIR = get_output_dir()

# 确保目录存在
ensure_dirs()

# RFM模型配置
RFM_CONFIG = {
    'recency_column': 'Recency',
    'frequency_column': 'Frequency',
    'monetary_column': 'Monetary',
    'profit_column': 'Profit',
}

# 聚类配置
CLUSTERING_CONFIG = {
    'k_min': 2,
    'k_max': 10,
    'random_state': 42,
    'max_iter': 300,
    'n_init': 10,
}

# 可视化配置
VISUALIZATION_CONFIG = {
    'figure_size': (12, 8),
    'dpi': 150,
    'font_size': 12,
    'colors': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'],
}

# 评分配置
SCORING_CONFIG = {
    'method': 'quantile',  # quantile 或 equal
    'levels': 5,
}
