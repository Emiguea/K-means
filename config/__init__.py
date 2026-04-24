# -*- coding: utf-8 -*-
"""
配置模块
"""

from .settings import (
    BASE_DIR,
    DATA_DIR,
    OUTPUT_DIR,
    RFM_CONFIG,
    CLUSTERING_CONFIG,
    VISUALIZATION_CONFIG,
    SCORING_CONFIG,
    get_project_root,
    get_data_dir,
    get_output_dir,
    ensure_dirs
)

from .logging_config import (
    setup_logger,
    get_logger,
    debug,
    info,
    warning,
    error,
    critical
)

__all__ = [
    'BASE_DIR',
    'DATA_DIR',
    'OUTPUT_DIR',
    'RFM_CONFIG',
    'CLUSTERING_CONFIG',
    'VISUALIZATION_CONFIG',
    'SCORING_CONFIG',
    'get_project_root',
    'get_data_dir',
    'get_output_dir',
    'ensure_dirs',
    'setup_logger',
    'get_logger',
    'debug',
    'info',
    'warning',
    'error',
    'critical'
]
