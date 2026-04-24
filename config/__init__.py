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

from .path_utils import (
    safe_get_script_dir,
    find_project_root,
    add_project_to_path,
    setup_path,
    get_relative_path,
    debug_path_info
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
    'critical',
    'safe_get_script_dir',
    'find_project_root',
    'add_project_to_path',
    'setup_path',
    'get_relative_path',
    'debug_path_info'
]
