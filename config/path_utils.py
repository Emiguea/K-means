# -*- coding: utf-8 -*-
"""
健壮的路径处理工具模块
解决以下问题：
1. __file__ 在交互式环境中可能未定义
2. 脚本在子目录时正确定位项目根目录
3. 支持多种环境（开发、交互式、打包后）
"""

import os
import sys
from typing import Optional, List


def safe_get_script_dir() -> str:
    """
    安全获取当前脚本所在目录
    处理 __file__ 未定义的情况（如交互式环境）

    Returns:
        str: 脚本所在目录，如果无法确定则返回当前工作目录
    """
    try:
        # 尝试使用 __file__
        if '__file__' in globals():
            script_path = os.path.abspath(__file__)
            return os.path.dirname(script_path)
    except (NameError, AttributeError):
        pass

    # 回退方案：使用当前工作目录
    return os.getcwd()


def find_project_root(
    start_dir: Optional[str] = None,
    markers: Optional[List[str]] = None,
    max_levels: int = 10
) -> str:
    """
    从指定目录向上查找项目根目录
    通过查找标记文件/目录来确定

    Args:
        start_dir: 起始目录，默认为当前脚本目录
        markers: 标记文件/目录列表，用于识别项目根目录
                 默认为 ['src', 'requirements.txt', 'setup.py', 'pyproject.toml', '.git']
        max_levels: 最大向上查找层数

    Returns:
        str: 项目根目录路径，如果找不到则返回起始目录
    """
    if markers is None:
        markers = [
            'src',
            'requirements.txt',
            'setup.py',
            'pyproject.toml',
            '.git',
            'config',
        ]

    if start_dir is None:
        start_dir = safe_get_script_dir()

    current_dir = os.path.abspath(start_dir)

    for _ in range(max_levels):
        # 检查当前目录是否包含任何标记
        for marker in markers:
            marker_path = os.path.join(current_dir, marker)
            if os.path.exists(marker_path):
                # 额外检查：确保 src 目录存在（因为我们主要导入 src 下的模块）
                if os.path.exists(os.path.join(current_dir, 'src')):
                    return current_dir

        # 向上移动一级
        parent_dir = os.path.dirname(current_dir)
        if parent_dir == current_dir:
            # 到达根目录，停止查找
            break
        current_dir = parent_dir

    # 如果找不到标记，返回起始目录
    return start_dir


def add_project_to_path(
    project_root: Optional[str] = None,
    insert_at_start: bool = True
) -> str:
    """
    将项目根目录添加到 sys.path
    这是最核心的函数，用于解决导入问题

    Args:
        project_root: 项目根目录，如果为 None 则自动查找
        insert_at_start: 是否在 sys.path 开头插入（优先级更高）

    Returns:
        str: 已添加到 sys.path 的项目根目录
    """
    if project_root is None:
        project_root = find_project_root()

    # 规范化路径
    project_root = os.path.abspath(project_root)

    # 避免重复添加
    if project_root not in sys.path:
        if insert_at_start:
            sys.path.insert(0, project_root)
        else:
            sys.path.append(project_root)

    return project_root


def get_relative_path(base_path: str, relative_path: str) -> str:
    """
    获取相对于基路径的绝对路径
    处理跨平台路径问题

    Args:
        base_path: 基路径
        relative_path: 相对路径

    Returns:
        str: 绝对路径
    """
    return os.path.abspath(os.path.join(base_path, relative_path))


# 便捷函数：快速设置路径并返回项目根
def setup_path() -> str:
    """
    便捷函数：自动查找项目根目录并添加到 sys.path

    Returns:
        str: 项目根目录
    """
    return add_project_to_path()


# 用于调试的函数
def debug_path_info() -> dict:
    """
    获取当前路径信息，用于调试

    Returns:
        dict: 包含各种路径信息的字典
    """
    return {
        'sys.path': sys.path.copy(),
        'cwd': os.getcwd(),
        'script_dir': safe_get_script_dir(),
        'project_root': find_project_root(),
    }
