# -*- coding: utf-8 -*-
"""
日志配置模块
"""

import logging
import os
import sys
from typing import Optional


def setup_logger(
    name: str = "customer_segmentation",
    level: str = "INFO",
    log_to_console: bool = True,
    log_to_file: bool = False,
    log_file_path: Optional[str] = None,
    format_string: Optional[str] = None,
    silent: bool = False
) -> logging.Logger:
    """
    配置日志器

    Args:
        name: 日志器名称
        level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_to_console: 是否输出到控制台
        log_to_file: 是否输出到文件
        log_file_path: 日志文件路径
        format_string: 日志格式字符串
        silent: 是否静默模式（完全不输出）

    Returns:
        logging.Logger: 配置好的日志器
    """
    # 获取或创建日志器
    logger = logging.getLogger(name)

    # 避免重复添加处理器
    if logger.handlers:
        return logger

    # 设置日志级别
    log_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(log_level)

    # 静默模式：不添加任何处理器
    if silent:
        # 添加一个空处理器以避免"No handlers found"警告
        logger.addHandler(logging.NullHandler())
        return logger

    # 设置默认格式
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    formatter = logging.Formatter(format_string)

    # 控制台处理器
    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # 文件处理器
    if log_to_file and log_file_path:
        # 确保目录存在
        log_dir = os.path.dirname(log_file_path)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir)

        file_handler = logging.FileHandler(log_file_path, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "customer_segmentation") -> logging.Logger:
    """
    获取日志器

    Args:
        name: 日志器名称

    Returns:
        logging.Logger: 日志器实例
    """
    logger = logging.getLogger(name)

    # 如果日志器没有配置，使用默认配置
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())

    return logger


# 便捷函数
def debug(msg: str, *args, **kwargs):
    """输出DEBUG级别日志"""
    get_logger().debug(msg, *args, **kwargs)


def info(msg: str, *args, **kwargs):
    """输出INFO级别日志"""
    get_logger().info(msg, *args, **kwargs)


def warning(msg: str, *args, **kwargs):
    """输出WARNING级别日志"""
    get_logger().warning(msg, *args, **kwargs)


def error(msg: str, *args, **kwargs):
    """输出ERROR级别日志"""
    get_logger().error(msg, *args, **kwargs)


def critical(msg: str, *args, **kwargs):
    """输出CRITICAL级别日志"""
    get_logger().critical(msg, *args, **kwargs)
