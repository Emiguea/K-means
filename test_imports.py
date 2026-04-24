# -*- coding: utf-8 -*-
"""
测试模块导入

路径处理：使用内联的项目根目录查找函数
"""

import sys
import os
import logging


def _inline_find_project_root(
    start_dir: str = None,
    markers: list = None,
    max_levels: int = 10
) -> str:
    """
    内联的项目根目录查找函数
    """
    if markers is None:
        markers = ['src', 'requirements.txt', 'setup.py', 'pyproject.toml', '.git', 'config']

    if start_dir is None:
        try:
            if '__file__' in dir():
                script_path = os.path.abspath(__file__)
                start_dir = os.path.dirname(script_path)
            else:
                start_dir = os.getcwd()
        except (NameError, AttributeError):
            start_dir = os.getcwd()

    current_dir = os.path.abspath(start_dir)

    for _ in range(max_levels):
        has_src = os.path.exists(os.path.join(current_dir, 'src'))
        if has_src:
            return current_dir

        parent_dir = os.path.dirname(current_dir)
        if parent_dir == current_dir:
            break
        current_dir = parent_dir

    return start_dir


# 路径初始化
PROJECT_ROOT = _inline_find_project_root()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def test_imports():
    """测试所有模块导入"""
    logger.info("Testing module imports...")
    logger.info("=" * 60)

    modules = [
        ('DataLoader', 'src.data_loader'),
        ('RFMModel', 'src.rfm_model'),
        ('KMeansClustering', 'src.clustering'),
        ('Visualizer', 'src.visualization'),
        ('ResultAnalyzer', 'src.analysis'),
        ('CustomerSegmentation', 'src.main'),
    ]

    all_ok = True
    for class_name, module_name in modules:
        try:
            module = __import__(module_name, fromlist=[class_name])
            getattr(module, class_name)
            logger.info(f"[OK] {class_name} from {module_name}")
        except Exception as e:
            logger.error(f"[ERROR] {class_name} from {module_name}: {e}")
            import traceback
            traceback.print_exc()
            all_ok = False

    logger.info("=" * 60)
    if all_ok:
        logger.info("All modules imported successfully!")
    else:
        logger.error("Some modules failed to import.")

    return all_ok


if __name__ == '__main__':
    success = test_imports()
    sys.exit(0 if success else 1)
