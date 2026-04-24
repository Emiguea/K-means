# -*- coding: utf-8 -*-
"""
测试模块导入
"""

import sys
import os
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

# 获取项目根目录并添加到sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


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
