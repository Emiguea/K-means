# -*- coding: utf-8 -*-
"""
测试模块导入
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print('Testing module imports...')
print('=' * 60)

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
        print(f'[OK] {class_name} from {module_name}')
    except Exception as e:
        print(f'[ERROR] {class_name} from {module_name}: {e}')
        all_ok = False

print('=' * 60)
if all_ok:
    print('All modules imported successfully!')
else:
    print('Some modules failed to import.')
