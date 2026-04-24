# -*- coding: utf-8 -*-
"""
DEC深度聚类基本功能测试脚本

路径处理：使用内联的项目根目录查找函数
"""

import os
import sys
import numpy as np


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

print("=" * 60)
print("DEC depth clustering basic function test")
print("=" * 60)

# 测试导入
print("\n[1/5] Testing module import...")
try:
    from src.deep_clustering import Autoencoder, DEC, DECTrainer
    from src.dec_clustering import DECClustering
    print("  [OK] All modules imported successfully")
except ImportError as e:
    print(f"  [ERROR] Import failed: {e}")
    sys.exit(1)

# 创建测试数据
print("\n[2/5] Creating test data...")
np.random.seed(42)
n_samples = 200
features = np.random.randn(n_samples, 4)  # 4-dimensional features (R, F, M, P)
print(f"  [OK] Input feature shape: {features.shape}")

# 初始化DEC聚类
print("\n[3/5] Initializing DEC clustering...")
try:
    dec = DECClustering(
        random_state=42,
        device='cpu',
        clustering_config={
            'k_min': 2,
            'k_max': 5,
            'latent_dim': 4,
            'hidden_dims': [8],
            'pretrain_epochs': 5,
            'pretrain_batch_size': 32,
            'pretrain_lr': 1e-3,
            'finetune_epochs': 5,
            'finetune_batch_size': 32,
            'finetune_lr': 1e-4,
            'gamma': 1.0,
            'activation': 'relu',
            'dropout': 0.1,
        }
    )
    print("  [OK] DECClustering initialized successfully")
except Exception as e:
    print(f"  [ERROR] Initialization failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 测试确定最优K值
print("\n[4/5] Testing optimal K determination...")
try:
    optimal_k = dec.find_optimal_k(features, k_min=2, k_max=4, method='elbow')
    print(f"  [OK] Optimal K: {optimal_k}")
except Exception as e:
    print(f"  [ERROR] K determination failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 测试fit_predict
print("\n[5/5] Testing fit_predict...")
try:
    labels, embeddings = dec.fit_predict(features, k=optimal_k, return_embeddings=True)
    print(f"  [OK] Cluster labels shape: {labels.shape}")
    print(f"  [OK] Embeddings shape: {embeddings.shape}")
    print(f"  [OK] Unique cluster labels: {np.unique(labels)}")

    # 测试evaluate_clustering
    print("\n[Extra] Testing evaluate_clustering...")
    metrics = dec.evaluate_clustering(features, labels)
    print("  [OK] Evaluation metrics:")
    for key, value in metrics.items():
        if value is not None:
            print(f"    - {key}: {value}")

except Exception as e:
    print(f"  [ERROR] fit_predict failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("[OK] All DEC clustering function tests passed!")
print("=" * 60)
