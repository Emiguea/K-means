# -*- coding: utf-8 -*-
"""
测试整个系统功能

路径处理：使用内联的项目根目录查找函数
"""

import sys
import os
import warnings
import logging

# 忽略警告
warnings.filterwarnings('ignore')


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

# 导入项目模块
from src.data_loader import DataLoader
from src.rfm_model import RFMModel
from src.clustering import KMeansClustering
from src.visualization import Visualizer
from src.analysis import ResultAnalyzer


def test_data_loader():
    """测试数据加载器"""
    logger.info("\n" + "=" * 60)
    logger.info("Testing DataLoader...")
    logger.info("=" * 60)

    output_dir = os.path.join(PROJECT_ROOT, 'output')
    data_dir = os.path.join(PROJECT_ROOT, 'data')

    # 确保目录存在
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    data_loader = DataLoader(data_dir=data_dir)

    # 生成示例数据
    logger.info("Generating sample data...")
    raw_data = data_loader.generate_sample_data(
        n_customers=100,
        n_transactions=500,
        save_to_disk=True
    )
    logger.info(f"Sample data shape: {raw_data.shape}")
    logger.info(f"Columns: {list(raw_data.columns)}")

    # 预处理数据
    logger.info("\nPreprocessing data...")
    processed_data = data_loader.preprocess_data()
    logger.info(f"Processed data shape: {processed_data.shape}")

    # 计算RFM指标
    logger.info("\nCalculating RFM metrics...")
    rfm_data = data_loader.calculate_rfm()
    logger.info(f"RFM data shape: {rfm_data.shape}")
    logger.info(f"RFM columns: {list(rfm_data.columns)}")

    return rfm_data


def test_rfm_model(rfm_data):
    """测试RFM模型"""
    logger.info("\n" + "=" * 60)
    logger.info("Testing RFMModel...")
    logger.info("=" * 60)

    rfm_model = RFMModel(rfm_data=rfm_data)

    # 计算RFM评分
    logger.info("Calculating RFM scores...")
    scored_data = rfm_model.calculate_rfm_scores(method='quantile', levels=5)
    logger.info(f"Scored data shape: {scored_data.shape}")

    # 熵权法确定权重
    logger.info("\nCalculating weights using entropy method...")
    weights = rfm_model.entropy_weight_method()
    logger.info(f"Weights: {weights}")

    # 计算综合得分
    logger.info("\nCalculating composite scores...")
    composite_score = rfm_model.calculate_composite_score()
    logger.info(f"Composite score data shape: {composite_score.shape}")

    # 获取聚类特征
    logger.info("\nGetting features for clustering...")
    features = rfm_model.get_features_for_clustering(use_scores=True, normalize=True)
    logger.info(f"Features shape: {features.shape}")

    return rfm_model, features


def test_clustering(features):
    """测试K-means聚类"""
    logger.info("\n" + "=" * 60)
    logger.info("Testing KMeansClustering...")
    logger.info("=" * 60)

    clustering = KMeansClustering(
        random_state=42,
        clustering_config={
            'k_min': 2,
            'k_max': 5,
            'max_iter': 300,
            'n_init': 10,
        }
    )

    # 确定最优K值
    logger.info("Finding optimal K value...")
    optimal_k = clustering.find_optimal_k(features, k_min=2, k_max=5, method='both')
    logger.info(f"Optimal K: {optimal_k}")

    # 执行聚类
    logger.info("\nPerforming K-means clustering...")
    labels = clustering.fit_predict(features, k=optimal_k)
    logger.info(f"Cluster labels shape: {labels.shape}")
    logger.info(f"Unique clusters: {list(set(labels))}")

    # 评估聚类效果
    logger.info("\nEvaluating clustering...")
    metrics = clustering.evaluate_clustering(features)
    logger.info(f"Clustering metrics: {metrics}")

    return clustering


def test_analysis(scored_data, cluster_labels, output_dir):
    """测试结果分析"""
    logger.info("\n" + "=" * 60)
    logger.info("Testing ResultAnalyzer...")
    logger.info("=" * 60)

    # 添加聚类标签
    data = scored_data.copy()
    data['Cluster'] = cluster_labels

    analyzer = ResultAnalyzer(output_dir=output_dir)

    # 分析聚类特征
    logger.info("Analyzing cluster profiles...")
    profiles = analyzer.analyze_clusters(data)

    for cluster, profile in profiles.items():
        logger.info(f"\nCluster {cluster}:")
        logger.info(f"  Customer count: {profile['customer_count']}")
        logger.info(f"  Value level: {profile['characteristics']['value_level']}")
        logger.info(f"  Description: {profile['characteristics']['description']}")

    # 生成营销策略
    logger.info("\nGenerating marketing strategies...")
    strategies = analyzer.generate_marketing_strategies()

    for cluster, strategy in strategies.items():
        logger.info(f"\nCluster {cluster} - {strategy['cluster_name']}:")
        logger.info(f"  Priority: {strategy['priority']}")

    return analyzer


def main():
    """主测试函数"""
    logger.info("\n" + "=" * 60)
    logger.info("Customer Segmentation System Test")
    logger.info("=" * 60)

    output_dir = os.path.join(PROJECT_ROOT, 'output')

    try:
        # 测试数据加载
        rfm_data = test_data_loader()

        # 测试RFM模型
        rfm_model, features = test_rfm_model(rfm_data)

        # 测试聚类
        clustering = test_clustering(features)

        # 测试分析
        analyzer = test_analysis(
            rfm_model.get_composite_score(),
            clustering.get_cluster_labels(),
            output_dir
        )

        logger.info("\n" + "=" * 60)
        logger.info("All tests passed successfully!")
        logger.info("=" * 60)

        return True

    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
