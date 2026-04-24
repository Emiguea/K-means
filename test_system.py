# -*- coding: utf-8 -*-
"""
测试整个系统功能
"""

import sys
import os
import warnings

# 忽略警告
warnings.filterwarnings('ignore')

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.rfm_model import RFMModel
from src.clustering import KMeansClustering
from src.visualization import Visualizer
from src.analysis import ResultAnalyzer


def test_data_loader():
    """测试数据加载器"""
    print("\n" + "=" * 60)
    print("Testing DataLoader...")
    print("=" * 60)
    
    data_loader = DataLoader()
    
    # 生成示例数据
    print("Generating sample data...")
    raw_data = data_loader.generate_sample_data(n_customers=100, n_transactions=500)
    print(f"Sample data shape: {raw_data.shape}")
    print(f"Columns: {list(raw_data.columns)}")
    
    # 预处理数据
    print("\nPreprocessing data...")
    processed_data = data_loader.preprocess_data()
    print(f"Processed data shape: {processed_data.shape}")
    
    # 计算RFM指标
    print("\nCalculating RFM metrics...")
    rfm_data = data_loader.calculate_rfm()
    print(f"RFM data shape: {rfm_data.shape}")
    print(f"RFM columns: {list(rfm_data.columns)}")
    
    return rfm_data


def test_rfm_model(rfm_data):
    """测试RFM模型"""
    print("\n" + "=" * 60)
    print("Testing RFMModel...")
    print("=" * 60)
    
    rfm_model = RFMModel(rfm_data=rfm_data)
    
    # 计算RFM评分
    print("Calculating RFM scores...")
    scored_data = rfm_model.calculate_rfm_scores(method='quantile', levels=5)
    print(f"Scored data shape: {scored_data.shape}")
    
    # 熵权法确定权重
    print("\nCalculating weights using entropy method...")
    weights = rfm_model.entropy_weight_method()
    print(f"Weights: {weights}")
    
    # 计算综合得分
    print("\nCalculating composite scores...")
    composite_score = rfm_model.calculate_composite_score()
    print(f"Composite score data shape: {composite_score.shape}")
    
    # 获取聚类特征
    print("\nGetting features for clustering...")
    features = rfm_model.get_features_for_clustering(use_scores=True, normalize=True)
    print(f"Features shape: {features.shape}")
    
    return rfm_model, features


def test_clustering(features):
    """测试K-means聚类"""
    print("\n" + "=" * 60)
    print("Testing KMeansClustering...")
    print("=" * 60)
    
    clustering = KMeansClustering(random_state=42)
    
    # 确定最优K值
    print("Finding optimal K value...")
    optimal_k = clustering.find_optimal_k(features, k_min=2, k_max=5, method='both')
    print(f"Optimal K: {optimal_k}")
    
    # 执行聚类
    print("\nPerforming K-means clustering...")
    labels = clustering.fit_predict(features, k=optimal_k)
    print(f"Cluster labels shape: {labels.shape}")
    print(f"Unique clusters: {list(set(labels))}")
    
    # 评估聚类效果
    print("\nEvaluating clustering...")
    metrics = clustering.evaluate_clustering(features)
    print(f"Clustering metrics: {metrics}")
    
    return clustering


def test_analysis(scored_data, cluster_labels):
    """测试结果分析"""
    print("\n" + "=" * 60)
    print("Testing ResultAnalyzer...")
    print("=" * 60)
    
    # 添加聚类标签
    data = scored_data.copy()
    data['Cluster'] = cluster_labels
    
    analyzer = ResultAnalyzer()
    
    # 分析聚类特征
    print("Analyzing cluster profiles...")
    profiles = analyzer.analyze_clusters(data)
    
    for cluster, profile in profiles.items():
        print(f"\nCluster {cluster}:")
        print(f"  Customer count: {profile['customer_count']}")
        print(f"  Value level: {profile['characteristics']['value_level']}")
        print(f"  Description: {profile['characteristics']['description']}")
    
    # 生成营销策略
    print("\nGenerating marketing strategies...")
    strategies = analyzer.generate_marketing_strategies()
    
    for cluster, strategy in strategies.items():
        print(f"\nCluster {cluster} - {strategy['cluster_name']}:")
        print(f"  Priority: {strategy['priority']}")
    
    return analyzer


def main():
    """主测试函数"""
    print("\n" + "=" * 60)
    print("Customer Segmentation System Test")
    print("=" * 60)
    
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
            clustering.get_cluster_labels()
        )
        
        print("\n" + "=" * 60)
        print("All tests passed successfully!")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
