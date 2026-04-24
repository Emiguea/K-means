# -*- coding: utf-8 -*-
"""
客户细分系统主程序
"""

import pandas as pd
import numpy as np
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import DATA_DIR, OUTPUT_DIR, CLUSTERING_CONFIG
from src.data_loader import DataLoader
from src.rfm_model import RFMModel
from src.clustering import KMeansClustering
from src.visualization import Visualizer
from src.analysis import ResultAnalyzer


class CustomerSegmentation:
    """客户细分系统主类"""

    def __init__(self, data_path=None, use_sample_data=True):
        """
        初始化客户细分系统

        Args:
            data_path (str, optional): 数据文件路径
            use_sample_data (bool): 是否使用示例数据
        """
        self.data_path = data_path
        self.use_sample_data = use_sample_data

        # 初始化各个组件
        self.data_loader = None
        self.rfm_model = None
        self.clustering = None
        self.visualizer = None
        self.analyzer = None

        # 结果数据
        self.rfm_data = None
        self.scored_data = None
        self.cluster_labels = None
        self.final_results = None

    def run(self, k_min=2, k_max=10, k_method='both',
            scoring_method='quantile', scoring_levels=5):
        """
        执行完整的客户细分流程

        Args:
            k_min (int): 最小K值
            k_max (int): 最大K值
            k_method (str): K值确定方法
            scoring_method (str): 评分方法
            scoring_levels (int): 评分等级数量

        Returns:
            pandas.DataFrame: 最终结果数据
        """
        print("=" * 80)
        print("客户细分系统启动")
        print("=" * 80)
        print()

        # 步骤1: 数据加载和预处理
        print("【步骤1】数据加载和预处理")
        print("-" * 80)
        self._load_and_preprocess_data()
        print()

        # 步骤2: RFM指标计算
        print("【步骤2】RFM指标计算")
        print("-" * 80)
        self._calculate_rfm()
        print()

        # 步骤3: RFM评分和熵权法
        print("【步骤3】RFM评分和熵权法确定权重")
        print("-" * 80)
        self._rfm_scoring_and_entropy(method=scoring_method, levels=scoring_levels)
        print()

        # 步骤4: K-means聚类
        print("【步骤4】K-means聚类分析")
        print("-" * 80)
        self._perform_clustering(k_min=k_min, k_max=k_max, method=k_method)
        print()

        # 步骤5: 结果分析
        print("【步骤5】聚类结果分析")
        print("-" * 80)
        self._analyze_results()
        print()

        # 步骤6: 可视化展示
        print("【步骤6】可视化展示")
        print("-" * 80)
        self._visualize_results()
        print()

        # 步骤7: 保存结果
        print("【步骤7】保存结果")
        print("-" * 80)
        self._save_results()
        print()

        print("=" * 80)
        print("客户细分分析完成！")
        print("=" * 80)
        print()
        print(f"所有结果已保存到: {OUTPUT_DIR}")

        return self.final_results

    def _load_and_preprocess_data(self):
        """加载和预处理数据"""
        self.data_loader = DataLoader()

        if self.use_sample_data:
            print("生成示例数据...")
            self.data_loader.generate_sample_data(n_customers=1000, n_transactions=5000)
        elif self.data_path:
            print(f"加载数据文件: {self.data_path}")
            self.data_loader.load_data(self.data_path)
        else:
            raise ValueError("请提供数据文件路径或设置use_sample_data=True")

        # 数据预处理
        print("执行数据预处理...")
        self.data_loader.preprocess_data()

    def _calculate_rfm(self):
        """计算RFM指标"""
        print("计算RFM指标...")
        self.rfm_data = self.data_loader.calculate_rfm()

        # 初始化RFM模型
        self.rfm_model = RFMModel(rfm_data=self.rfm_data)

    def _rfm_scoring_and_entropy(self, method='quantile', levels=5):
        """RFM评分和熵权法"""
        # 计算RFM评分
        print(f"计算RFM评分 (方法: {method}, 等级: {levels})...")
        self.scored_data = self.rfm_model.calculate_rfm_scores(method=method, levels=levels)

        # 熵权法确定权重
        print("使用熵权法确定指标权重...")
        weights = self.rfm_model.entropy_weight_method()

        # 计算综合得分
        print("计算客户价值综合得分...")
        self.rfm_model.calculate_composite_score()

    def _perform_clustering(self, k_min=2, k_max=10, method='both'):
        """执行K-means聚类"""
        # 获取聚类特征
        print("准备聚类特征...")
        features = self.rfm_model.get_features_for_clustering(use_scores=True, normalize=True)

        # 初始化聚类器
        self.clustering = KMeansClustering(random_state=42)

        # 确定最优K值
        print(f"确定最优K值 (K范围: {k_min}-{k_max}, 方法: {method})...")
        optimal_k = self.clustering.find_optimal_k(features, k_min=k_min, k_max=k_max, method=method)

        # 执行聚类
        print(f"执行K-means聚类 (K={optimal_k})...")
        self.cluster_labels = self.clustering.fit_predict(features, k=optimal_k)

        # 评估聚类效果
        print("评估聚类效果...")
        metrics = self.clustering.evaluate_clustering(features)

    def _analyze_results(self):
        """分析聚类结果"""
        # 获取最终结果数据
        self.final_results = self.rfm_model.get_composite_score().copy()
        self.final_results = self.clustering.add_cluster_labels(self.final_results)

        # 初始化分析器
        self.analyzer = ResultAnalyzer()

        # 分析聚类簇特征
        print("分析聚类簇特征...")
        self.analyzer.analyze_clusters(self.final_results)

        # 生成营销策略建议
        print("生成营销策略建议...")
        self.analyzer.generate_marketing_strategies()

    def _visualize_results(self):
        """可视化结果"""
        # 初始化可视化器
        self.visualizer = Visualizer()

        # 保存所有可视化图形
        print("生成可视化图形...")
        self.visualizer.save_all_visualizations(self.clustering, self.rfm_model)

    def _save_results(self):
        """保存结果"""
        # 保存分析结果
        print("保存分析结果...")
        self.analyzer.save_results(self.final_results)

    def get_results(self):
        """
        获取最终结果

        Returns:
            pandas.DataFrame: 最终结果数据
        """
        return self.final_results

    def get_cluster_profiles(self):
        """
        获取聚类簇特征画像

        Returns:
            dict: 聚类簇特征画像
        """
        if self.analyzer:
            return self.analyzer.get_cluster_profiles()
        return None

    def get_marketing_strategies(self):
        """
        获取营销策略建议

        Returns:
            dict: 营销策略建议
        """
        if self.analyzer:
            return self.analyzer.get_marketing_strategies()
        return None


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='客户细分系统')
    parser.add_argument('--data', type=str, help='数据文件路径')
    parser.add_argument('--sample', action='store_true', help='使用示例数据')
    parser.add_argument('--k_min', type=int, default=2, help='最小K值')
    parser.add_argument('--k_max', type=int, default=10, help='最大K值')
    parser.add_argument('--k_method', type=str, default='both',
                        choices=['elbow', 'silhouette', 'both'], help='K值确定方法')
    parser.add_argument('--scoring_method', type=str, default='quantile',
                        choices=['quantile', 'equal'], help='评分方法')
    parser.add_argument('--scoring_levels', type=int, default=5, help='评分等级数量')

    args = parser.parse_args()

    # 检查参数
    if not args.data and not args.sample:
        print("警告: 未指定数据文件，将使用示例数据进行演示")
        args.sample = True

    # 创建客户细分系统
    cs = CustomerSegmentation(
        data_path=args.data,
        use_sample_data=args.sample
    )

    # 执行客户细分
    results = cs.run(
        k_min=args.k_min,
        k_max=args.k_max,
        k_method=args.k_method,
        scoring_method=args.scoring_method,
        scoring_levels=args.scoring_levels
    )

    # 打印结果摘要
    print()
    print("=" * 80)
    print("结果摘要")
    print("=" * 80)

    # 聚类分布
    print("\n聚类分布:")
    cluster_counts = results['Cluster'].value_counts().sort_index()
    for cluster, count in cluster_counts.items():
        percentage = count / len(results) * 100
        print(f"  簇 {cluster}: {count} 个客户 ({percentage:.2f}%)")

    # 聚类特征
    profiles = cs.get_cluster_profiles()
    if profiles:
        print("\n聚类特征:")
        for cluster, profile in profiles.items():
            print(f"\n  簇 {cluster}:")
            print(f"    价值等级: {profile['characteristics']['value_level']}")
            print(f"    特征描述: {profile['characteristics']['description']}")

    print()
    print("=" * 80)
    print("客户细分分析完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()
