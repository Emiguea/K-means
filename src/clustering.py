# -*- coding: utf-8 -*-
"""
K-means聚类模块
"""

import pandas as pd
import numpy as np
import os
import logging

# 获取日志器
logger = logging.getLogger(__name__)


class KMeansClustering:
    """K-means聚类类"""

    def __init__(self, random_state=42, clustering_config=None):
        """
        初始化K-means聚类

        Args:
            random_state (int): 随机种子
            clustering_config (dict, optional): 聚类配置
        """
        self.random_state = random_state
        self.clustering_config = clustering_config or {
            'k_min': 2,
            'k_max': 10,
            'max_iter': 300,
            'n_init': 10,
        }
        self.optimal_k = None
        self.inertias = {}
        self.silhouette_scores = {}
        self.kmeans_model = None
        self.cluster_labels = None
        self.cluster_centers = None

    def find_optimal_k_elbow(self, features, k_min=None, k_max=None):
        """
        手肘法确定最优K值

        Args:
            features (numpy.ndarray): 特征矩阵
            k_min (int): 最小K值
            k_max (int): 最大K值

        Returns:
            int: 推荐的最优K值
        """
        from sklearn.cluster import KMeans

        k_min = k_min or self.clustering_config.get('k_min', 2)
        k_max = k_max or self.clustering_config.get('k_max', 10)

        logger.info(f"开始执行手肘法，K值范围: {k_min} - {k_max}")

        self.inertias = {}

        for k in range(k_min, k_max + 1):
            kmeans = KMeans(
                n_clusters=k,
                init='k-means++',
                max_iter=self.clustering_config.get('max_iter', 300),
                n_init=self.clustering_config.get('n_init', 10),
                random_state=self.random_state
            )
            kmeans.fit(features)
            self.inertias[k] = kmeans.inertia_

        # 计算手肘点（寻找惯性变化率最大的点）
        inertia_values = list(self.inertias.values())
        k_values = list(self.inertias.keys())

        # 计算斜率
        slopes = []
        for i in range(len(inertia_values) - 1):
            slope = inertia_values[i] - inertia_values[i + 1]
            slopes.append(slope)

        # 寻找斜率变化最大的点
        slope_changes = []
        for i in range(len(slopes) - 1):
            slope_change = slopes[i] - slopes[i + 1]
            slope_changes.append(slope_change)

        # 选择斜率变化最大的K值作为推荐
        if slope_changes:
            max_change_idx = np.argmax(slope_changes)
            elbow_k = k_values[max_change_idx + 1]
        else:
            elbow_k = k_values[len(k_values) // 2]

        logger.info("手肘法完成，各K值惯性:")
        for k, inertia in self.inertias.items():
            logger.debug(f"  K={k}: {inertia:.4f}")
        logger.info(f"手肘法推荐最优K值: {elbow_k}")

        return elbow_k

    def find_optimal_k_silhouette(self, features, k_min=None, k_max=None):
        """
        轮廓系数法确定最优K值

        Args:
            features (numpy.ndarray): 特征矩阵
            k_min (int): 最小K值
            k_max (int): 最大K值

        Returns:
            int: 推荐的最优K值
        """
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        k_min = k_min or self.clustering_config.get('k_min', 2)
        k_max = k_max or self.clustering_config.get('k_max', 10)

        logger.info(f"开始执行轮廓系数法，K值范围: {k_min} - {k_max}")

        self.silhouette_scores = {}

        for k in range(k_min, k_max + 1):
            kmeans = KMeans(
                n_clusters=k,
                init='k-means++',
                max_iter=self.clustering_config.get('max_iter', 300),
                n_init=self.clustering_config.get('n_init', 10),
                random_state=self.random_state
            )
            labels = kmeans.fit_predict(features)

            # 计算轮廓系数
            if k > 1:
                silhouette_avg = silhouette_score(features, labels)
                self.silhouette_scores[k] = silhouette_avg

        # 选择轮廓系数最大的K值
        if self.silhouette_scores:
            silhouette_k = max(self.silhouette_scores, key=self.silhouette_scores.get)
        else:
            silhouette_k = k_min

        logger.info("轮廓系数法完成，各K值轮廓系数:")
        for k, score in self.silhouette_scores.items():
            logger.debug(f"  K={k}: {score:.4f}")
        logger.info(f"轮廓系数法推荐最优K值: {silhouette_k}")

        return silhouette_k

    def find_optimal_k(self, features, k_min=None, k_max=None, method='both'):
        """
        综合手肘法和轮廓系数法确定最优K值

        Args:
            features (numpy.ndarray): 特征矩阵
            k_min (int): 最小K值
            k_max (int): 最大K值
            method (str): 方法选择，'elbow'、'silhouette' 或 'both'

        Returns:
            int: 最优K值
        """
        logger.info("=" * 60)
        logger.info("开始确定最优K值")
        logger.info("=" * 60)

        k_min = k_min or self.clustering_config.get('k_min', 2)
        k_max = k_max or self.clustering_config.get('k_max', 10)

        if method == 'both':
            # 同时使用两种方法
            elbow_k = self.find_optimal_k_elbow(features, k_min, k_max)
            silhouette_k = self.find_optimal_k_silhouette(features, k_min, k_max)

            # 如果两种方法结果一致，直接使用
            if elbow_k == silhouette_k:
                self.optimal_k = elbow_k
            else:
                # 选择轮廓系数更高的K值
                if self.silhouette_scores.get(elbow_k, 0) >= self.silhouette_scores.get(silhouette_k, 0):
                    self.optimal_k = elbow_k
                else:
                    self.optimal_k = silhouette_k

            logger.info(f"手肘法推荐: K={elbow_k}")
            logger.info(f"轮廓系数法推荐: K={silhouette_k}")
            logger.info(f"最终确定最优K值: K={self.optimal_k}")

        elif method == 'elbow':
            self.optimal_k = self.find_optimal_k_elbow(features, k_min, k_max)
        elif method == 'silhouette':
            self.optimal_k = self.find_optimal_k_silhouette(features, k_min, k_max)
        else:
            raise ValueError(f"未知的方法: {method}")

        return self.optimal_k

    def fit_predict(self, features, k=None):
        """
        执行K-means聚类

        Args:
            features (numpy.ndarray): 特征矩阵
            k (int, optional): 聚类数量，如果未指定则使用最优K值

        Returns:
            numpy.ndarray: 聚类标签
        """
        from sklearn.cluster import KMeans

        if k is None:
            if self.optimal_k is None:
                raise ValueError("请先确定最优K值或手动指定k值")
            k = self.optimal_k

        logger.info(f"开始执行K-means聚类，K={k}")

        # 创建K-means模型
        self.kmeans_model = KMeans(
            n_clusters=k,
            init='k-means++',
            max_iter=self.clustering_config.get('max_iter', 300),
            n_init=self.clustering_config.get('n_init', 10),
            random_state=self.random_state
        )

        # 执行聚类
        self.cluster_labels = self.kmeans_model.fit_predict(features)
        self.cluster_centers = self.kmeans_model.cluster_centers_

        logger.info(f"K-means聚类完成，共 {k} 个簇")
        logger.info("聚类分布:")
        unique, counts = np.unique(self.cluster_labels, return_counts=True)
        for cluster, count in zip(unique, counts):
            logger.debug(f"  簇 {cluster}: {count} 个样本 ({count / len(self.cluster_labels) * 100:.2f}%)")

        return self.cluster_labels

    def evaluate_clustering(self, features, labels=None):
        """
        评估聚类效果

        Args:
            features (numpy.ndarray): 特征矩阵
            labels (numpy.ndarray, optional): 聚类标签

        Returns:
            dict: 评估指标
        """
        from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

        if labels is None:
            if self.cluster_labels is None:
                raise ValueError("请先执行聚类")
            labels = self.cluster_labels

        n_clusters = len(np.unique(labels))

        metrics = {}

        # 轮廓系数 (越接近1越好)
        if n_clusters > 1:
            metrics['silhouette_score'] = silhouette_score(features, labels)

        # Calinski-Harabasz指数 (越大越好)
        metrics['calinski_harabasz_score'] = calinski_harabasz_score(features, labels)

        # Davies-Bouldin指数 (越小越好)
        metrics['davies_bouldin_score'] = davies_bouldin_score(features, labels)

        # 簇内平方和
        if self.kmeans_model is not None:
            metrics['inertia'] = self.kmeans_model.inertia_

        logger.info("=" * 60)
        logger.info("聚类效果评估指标:")
        logger.info("=" * 60)
        for metric, value in metrics.items():
            logger.debug(f"  {metric}: {value:.4f}")

        return metrics

    def add_cluster_labels(self, data, customer_id_col='CustomerID'):
        """
        为数据添加聚类标签

        Args:
            data (pandas.DataFrame): 原始数据
            customer_id_col (str): 客户ID列名

        Returns:
            pandas.DataFrame: 添加聚类标签后的数据
        """
        if self.cluster_labels is None:
            raise ValueError("请先执行聚类")

        if len(self.cluster_labels) != len(data):
            raise ValueError(f"数据长度不匹配: 聚类标签长度={len(self.cluster_labels)}, 数据长度={len(data)}")

        # 添加聚类标签
        result_df = data.copy()
        result_df['Cluster'] = self.cluster_labels

        return result_df

    def get_cluster_labels(self):
        """
        获取聚类标签

        Returns:
            numpy.ndarray: 聚类标签
        """
        return self.cluster_labels

    def get_cluster_centers(self):
        """
        获取聚类中心

        Returns:
            numpy.ndarray: 聚类中心
        """
        return self.cluster_centers

    def get_inertias(self):
        """
        获取手肘法的惯性值

        Returns:
            dict: 各K值的惯性值
        """
        return self.inertias

    def get_silhouette_scores(self):
        """
        获取轮廓系数

        Returns:
            dict: 各K值的轮廓系数
        """
        return self.silhouette_scores

    def get_optimal_k(self):
        """
        获取最优K值

        Returns:
            int: 最优K值
        """
        return self.optimal_k
