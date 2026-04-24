# -*- coding: utf-8 -*-
"""
DEC深度聚类包装器
与现有KMeansClustering接口兼容，方便替换和对比
"""

import numpy as np
import os
import logging
from typing import Optional, Dict, Any, List

# 获取日志器
logger = logging.getLogger(__name__)

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available. DEC clustering will not work.")

# 导入深度聚类模块
from .deep_clustering import DECTrainer


class DECClustering:
    """
    DEC（Deep Embedded Clustering）深度聚类类
    与现有KMeansClustering接口兼容
    """

    def __init__(
        self,
        random_state: int = 42,
        device: Optional[str] = None,
        clustering_config: Optional[Dict] = None
    ):
        """
        初始化DEC聚类

        Args:
            random_state: 随机种子
            device: 计算设备 ('cuda', 'cpu', None)
            clustering_config: 聚类配置
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is not installed. Please install it with: "
                "pip install torch torchvision"
            )

        self.random_state = random_state
        self.device = device
        self.clustering_config = clustering_config or {
            'k_min': 2,
            'k_max': 10,
            # DEC特定配置
            'latent_dim': 10,
            'hidden_dims': None,
            'pretrain_epochs': 100,
            'pretrain_batch_size': 64,
            'pretrain_lr': 1e-3,
            'finetune_epochs': 200,
            'finetune_batch_size': 64,
            'finetune_lr': 1e-4,
            'gamma': 1.0,  # 聚类损失权重
            'activation': 'relu',
            'dropout': 0.1,
        }

        # 训练器
        self.trainer = None

        # 结果
        self.optimal_k = None
        self.silhouette_scores = {}
        self.cluster_labels = None
        self.cluster_centers = None
        self.embeddings = None
        self.pretrain_losses = []
        self.finetune_losses = []

        # 模型路径
        self.model_path = None

    def _get_config(self, key: str, default=None):
        """获取配置值"""
        return self.clustering_config.get(key, default)

    def find_optimal_k_elbow(self, features, k_min=None, k_max=None):
        """
        手肘法确定最优K值（使用K-means作为预评估）

        Args:
            features: 特征矩阵
            k_min: 最小K值
            k_max: 最大K值

        Returns:
            推荐的最优K值
        """
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        k_min = k_min or self._get_config('k_min', 2)
        k_max = k_max or self._get_config('k_max', 10)

        logger.info(f"开始执行手肘法（使用K-means预评估），K值范围: {k_min} - {k_max}")

        inertias = {}
        silhouette_scores = {}

        for k in range(k_min, k_max + 1):
            kmeans = KMeans(
                n_clusters=k,
                init='k-means++',
                max_iter=300,
                n_init=10,
                random_state=self.random_state
            )
            labels = kmeans.fit_predict(features)
            inertias[k] = kmeans.inertia_

            if k > 1:
                silhouette_scores[k] = silhouette_score(features, labels)

        self.silhouette_scores = silhouette_scores

        # 计算手肘点
        inertia_values = list(inertias.values())
        k_values = list(inertias.keys())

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

        # 选择轮廓系数最高的K值
        if silhouette_scores:
            elbow_k = max(silhouette_scores, key=silhouette_scores.get)
        else:
            elbow_k = k_values[len(k_values) // 2]

        logger.info("手肘法完成，各K值轮廓系数:")
        for k, score in silhouette_scores.items():
            logger.debug(f"  K={k}: {score:.4f}")
        logger.info(f"手肘法推荐最优K值: {elbow_k}")

        return elbow_k

    def find_optimal_k_silhouette(self, features, k_min=None, k_max=None):
        """
        轮廓系数法确定最优K值

        Args:
            features: 特征矩阵
            k_min: 最小K值
            k_max: 最大K值

        Returns:
            推荐的最优K值
        """
        # DEC聚类的K值选择使用K-means作为预评估
        # 因为DEC训练需要指定K值
        return self.find_optimal_k_elbow(features, k_min, k_max)

    def find_optimal_k(self, features, k_min=None, k_max=None, method='both'):
        """
        确定最优K值

        Args:
            features: 特征矩阵
            k_min: 最小K值
            k_max: 最大K值
            method: 方法选择

        Returns:
            最优K值
        """
        logger.info("=" * 60)
        logger.info("开始确定最优K值（DEC使用K-means预评估）")
        logger.info("=" * 60)

        # DEC聚类需要预先指定K值，使用K-means进行预评估
        self.optimal_k = self.find_optimal_k_elbow(features, k_min, k_max)

        logger.info(f"最终确定最优K值: K={self.optimal_k}")

        return self.optimal_k

    def fit_predict(
        self,
        features,
        k=None,
        return_embeddings: bool = False
    ):
        """
        执行DEC聚类

        Args:
            features: 特征矩阵
            k: 聚类数量
            return_embeddings: 是否返回嵌入表示

        Returns:
            聚类标签
        """
        if k is None:
            if self.optimal_k is None:
                raise ValueError("请先确定最优K值或手动指定k值")
            k = self.optimal_k

        logger.info(f"开始执行DEC深度聚类，K={k}")
        logger.info(f"输入特征形状: {features.shape}")

        # 创建训练器
        self.trainer = DECTrainer(
            device=self.device,
            random_state=self.random_state
        )

        # 阶段1: 预训练自编码器
        logger.info("\n[阶段1] 预训练自编码器...")
        self.trainer.pretrain_autoencoder(
            features=features,
            latent_dim=self._get_config('latent_dim', 10),
            hidden_dims=self._get_config('hidden_dims'),
            epochs=self._get_config('pretrain_epochs', 100),
            batch_size=self._get_config('pretrain_batch_size', 64),
            learning_rate=self._get_config('pretrain_lr', 1e-3),
            activation=self._get_config('activation', 'relu'),
            dropout=self._get_config('dropout', 0.1),
            verbose=True
        )

        self.pretrain_losses = self.trainer.pretrain_losses

        # 阶段2: 微调DEC模型
        logger.info("\n[阶段2] 微调DEC模型（联合优化）...")
        self.trainer.finetune_dec(
            features=features,
            n_clusters=k,
            epochs=self._get_config('finetune_epochs', 200),
            batch_size=self._get_config('finetune_batch_size', 64),
            learning_rate=self._get_config('finetune_lr', 1e-4),
            gamma=self._get_config('gamma', 1.0),
            verbose=True
        )

        self.finetune_losses = self.trainer.finetune_losses

        # 预测聚类标签
        logger.info("\n预测聚类标签...")
        if return_embeddings:
            self.cluster_labels, self.embeddings = self.trainer.predict(
                features, return_embeddings=True
            )
        else:
            self.cluster_labels = self.trainer.predict(features)
            self.embeddings = self.trainer.get_embedding(features)

        self.cluster_centers = self.trainer.get_cluster_centers()

        logger.info(f"DEC聚类完成，共 {k} 个簇")
        logger.info("聚类分布:")
        unique, counts = np.unique(self.cluster_labels, return_counts=True)
        for cluster, count in zip(unique, counts):
            logger.debug(f"  簇 {cluster}: {count} 个样本 ({count / len(self.cluster_labels) * 100:.2f}%)")

        return self.cluster_labels

    def evaluate_clustering(self, features, labels=None):
        """
        评估聚类效果

        Args:
            features: 特征矩阵（可以是原始特征或嵌入表示）
            labels: 聚类标签

        Returns:
            评估指标字典
        """
        from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

        if labels is None:
            if self.cluster_labels is None:
                raise ValueError("请先执行聚类")
            labels = self.cluster_labels

        # 如果有嵌入表示，使用嵌入表示进行评估
        if self.embeddings is not None:
            eval_features = self.embeddings
            logger.info("使用嵌入表示进行聚类评估")
        else:
            eval_features = features

        n_clusters = len(np.unique(labels))

        metrics = {}

        # 轮廓系数 (越接近1越好)
        if n_clusters > 1:
            metrics['silhouette_score'] = silhouette_score(eval_features, labels)

        # Calinski-Harabasz指数 (越大越好)
        metrics['calinski_harabasz_score'] = calinski_harabasz_score(eval_features, labels)

        # Davies-Bouldin指数 (越小越好)
        metrics['davies_bouldin_score'] = davies_bouldin_score(eval_features, labels)

        # 添加训练损失信息
        if self.pretrain_losses:
            metrics['final_pretrain_loss'] = self.pretrain_losses[-1] if self.pretrain_losses else None
            metrics['best_pretrain_loss'] = min(self.pretrain_losses) if self.pretrain_losses else None

        if self.finetune_losses:
            final_loss = self.finetune_losses[-1] if self.finetune_losses else {}
            metrics['final_recon_loss'] = final_loss.get('recon_loss')
            metrics['final_cluster_loss'] = final_loss.get('cluster_loss')
            metrics['final_total_loss'] = final_loss.get('total_loss')

        logger.info("=" * 60)
        logger.info("DEC聚类效果评估指标:")
        logger.info("=" * 60)
        for metric, value in metrics.items():
            if value is not None:
                logger.debug(f"  {metric}: {value:.6f}")

        return metrics

    def add_cluster_labels(self, data, customer_id_col='CustomerID'):
        """
        为数据添加聚类标签

        Args:
            data: 原始数据
            customer_id_col: 客户ID列名

        Returns:
            添加聚类标签后的数据
        """
        if self.cluster_labels is None:
            raise ValueError("请先执行聚类")

        if len(self.cluster_labels) != len(data):
            raise ValueError(f"数据长度不匹配: 聚类标签长度={len(self.cluster_labels)}, 数据长度={len(data)}")

        # 添加聚类标签
        result_df = data.copy()
        result_df['Cluster'] = self.cluster_labels

        return result_df

    def save_model(self, path: str):
        """
        保存模型

        Args:
            path: 保存路径
        """
        if self.trainer is None:
            raise ValueError("没有可保存的模型")

        # 确保目录存在
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

        self.trainer.save_model(path)
        self.model_path = path

    def load_model(self, path: str):
        """
        加载模型

        Args:
            path: 模型路径
        """
        if self.trainer is None:
            self.trainer = DECTrainer(
                device=self.device,
                random_state=self.random_state
            )

        self.trainer.load_model(path)
        self.model_path = path
        self.n_clusters = self.trainer.n_clusters

    def get_cluster_labels(self):
        """获取聚类标签"""
        return self.cluster_labels

    def get_cluster_centers(self):
        """获取聚类中心"""
        return self.cluster_centers

    def get_embeddings(self):
        """获取嵌入表示"""
        return self.embeddings

    def get_pretrain_losses(self):
        """获取预训练损失"""
        return self.pretrain_losses

    def get_finetune_losses(self):
        """获取微调损失"""
        return self.finetune_losses

    def get_silhouette_scores(self):
        """获取轮廓系数"""
        return self.silhouette_scores

    def get_optimal_k(self):
        """获取最优K值"""
        return self.optimal_k
