# -*- coding: utf-8 -*-
"""
客户细分系统主程序
"""

import pandas as pd
import numpy as np
import os
import sys
import logging
from typing import Optional, Dict, Any

# 导入同一包内的模块
from .data_loader import DataLoader
from .rfm_model import RFMModel
from .clustering import KMeansClustering
from .visualization import Visualizer
from .analysis import ResultAnalyzer

# 尝试导入深度聚类模块
try:
    from .dec_clustering import DECClustering
    DEEP_CLUSTERING_AVAILABLE = True
except ImportError:
    DEEP_CLUSTERING_AVAILABLE = False

# 获取日志器
logger = logging.getLogger(__name__)


class CustomerSegmentation:
    """客户细分系统主类"""

    def __init__(
        self,
        data_path: Optional[str] = None,
        use_sample_data: bool = True,
        data_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        log_level: str = "INFO",
        silent: bool = False,
        clustering_method: str = 'kmeans',  # 'kmeans' 或 'dec'
        # DEC深度聚类配置
        latent_dim: int = 10,
        hidden_dims: Optional[list] = None,
        pretrain_epochs: int = 100,
        finetune_epochs: int = 200,
        gamma: float = 1.0,  # 聚类损失权重
        device: Optional[str] = None,
    ):
        """
        初始化客户细分系统

        Args:
            data_path: 数据文件路径
            use_sample_data: 是否使用示例数据
            data_dir: 数据目录路径
            output_dir: 输出目录路径
            log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            silent: 是否静默模式（不输出任何日志）
            clustering_method: 聚类方法 ('kmeans' 或 'dec')
            latent_dim: DEC嵌入空间维度
            hidden_dims: DEC自编码器隐藏层维度
            pretrain_epochs: DEC预训练轮数
            finetune_epochs: DEC微调轮数
            gamma: DEC聚类损失权重
            device: 计算设备 ('cuda', 'cpu', None)
        """
        self.data_path = data_path
        self.use_sample_data = use_sample_data
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.log_level = log_level
        self.silent = silent

        # 聚类配置
        self.clustering_method = clustering_method.lower()
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.pretrain_epochs = pretrain_epochs
        self.finetune_epochs = finetune_epochs
        self.gamma = gamma
        self.device = device

        # 验证聚类方法
        if self.clustering_method == 'dec' and not DEEP_CLUSTERING_AVAILABLE:
            logger.warning(
                "PyTorch not installed, falling back to K-means clustering. "
                "Install PyTorch with: pip install torch torchvision"
            )
            self.clustering_method = 'kmeans'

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
        self.embeddings = None  # DEC嵌入表示

        # 配置日志
        self._setup_logging()

    def _setup_logging(self):
        """配置日志"""
        if self.silent:
            # 静默模式：只添加 NullHandler
            handler = logging.NullHandler()
            logger.addHandler(handler)
            return

        # 配置日志级别
        level = getattr(logging, self.log_level.upper(), logging.INFO)
        logger.setLevel(level)

        # 检查是否已经有处理器
        if logger.handlers:
            return

        # 创建控制台处理器
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)

        # 创建格式化器
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)

        # 添加处理器
        logger.addHandler(handler)

    def _get_output_dir(self) -> str:
        """
        获取输出目录

        Returns:
            str: 输出目录路径
        """
        if self.output_dir:
            return self.output_dir
        # 默认使用当前工作目录下的 output 文件夹
        return os.path.join(os.getcwd(), 'output')

    def _get_data_dir(self) -> str:
        """
        获取数据目录

        Returns:
            str: 数据目录路径
        """
        if self.data_dir:
            return self.data_dir
        # 默认使用当前工作目录下的 data 文件夹
        return os.path.join(os.getcwd(), 'data')

    def run(
        self,
        k_min: int = 2,
        k_max: int = 10,
        k_method: str = 'both',
        scoring_method: str = 'quantile',
        scoring_levels: int = 5
    ) -> pd.DataFrame:
        """
        执行完整的客户细分流程

        Args:
            k_min: 最小K值
            k_max: 最大K值
            k_method: K值确定方法 (elbow, silhouette, both)
            scoring_method: 评分方法 (quantile, equal)
            scoring_levels: 评分等级数量

        Returns:
            pandas.DataFrame: 最终结果数据
        """
        method_name = "DEC深度聚类" if self.clustering_method == 'dec' else "K-means聚类"
        logger.info("=" * 60)
        logger.info(f"客户细分系统启动 - 使用 {method_name}")
        logger.info("=" * 60)

        # 步骤1: 数据加载和预处理
        logger.info("\n【步骤1】数据加载和预处理")
        logger.info("-" * 60)
        self._load_and_preprocess_data()

        # 步骤2: RFM指标计算
        logger.info("\n【步骤2】RFM指标计算")
        logger.info("-" * 60)
        self._calculate_rfm()

        # 步骤3: RFM评分和熵权法
        logger.info("\n【步骤3】RFM评分和熵权法确定权重")
        logger.info("-" * 60)
        self._rfm_scoring_and_entropy(method=scoring_method, levels=scoring_levels)

        # 步骤4: 聚类分析
        if self.clustering_method == 'dec':
            logger.info("\n【步骤4】DEC深度聚类分析")
        else:
            logger.info("\n【步骤4】K-means聚类分析")
        logger.info("-" * 60)
        self._perform_clustering(k_min=k_min, k_max=k_max, method=k_method)

        # 步骤5: 结果分析
        logger.info("\n【步骤5】聚类结果分析")
        logger.info("-" * 60)
        self._analyze_results()

        # 步骤6: 可视化展示
        logger.info("\n【步骤6】可视化展示")
        logger.info("-" * 60)
        self._visualize_results()

        # 步骤7: 保存结果
        logger.info("\n【步骤7】保存结果")
        logger.info("-" * 60)
        self._save_results()

        logger.info("\n" + "=" * 60)
        logger.info("客户细分分析完成！")
        logger.info("=" * 60)
        logger.info(f"\n所有结果已保存到: {self._get_output_dir()}")

        return self.final_results

    def _load_and_preprocess_data(self):
        """加载和预处理数据"""
        output_dir = self._get_output_dir()
        data_dir = self._get_data_dir()

        # 确保目录存在
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(data_dir, exist_ok=True)

        self.data_loader = DataLoader(
            data_path=self.data_path,
            data_dir=data_dir
        )

        if self.use_sample_data:
            logger.info("生成示例数据...")
            self.data_loader.generate_sample_data(
                n_customers=1000,
                n_transactions=5000,
                save_to_disk=True
            )
        elif self.data_path:
            logger.info(f"加载数据文件: {self.data_path}")
            self.data_loader.load_data(self.data_path)
        else:
            raise ValueError("请提供数据文件路径或设置use_sample_data=True")

        # 数据预处理
        logger.info("执行数据预处理...")
        self.data_loader.preprocess_data()

    def _calculate_rfm(self):
        """计算RFM指标"""
        logger.info("计算RFM指标...")
        self.rfm_data = self.data_loader.calculate_rfm()

        # 初始化RFM模型
        self.rfm_model = RFMModel(rfm_data=self.rfm_data)

    def _rfm_scoring_and_entropy(self, method: str = 'quantile', levels: int = 5):
        """RFM评分和熵权法"""
        # 计算RFM评分
        logger.info(f"计算RFM评分 (方法: {method}, 等级: {levels})...")
        self.scored_data = self.rfm_model.calculate_rfm_scores(method=method, levels=levels)

        # 熵权法确定权重
        logger.info("使用熵权法确定指标权重...")
        weights = self.rfm_model.entropy_weight_method()

        # 计算综合得分
        logger.info("计算客户价值综合得分...")
        self.rfm_model.calculate_composite_score()

    def _perform_clustering(self, k_min: int = 2, k_max: int = 10, method: str = 'both'):
        """执行聚类"""
        # 获取聚类特征
        logger.info("准备聚类特征...")
        features = self.rfm_model.get_features_for_clustering(use_scores=True, normalize=True)

        # 构建聚类配置
        clustering_config = {
            'k_min': k_min,
            'k_max': k_max,
            'max_iter': 300,
            'n_init': 10,
        }

        if self.clustering_method == 'dec':
            # 添加DEC特定配置
            clustering_config.update({
                'latent_dim': self.latent_dim,
                'hidden_dims': self.hidden_dims,
                'pretrain_epochs': self.pretrain_epochs,
                'pretrain_batch_size': 64,
                'pretrain_lr': 1e-3,
                'finetune_epochs': self.finetune_epochs,
                'finetune_batch_size': 64,
                'finetune_lr': 1e-4,
                'gamma': self.gamma,
                'activation': 'relu',
                'dropout': 0.1,
            })

            # 初始化DEC聚类器
            logger.info("初始化DEC深度聚类器...")
            self.clustering = DECClustering(
                random_state=42,
                device=self.device,
                clustering_config=clustering_config
            )
        else:
            # 初始化K-means聚类器
            self.clustering = KMeansClustering(
                random_state=42,
                clustering_config=clustering_config
            )

        # 确定最优K值
        logger.info(f"确定最优K值 (K范围: {k_min}-{k_max}, 方法: {method})...")
        optimal_k = self.clustering.find_optimal_k(features, k_min=k_min, k_max=k_max, method=method)

        # 执行聚类
        method_name = "DEC深度聚类" if self.clustering_method == 'dec' else "K-means聚类"
        logger.info(f"执行{method_name} (K={optimal_k})...")

        if self.clustering_method == 'dec':
            # DEC聚类，返回嵌入表示
            self.cluster_labels, self.embeddings = self.clustering.fit_predict(
                features, k=optimal_k, return_embeddings=True
            )
        else:
            # K-means聚类
            self.cluster_labels = self.clustering.fit_predict(features, k=optimal_k)

        # 评估聚类效果
        logger.info("评估聚类效果...")
        # 如果有嵌入表示，使用嵌入表示进行评估
        if self.embeddings is not None:
            metrics = self.clustering.evaluate_clustering(self.embeddings)
        else:
            metrics = self.clustering.evaluate_clustering(features)

    def _analyze_results(self):
        """分析聚类结果"""
        # 获取最终结果数据
        self.final_results = self.rfm_model.get_composite_score().copy()
        self.final_results = self.clustering.add_cluster_labels(self.final_results)

        # 如果有嵌入表示，也添加到结果中
        if self.embeddings is not None:
            for i in range(self.embeddings.shape[1]):
                self.final_results[f'Embedding_{i+1}'] = self.embeddings[:, i]

        # 初始化分析器
        output_dir = self._get_output_dir()
        self.analyzer = ResultAnalyzer(output_dir=output_dir)

        # 分析聚类簇特征
        logger.info("分析聚类簇特征...")
        self.analyzer.analyze_clusters(self.final_results)

        # 生成营销策略建议
        logger.info("生成营销策略建议...")
        self.analyzer.generate_marketing_strategies()

    def _visualize_results(self):
        """可视化结果"""
        # 初始化可视化器
        self.visualizer = Visualizer(
            figure_size=(12, 8),
            dpi=150,
            font_size=12
        )

        # 保存所有可视化图形
        output_dir = self._get_output_dir()
        logger.info("生成可视化图形...")
        self.visualizer.save_all_visualizations(
            clustering=self.clustering,
            rfm_model=self.rfm_model,
            output_dir=output_dir
        )

    def _save_results(self):
        """保存结果"""
        # 保存分析结果
        output_dir = self._get_output_dir()
        logger.info("保存分析结果...")
        self.analyzer.save_results(self.final_results, output_dir=output_dir)

        # 如果有DEC模型，保存模型
        if self.clustering_method == 'dec' and self.clustering is not None:
            model_path = os.path.join(output_dir, 'dec_model.pt')
            self.clustering.save_model(model_path)

    def get_results(self) -> Optional[pd.DataFrame]:
        """
        获取最终结果

        Returns:
            pandas.DataFrame: 最终结果数据
        """
        return self.final_results

    def get_cluster_profiles(self) -> Optional[Dict[Any, Dict]]:
        """
        获取聚类簇特征画像

        Returns:
            dict: 聚类簇特征画像
        """
        if self.analyzer:
            return self.analyzer.get_cluster_profiles()
        return None

    def get_marketing_strategies(self) -> Optional[Dict[Any, Dict]]:
        """
        获取营销策略建议

        Returns:
            dict: 营销策略建议
        """
        if self.analyzer:
            return self.analyzer.get_marketing_strategies()
        return None

    def get_optimal_k(self) -> Optional[int]:
        """
        获取最优K值

        Returns:
            int: 最优K值
        """
        if self.clustering:
            return self.clustering.get_optimal_k()
        return None

    def get_cluster_labels(self) -> Optional[np.ndarray]:
        """
        获取聚类标签

        Returns:
            numpy.ndarray: 聚类标签
        """
        if self.clustering:
            return self.clustering.get_cluster_labels()
        return None

    def get_embeddings(self) -> Optional[np.ndarray]:
        """
        获取DEC嵌入表示

        Returns:
            numpy.ndarray: 嵌入表示
        """
        return self.embeddings

    def get_clustering_method(self) -> str:
        """
        获取聚类方法

        Returns:
            str: 聚类方法 ('kmeans' 或 'dec')
        """
        return self.clustering_method
