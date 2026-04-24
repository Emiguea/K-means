# -*- coding: utf-8 -*-
"""
可视化展示模块
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import logging

# 获取日志器
logger = logging.getLogger(__name__)

# 设置中文字体
mpl.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
mpl.rcParams['axes.unicode_minus'] = False


class Visualizer:
    """可视化展示类"""

    def __init__(self, figure_size=(12, 8), dpi=150, font_size=12, visualization_config=None):
        """
        初始化可视化器

        Args:
            figure_size (tuple): 图形大小
            dpi (int): 分辨率
            font_size (int): 字体大小
            visualization_config (dict, optional): 可视化配置
        """
        self.figure_size = figure_size
        self.dpi = dpi
        self.font_size = font_size
        self.visualization_config = visualization_config or {
            'figure_size': (12, 8),
            'dpi': 150,
            'font_size': 12,
            'colors': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'],
        }
        self.colors = self.visualization_config.get('colors', ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'])

        # 设置matplotlib参数
        plt.rcParams['font.size'] = font_size
        plt.rcParams['figure.figsize'] = figure_size
        plt.rcParams['figure.dpi'] = dpi

    def plot_elbow_method(self, inertias, save_path=None):
        """
        绘制手肘法曲线

        Args:
            inertias (dict): 各K值的惯性值
            save_path (str, optional): 保存路径

        Returns:
            matplotlib.figure.Figure: 图形对象
        """
        fig, ax = plt.subplots(figsize=self.figure_size)

        k_values = list(inertias.keys())
        inertia_values = list(inertias.values())

        # 绘制折线图
        ax.plot(k_values, inertia_values, 'bo-', linewidth=2, markersize=8)
        ax.set_xlabel('聚类数量 (K)')
        ax.set_ylabel('簇内平方和 (Inertia)')
        ax.set_title('手肘法确定最优K值')
        ax.grid(True, alpha=0.3)

        # 添加数据标签
        for k, inertia in zip(k_values, inertia_values):
            ax.annotate(f'{inertia:.1f}', (k, inertia),
                        textcoords="offset points", xytext=(0, 10), ha='center')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"手肘法图形已保存到: {save_path}")

        return fig

    def plot_silhouette_scores(self, silhouette_scores, save_path=None):
        """
        绘制轮廓系数曲线

        Args:
            silhouette_scores (dict): 各K值的轮廓系数
            save_path (str, optional): 保存路径

        Returns:
            matplotlib.figure.Figure: 图形对象
        """
        fig, ax = plt.subplots(figsize=self.figure_size)

        k_values = list(silhouette_scores.keys())
        scores = list(silhouette_scores.values())

        # 绘制折线图
        ax.plot(k_values, scores, 'ro-', linewidth=2, markersize=8)
        ax.set_xlabel('聚类数量 (K)')
        ax.set_ylabel('轮廓系数 (Silhouette Score)')
        ax.set_title('轮廓系数法确定最优K值')
        ax.grid(True, alpha=0.3)

        # 添加数据标签
        for k, score in zip(k_values, scores):
            ax.annotate(f'{score:.3f}', (k, score),
                        textcoords="offset points", xytext=(0, 10), ha='center')

        # 绘制参考线
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"轮廓系数图形已保存到: {save_path}")

        return fig

    def plot_cluster_distribution(self, cluster_labels, save_path=None):
        """
        绘制聚类分布柱状图

        Args:
            cluster_labels (numpy.ndarray): 聚类标签
            save_path (str, optional): 保存路径

        Returns:
            matplotlib.figure.Figure: 图形对象
        """
        fig, ax = plt.subplots(figsize=self.figure_size)

        # 计算各簇的数量
        unique, counts = np.unique(cluster_labels, return_counts=True)
        clusters = [f'簇 {c}' for c in unique]

        # 绘制柱状图
        bars = ax.bar(clusters, counts, color=self.colors[:len(unique)])

        # 添加数据标签
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.annotate(f'{count}\n({count/len(cluster_labels)*100:.1f}%)',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom')

        ax.set_xlabel('聚类簇')
        ax.set_ylabel('客户数量')
        ax.set_title('客户聚类分布')
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"聚类分布图形已保存到: {save_path}")

        return fig

    def plot_rfm_heatmap(self, rfm_data, save_path=None):
        """
        绘制RFM指标热力图

        Args:
            rfm_data (pandas.DataFrame): RFM数据
            save_path (str, optional): 保存路径

        Returns:
            matplotlib.figure.Figure: 图形对象
        """
        import seaborn as sns

        # 计算相关系数矩阵
        corr_matrix = rfm_data[['Recency', 'Frequency', 'Monetary', 'Profit']].corr()

        fig, ax = plt.subplots(figsize=self.figure_size)

        # 绘制热力图
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
                    square=True, ax=ax, vmin=-1, vmax=1)

        ax.set_title('RFM指标相关性热力图')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"RFM热力图已保存到: {save_path}")

        return fig

    def plot_score_distribution(self, score_data, score_column='Normalized_Score', save_path=None):
        """
        绘制得分分布直方图

        Args:
            score_data (pandas.DataFrame): 得分数据
            score_column (str): 得分列名
            save_path (str, optional): 保存路径

        Returns:
            matplotlib.figure.Figure: 图形对象
        """
        fig, ax = plt.subplots(figsize=self.figure_size)

        # 绘制直方图
        n, bins, patches = ax.hist(score_data[score_column], bins=20,
                                    edgecolor='black', alpha=0.7, color='steelblue')

        # 添加密度曲线
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(score_data[score_column])
        xvals = np.linspace(0, 100, 100)
        yvals = kde(xvals) * len(score_data[score_column]) * (100 / 20)
        ax.plot(xvals, yvals, 'r-', linewidth=2, label='密度曲线')

        ax.set_xlabel('客户价值得分')
        ax.set_ylabel('客户数量')
        ax.set_title('客户价值得分分布')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"得分分布图形已保存到: {save_path}")

        return fig

    def plot_cluster_centers_radar(self, cluster_centers, feature_names, save_path=None):
        """
        绘制聚类中心雷达图

        Args:
            cluster_centers (numpy.ndarray): 聚类中心
            feature_names (list): 特征名称
            save_path (str, optional): 保存路径

        Returns:
            matplotlib.figure.Figure: 图形对象
        """
        n_clusters = len(cluster_centers)
        n_features = len(feature_names)

        # 角度计算
        angles = np.linspace(0, 2 * np.pi, n_features, endpoint=False).tolist()
        angles += angles[:1]  # 闭合

        fig, ax = plt.subplots(figsize=self.figure_size, subplot_kw=dict(polar=True))

        # 绘制每个簇的雷达图
        for i, (center, color) in enumerate(zip(cluster_centers, self.colors[:n_clusters])):
            values = center.tolist()
            values += values[:1]  # 闭合
            ax.plot(angles, values, 'o-', linewidth=2, label=f'簇 {i}', color=color)
            ax.fill(angles, values, alpha=0.25, color=color)

        # 设置标签
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(feature_names)

        ax.set_title('聚类中心特征雷达图', y=1.1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"聚类中心雷达图已保存到: {save_path}")

        return fig

    def plot_cluster_comparison(self, data, cluster_col='Cluster',
                                 feature_cols=None, save_path=None):
        """
        绘制聚类对比图

        Args:
            data (pandas.DataFrame): 包含聚类标签的数据
            cluster_col (str): 聚类标签列名
            feature_cols (list): 特征列名列表
            save_path (str, optional): 保存路径

        Returns:
            matplotlib.figure.Figure: 图形对象
        """
        if feature_cols is None:
            feature_cols = ['R_Score', 'F_Score', 'M_Score', 'P_Score']

        # 计算每个簇的特征均值
        cluster_means = data.groupby(cluster_col)[feature_cols].mean()

        fig, ax = plt.subplots(figsize=self.figure_size)

        # 绘制柱状图
        x = np.arange(len(feature_cols))
        width = 0.8 / len(cluster_means)

        for i, (cluster, values) in enumerate(cluster_means.iterrows()):
            ax.bar(x + i * width, values, width,
                   label=f'簇 {cluster}', color=self.colors[i % len(self.colors)])

        ax.set_xlabel('特征')
        ax.set_ylabel('平均得分')
        ax.set_title('各聚类簇特征对比')
        ax.set_xticks(x + width * (len(cluster_means) - 1) / 2)
        ax.set_xticklabels(feature_cols)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"聚类对比图已保存到: {save_path}")

        return fig

    def save_all_visualizations(self, clustering, rfm_model, output_dir=None):
        """
        保存所有可视化图形

        Args:
            clustering (KMeansClustering): 聚类对象
            rfm_model (RFMModel): RFM模型对象
            output_dir (str, optional): 输出目录
        """
        if output_dir is None:
            # 默认使用当前文件所在目录的上级目录下的 output 文件夹
            try:
                base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                output_dir = os.path.join(base_dir, 'output')
            except (NameError, AttributeError):
                # 如果 __file__ 不可用，使用当前工作目录
                output_dir = os.path.join(os.getcwd(), 'output')

        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)

        # 保存手肘法图形
        if clustering.get_inertias():
            self.plot_elbow_method(
                clustering.get_inertias(),
                save_path=os.path.join(output_dir, 'elbow_method.png')
            )

        # 保存轮廓系数图形
        if clustering.get_silhouette_scores():
            self.plot_silhouette_scores(
                clustering.get_silhouette_scores(),
                save_path=os.path.join(output_dir, 'silhouette_scores.png')
            )

        # 保存聚类分布图形
        if clustering.get_cluster_labels() is not None:
            self.plot_cluster_distribution(
                clustering.get_cluster_labels(),
                save_path=os.path.join(output_dir, 'cluster_distribution.png')
            )

        # 保存RFM热力图
        if rfm_model.get_rfm_data() is not None:
            self.plot_rfm_heatmap(
                rfm_model.get_rfm_data(),
                save_path=os.path.join(output_dir, 'rfm_heatmap.png')
            )

        # 保存得分分布图
        if rfm_model.get_composite_score() is not None:
            self.plot_score_distribution(
                rfm_model.get_composite_score(),
                save_path=os.path.join(output_dir, 'score_distribution.png')
            )

        # 保存聚类中心雷达图
        if clustering.get_cluster_centers() is not None:
            self.plot_cluster_centers_radar(
                clustering.get_cluster_centers(),
                ['R_Score', 'F_Score', 'M_Score', 'P_Score'],
                save_path=os.path.join(output_dir, 'cluster_centers_radar.png')
            )

        # 保存聚类对比图
        if rfm_model.get_scored_data() is not None and clustering.get_cluster_labels() is not None:
            scored_data = rfm_model.get_scored_data().copy()
            scored_data['Cluster'] = clustering.get_cluster_labels()
            self.plot_cluster_comparison(
                scored_data,
                save_path=os.path.join(output_dir, 'cluster_comparison.png')
            )

        logger.info(f"所有可视化图形已保存到: {output_dir}")
