# -*- coding: utf-8 -*-
"""
改进RFM模型和熵权法模块
"""

import pandas as pd
import numpy as np
import os
import logging

# 获取日志器
logger = logging.getLogger(__name__)


class RFMModel:
    """改进RFM模型类"""

    def __init__(self, rfm_data=None, scoring_config=None):
        """
        初始化RFM模型

        Args:
            rfm_data (pandas.DataFrame, optional): RFM数据
            scoring_config (dict, optional): 评分配置
        """
        self.rfm_data = rfm_data
        self.scored_data = None
        self.weights = None
        self.composite_score = None
        self.scoring_config = scoring_config or {'method': 'quantile', 'levels': 5}

    def calculate_rfm_scores(self, method=None, levels=None):
        """
        计算RFM评分

        Args:
            method (str): 评分方法，'quantile' 分位数法或 'equal' 等宽法
            levels (int): 评分等级数量

        Returns:
            pandas.DataFrame: 评分后的数据
        """
        if self.rfm_data is None:
            raise ValueError("请先提供RFM数据")

        method = method or self.scoring_config.get('method', 'quantile')
        levels = levels or self.scoring_config.get('levels', 5)

        df = self.rfm_data.copy()

        # 计算Recency评分：值越小越好
        if method == 'quantile':
            # 分位数法
            df['R_Score'] = pd.qcut(df['Recency'].rank(method='first'), levels,
                                     labels=range(1, levels + 1))
            # Recency值越小，评分越高，所以需要反转
            df['R_Score'] = levels + 1 - df['R_Score'].astype(int)
        else:
            # 等宽法
            r_bins = pd.cut(df['Recency'], levels, labels=range(1, levels + 1))
            df['R_Score'] = levels + 1 - r_bins.astype(int)

        # 计算Frequency评分：值越大越好
        if method == 'quantile':
            df['F_Score'] = pd.qcut(df['Frequency'].rank(method='first'), levels,
                                     labels=range(1, levels + 1)).astype(int)
        else:
            df['F_Score'] = pd.cut(df['Frequency'], levels,
                                     labels=range(1, levels + 1)).astype(int)

        # 计算Monetary评分：值越大越好
        if method == 'quantile':
            df['M_Score'] = pd.qcut(df['Monetary'].rank(method='first'), levels,
                                     labels=range(1, levels + 1)).astype(int)
        else:
            df['M_Score'] = pd.cut(df['Monetary'], levels,
                                     labels=range(1, levels + 1)).astype(int)

        # 计算Profit评分：值越大越好
        if method == 'quantile':
            df['P_Score'] = pd.qcut(df['Profit'].rank(method='first'), levels,
                                     labels=range(1, levels + 1)).astype(int)
        else:
            df['P_Score'] = pd.cut(df['Profit'], levels,
                                     labels=range(1, levels + 1)).astype(int)

        self.scored_data = df
        logger.info(f"RFM评分计算完成，评分等级: {levels}")
        logger.debug(f"R_Score分布: {df['R_Score'].value_counts().sort_index().to_dict()}")
        logger.debug(f"F_Score分布: {df['F_Score'].value_counts().sort_index().to_dict()}")
        logger.debug(f"M_Score分布: {df['M_Score'].value_counts().sort_index().to_dict()}")
        logger.debug(f"P_Score分布: {df['P_Score'].value_counts().sort_index().to_dict()}")

        return df

    def entropy_weight_method(self, columns=None):
        """
        熵权法确定指标权重

        Args:
            columns (list, optional): 需要计算权重的列名列表

        Returns:
            dict: 指标权重
        """
        if self.scored_data is None:
            raise ValueError("请先计算RFM评分")

        if columns is None:
            columns = ['R_Score', 'F_Score', 'M_Score', 'P_Score']

        # 获取数据矩阵
        X = self.scored_data[columns].values.astype(float)

        # 数据标准化（归一化）
        X_normalized = self._normalize_matrix(X)

        # 计算每个指标的熵值
        entropy = self._calculate_entropy(X_normalized)

        # 计算差异系数
        diversity = 1 - entropy

        # 计算权重
        weights = diversity / np.sum(diversity)

        # 创建权重字典
        weights_dict = dict(zip(columns, weights))

        self.weights = weights_dict
        logger.info("熵权法计算权重完成:")
        for col, w in weights_dict.items():
            logger.debug(f"  {col}: {w:.4f} ({w * 100:.2f}%)")

        return weights_dict

    def _normalize_matrix(self, X):
        """
        归一化矩阵

        Args:
            X (numpy.ndarray): 原始矩阵

        Returns:
            numpy.ndarray: 归一化后的矩阵
        """
        # 按列归一化
        col_sums = np.sum(X, axis=0)
        # 避免除以零
        col_sums = np.where(col_sums == 0, 1, col_sums)
        X_normalized = X / col_sums[np.newaxis, :]

        return X_normalized

    def _calculate_entropy(self, X):
        """
        计算熵值

        Args:
            X (numpy.ndarray): 归一化后的矩阵

        Returns:
            numpy.ndarray: 各列的熵值
        """
        n_samples = X.shape[0]

        # 避免log(0)
        X = np.where(X == 0, np.finfo(float).eps, X)

        # 计算熵值
        entropy = -np.sum(X * np.log(X), axis=0) / np.log(n_samples)

        return entropy

    def calculate_composite_score(self):
        """
        计算综合得分

        Returns:
            pandas.DataFrame: 包含综合得分的数据
        """
        if self.scored_data is None:
            raise ValueError("请先计算RFM评分")

        if self.weights is None:
            # 如果没有权重，使用等权重
            logger.warning("未找到权重信息，使用等权重计算综合得分")
            columns = ['R_Score', 'F_Score', 'M_Score', 'P_Score']
            self.weights = {col: 1.0 / len(columns) for col in columns}

        df = self.scored_data.copy()

        # 计算加权得分
        df['Weighted_R'] = df['R_Score'] * self.weights.get('R_Score', 0.25)
        df['Weighted_F'] = df['F_Score'] * self.weights.get('F_Score', 0.25)
        df['Weighted_M'] = df['M_Score'] * self.weights.get('M_Score', 0.25)
        df['Weighted_P'] = df['P_Score'] * self.weights.get('P_Score', 0.25)

        # 计算综合得分
        df['Composite_Score'] = df[['Weighted_R', 'Weighted_F', 'Weighted_M', 'Weighted_P']].sum(axis=1)

        # 归一化综合得分到0-100范围
        min_score = df['Composite_Score'].min()
        max_score = df['Composite_Score'].max()
        df['Normalized_Score'] = ((df['Composite_Score'] - min_score) / (max_score - min_score)) * 100

        self.composite_score = df
        logger.info("综合得分计算完成:")
        logger.debug(f"  综合得分范围: {df['Composite_Score'].min():.4f} - {df['Composite_Score'].max():.4f}")
        logger.debug(f"  归一化得分范围: {df['Normalized_Score'].min():.2f} - {df['Normalized_Score'].max():.2f}")

        return df

    def get_features_for_clustering(self, use_scores=True, normalize=True):
        """
        获取用于聚类的特征矩阵

        Args:
            use_scores (bool): 是否使用评分数据
            normalize (bool): 是否标准化

        Returns:
            numpy.ndarray: 特征矩阵
        """
        if use_scores:
            if self.scored_data is None:
                raise ValueError("请先计算RFM评分")
            # 使用评分数据
            features = self.scored_data[['R_Score', 'F_Score', 'M_Score', 'P_Score']].values
        else:
            if self.rfm_data is None:
                raise ValueError("请先提供RFM数据")
            # 使用原始RFM数据
            features = self.rfm_data[['Recency', 'Frequency', 'Monetary', 'Profit']].values

        if normalize:
            # Z-score标准化
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            features = scaler.fit_transform(features)

        return features

    def get_scored_data(self):
        """
        获取评分后的数据

        Returns:
            pandas.DataFrame: 评分后的数据
        """
        return self.scored_data

    def get_composite_score(self):
        """
        获取综合得分数据

        Returns:
            pandas.DataFrame: 综合得分数据
        """
        return self.composite_score

    def get_weights(self):
        """
        获取指标权重

        Returns:
            dict: 指标权重
        """
        return self.weights

    def get_rfm_data(self):
        """
        获取RFM数据

        Returns:
            pandas.DataFrame: RFM数据
        """
        return self.rfm_data
