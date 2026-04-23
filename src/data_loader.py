# -*- coding: utf-8 -*-
"""
数据加载和预处理模块
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import logging

# 获取日志器
logger = logging.getLogger(__name__)


class DataLoader:
    """数据加载和预处理类"""

    def __init__(self, data_path=None, data_dir=None):
        """
        初始化数据加载器

        Args:
            data_path (str, optional): 数据文件路径
            data_dir (str, optional): 数据目录路径
        """
        self.data_path = data_path
        self.data_dir = data_dir
        self.raw_data = None
        self.processed_data = None
        self.rfm_data = None

    def _get_data_dir(self):
        """
        获取数据目录

        Returns:
            str: 数据目录路径
        """
        if self.data_dir:
            return self.data_dir
        # 默认使用当前文件所在目录的上级目录下的 data 文件夹
        try:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            return os.path.join(base_dir, 'data')
        except (NameError, AttributeError):
            # 如果 __file__ 不可用，使用当前工作目录
            return os.path.join(os.getcwd(), 'data')

    def load_data(self, file_path=None):
        """
        加载数据

        Args:
            file_path (str, optional): 数据文件路径

        Returns:
            pandas.DataFrame: 原始数据
        """
        if file_path:
            self.data_path = file_path

        if self.data_path is None:
            raise ValueError("请提供数据文件路径")

        # 读取CSV文件
        try:
            self.raw_data = pd.read_csv(self.data_path, encoding='utf-8')
        except UnicodeDecodeError:
            self.raw_data = pd.read_csv(self.data_path, encoding='gbk')

        logger.info(f"成功加载数据，共 {len(self.raw_data)} 条记录")
        logger.debug(f"数据列名: {list(self.raw_data.columns)}")

        return self.raw_data

    def preprocess_data(self, customer_id_col='CustomerID', date_col='InvoiceDate',
                        amount_col='TotalAmount', profit_col='Profit'):
        """
        数据预处理

        Args:
            customer_id_col (str): 客户ID列名
            date_col (str): 日期列名
            amount_col (str): 金额列名
            profit_col (str): 利润列名

        Returns:
            pandas.DataFrame: 处理后的数据
        """
        if self.raw_data is None:
            raise ValueError("请先加载数据")

        # 复制原始数据
        df = self.raw_data.copy()

        # 处理缺失值
        df = df.dropna(subset=[customer_id_col])

        # 转换日期格式
        if df[date_col].dtype == 'object':
            df[date_col] = pd.to_datetime(df[date_col])

        # 确保金额列是数值型
        df[amount_col] = pd.to_numeric(df[amount_col], errors='coerce').fillna(0)
        if profit_col in df.columns:
            df[profit_col] = pd.to_numeric(df[profit_col], errors='coerce').fillna(0)

        self.processed_data = df
        logger.info(f"数据预处理完成，共 {len(df)} 条有效记录")

        return df

    def calculate_rfm(self, customer_id_col='CustomerID', date_col='InvoiceDate',
                      invoice_no_col='InvoiceNo', amount_col='TotalAmount',
                      profit_col='Profit', reference_date=None):
        """
        计算RFM指标

        Args:
            customer_id_col (str): 客户ID列名
            date_col (str): 日期列名
            invoice_no_col (str): 订单号列名
            amount_col (str): 金额列名
            profit_col (str): 利润列名
            reference_date (datetime, optional): 参考日期，默认使用数据中的最大日期

        Returns:
            pandas.DataFrame: RFM数据
        """
        if self.processed_data is None:
            raise ValueError("请先进行数据预处理")

        df = self.processed_data.copy()

        # 设置参考日期
        if reference_date is None:
            reference_date = df[date_col].max() + pd.Timedelta(days=1)

        # 计算Recency: 最近一次购买距离参考日期的天数
        customer_recency = df.groupby(customer_id_col)[date_col].max().reset_index()
        customer_recency['Recency'] = (reference_date - customer_recency[date_col]).dt.days

        # 计算Frequency: 购买次数
        customer_frequency = df.groupby(customer_id_col)[invoice_no_col].nunique().reset_index()
        customer_frequency.columns = [customer_id_col, 'Frequency']

        # 计算Monetary: 总消费金额
        customer_monetary = df.groupby(customer_id_col)[amount_col].sum().reset_index()
        customer_monetary.columns = [customer_id_col, 'Monetary']

        # 计算Profit: 总利润
        if profit_col in df.columns:
            customer_profit = df.groupby(customer_id_col)[profit_col].sum().reset_index()
            customer_profit.columns = [customer_id_col, 'Profit']
        else:
            # 如果没有利润列，默认利润为金额的20%
            customer_profit = df.groupby(customer_id_col)[amount_col].sum().reset_index()
            customer_profit.columns = [customer_id_col, 'Profit']
            customer_profit['Profit'] = customer_profit['Profit'] * 0.2

        # 合并所有指标
        rfm = pd.merge(customer_recency[[customer_id_col, 'Recency']],
                       customer_frequency, on=customer_id_col)
        rfm = pd.merge(rfm, customer_monetary, on=customer_id_col)
        rfm = pd.merge(rfm, customer_profit, on=customer_id_col)

        self.rfm_data = rfm
        logger.info(f"RFM指标计算完成，共 {len(rfm)} 个客户")
        logger.debug(f"RFM指标统计:\n{rfm[['Recency', 'Frequency', 'Monetary', 'Profit']].describe()}")

        return rfm

    def get_rfm_data(self):
        """
        获取RFM数据

        Returns:
            pandas.DataFrame: RFM数据
        """
        if self.rfm_data is None:
            raise ValueError("请先计算RFM指标")
        return self.rfm_data

    def generate_sample_data(self, n_customers=1000, n_transactions=5000, save_to_disk=True):
        """
        生成示例数据

        Args:
            n_customers (int): 客户数量
            n_transactions (int): 交易数量
            save_to_disk (bool): 是否保存到磁盘

        Returns:
            pandas.DataFrame: 示例数据
        """
        np.random.seed(42)

        # 生成客户ID
        customer_ids = [f'C{str(i).zfill(5)}' for i in range(1, n_customers + 1)]

        # 生成交易数据
        transactions = []
        start_date = datetime(2023, 1, 1)
        end_date = datetime(2024, 12, 31)

        for i in range(n_transactions):
            customer_id = np.random.choice(customer_ids)
            days = np.random.randint(0, (end_date - start_date).days)
            invoice_date = start_date + pd.Timedelta(days=days)
            invoice_no = f'INV{str(i + 1).zfill(6)}'

            # 生成金额（不同客户群体有不同消费行为）
            if hash(customer_id) % 10 < 2:  # 20% 高价值客户
                total_amount = np.random.uniform(500, 5000)
            elif hash(customer_id) % 10 < 5:  # 30% 中等价值客户
                total_amount = np.random.uniform(100, 1000)
            else:  # 50% 低价值客户
                total_amount = np.random.uniform(10, 500)

            # 利润为金额的15%-35%
            profit = total_amount * np.random.uniform(0.15, 0.35)

            transactions.append({
                'CustomerID': customer_id,
                'InvoiceNo': invoice_no,
                'InvoiceDate': invoice_date,
                'TotalAmount': total_amount,
                'Profit': profit
            })

        self.raw_data = pd.DataFrame(transactions)
        logger.info(f"成功生成示例数据，共 {len(self.raw_data)} 条交易记录")

        # 保存示例数据
        if save_to_disk:
            data_dir = self._get_data_dir()
            os.makedirs(data_dir, exist_ok=True)
            sample_path = os.path.join(data_dir, 'sample_data.csv')
            self.raw_data.to_csv(sample_path, index=False, encoding='utf-8')
            logger.info(f"示例数据已保存到: {sample_path}")

        return self.raw_data
