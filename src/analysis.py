# -*- coding: utf-8 -*-
"""
结果分析和营销策略建议模块
"""

import pandas as pd
import numpy as np
import os
import logging

# 获取日志器
logger = logging.getLogger(__name__)


class ResultAnalyzer:
    """结果分析类"""

    def __init__(self, output_dir=None):
        """
        初始化结果分析器

        Args:
            output_dir (str, optional): 输出目录
        """
        self.output_dir = output_dir
        self.cluster_profiles = {}
        self.marketing_strategies = {}

    def _get_output_dir(self):
        """
        获取输出目录

        Returns:
            str: 输出目录路径
        """
        if self.output_dir:
            return self.output_dir
        # 默认使用当前工作目录下的 output 文件夹
        return os.path.join(os.getcwd(), 'output')

    def analyze_clusters(self, data, cluster_col='Cluster',
                          feature_cols=None):
        """
        分析各聚类簇的特征

        Args:
            data (pandas.DataFrame): 包含聚类标签的数据
            cluster_col (str): 聚类标签列名
            feature_cols (list): 特征列名列表

        Returns:
            dict: 各聚类簇的特征分析
        """
        if feature_cols is None:
            feature_cols = ['Recency', 'Frequency', 'Monetary', 'Profit',
                             'R_Score', 'F_Score', 'M_Score', 'P_Score',
                             'Composite_Score', 'Normalized_Score']

        # 只保留数据中存在的列
        existing_cols = [col for col in feature_cols if col in data.columns]

        # 按聚类分组计算统计量
        cluster_stats = data.groupby(cluster_col)[existing_cols].agg(['count', 'mean', 'std', 'min', 'max'])

        # 创建簇特征画像
        self.cluster_profiles = {}

        for cluster in sorted(data[cluster_col].unique()):
            cluster_data = data[data[cluster_col] == cluster]

            profile = {
                'cluster_id': cluster,
                'customer_count': len(cluster_data),
                'percentage': len(cluster_data) / len(data) * 100,
                'stats': cluster_stats.loc[cluster].to_dict(),
                'characteristics': self._extract_characteristics(cluster_data),
            }

            self.cluster_profiles[cluster] = profile

        logger.info("=" * 60)
        logger.info("聚类簇特征分析完成")
        logger.info("=" * 60)
        for cluster, profile in self.cluster_profiles.items():
            logger.info(f"\n簇 {cluster}:")
            logger.info(f"  客户数量: {profile['customer_count']} ({profile['percentage']:.2f}%)")
            logger.info(f"  特征描述: {profile['characteristics']['description']}")

        return self.cluster_profiles

    def _extract_characteristics(self, cluster_data):
        """
        提取聚类簇的特征描述

        Args:
            cluster_data (pandas.DataFrame): 单个簇的数据

        Returns:
            dict: 特征描述
        """
        characteristics = {
            'description': '',
            'r_level': '',
            'f_level': '',
            'm_level': '',
            'p_level': '',
            'value_level': '',
        }

        # 获取得分数据
        if 'R_Score' in cluster_data.columns:
            r_mean = cluster_data['R_Score'].mean()
            if r_mean >= 4:
                characteristics['r_level'] = '高'
            elif r_mean >= 2.5:
                characteristics['r_level'] = '中'
            else:
                characteristics['r_level'] = '低'

        if 'F_Score' in cluster_data.columns:
            f_mean = cluster_data['F_Score'].mean()
            if f_mean >= 4:
                characteristics['f_level'] = '高'
            elif f_mean >= 2.5:
                characteristics['f_level'] = '中'
            else:
                characteristics['f_level'] = '低'

        if 'M_Score' in cluster_data.columns:
            m_mean = cluster_data['M_Score'].mean()
            if m_mean >= 4:
                characteristics['m_level'] = '高'
            elif m_mean >= 2.5:
                characteristics['m_level'] = '中'
            else:
                characteristics['m_level'] = '低'

        if 'P_Score' in cluster_data.columns:
            p_mean = cluster_data['P_Score'].mean()
            if p_mean >= 4:
                characteristics['p_level'] = '高'
            elif p_mean >= 2.5:
                characteristics['p_level'] = '中'
            else:
                characteristics['p_level'] = '低'

        # 综合价值水平
        if 'Normalized_Score' in cluster_data.columns:
            value_mean = cluster_data['Normalized_Score'].mean()
            if value_mean >= 70:
                characteristics['value_level'] = '高价值'
            elif value_mean >= 40:
                characteristics['value_level'] = '中价值'
            else:
                characteristics['value_level'] = '低价值'

        # 生成描述
        description_parts = []

        if characteristics['r_level'] == '高':
            description_parts.append('最近有购买')
        elif characteristics['r_level'] == '低':
            description_parts.append('很久未购买')

        if characteristics['f_level'] == '高':
            description_parts.append('购买频率高')
        elif characteristics['f_level'] == '低':
            description_parts.append('购买频率低')

        if characteristics['m_level'] == '高':
            description_parts.append('消费金额高')
        elif characteristics['m_level'] == '低':
            description_parts.append('消费金额低')

        if characteristics['p_level'] == '高':
            description_parts.append('利润贡献高')
        elif characteristics['p_level'] == '低':
            description_parts.append('利润贡献低')

        characteristics['description'] = '，'.join(description_parts) if description_parts else '一般客户'

        return characteristics

    def generate_marketing_strategies(self, cluster_profiles=None):
        """
        生成营销策略建议

        Args:
            cluster_profiles (dict, optional): 聚类簇特征分析

        Returns:
            dict: 营销策略建议
        """
        if cluster_profiles is None:
            cluster_profiles = self.cluster_profiles

        if not cluster_profiles:
            raise ValueError("请先进行聚类簇特征分析")

        self.marketing_strategies = {}

        for cluster, profile in cluster_profiles.items():
            char = profile['characteristics']

            # 根据特征生成营销策略
            strategy = self._create_strategy_for_cluster(char, profile)
            self.marketing_strategies[cluster] = strategy

            logger.info(f"\n{'='*60}")
            logger.info(f"簇 {cluster} - {char['value_level']}客户")
            logger.info(f"{'='*60}")
            logger.info(f"客户群体特征: {char['description']}")
            logger.info(f"\n营销策略建议:")
            for key, value in strategy['strategies'].items():
                logger.info(f"  {key}: {value}")

        return self.marketing_strategies

    def _create_strategy_for_cluster(self, characteristics, profile):
        """
        为特定聚类簇创建营销策略

        Args:
            characteristics (dict): 特征描述
            profile (dict): 簇特征画像

        Returns:
            dict: 营销策略
        """
        strategy = {
            'cluster_name': '',
            'strategies': {},
            'priority': '',
        }

        r_level = characteristics['r_level']
        f_level = characteristics['f_level']
        m_level = characteristics['m_level']
        p_level = characteristics['p_level']
        value_level = characteristics['value_level']

        # 确定簇命名
        if r_level == '高' and f_level == '高' and m_level == '高' and p_level == '高':
            strategy['cluster_name'] = '重要价值客户'
            strategy['priority'] = '最高优先级'
            strategy['strategies'] = {
                '客户关系管理': '建立VIP专属服务团队，提供一对一专属顾问服务',
                '忠诚度计划': '提供专属积分兑换特权，优先体验新品试用权',
                '营销策略': '邀请参与产品共创，邀请参加高端会员活动',
                '产品推荐': '推荐高端定制产品，优先购买优惠',
            }
        elif r_level == '高' and f_level == '高' and m_level in ['中', '高']:
            strategy['cluster_name'] = '重要发展客户'
            strategy['priority'] = '高优先级'
            strategy['strategies'] = {
                '客户关系管理': '保持定期沟通，了解需求变化',
                '忠诚度计划': '推出会员升级激励计划',
                '营销策略': '交叉销售，推荐相关产品',
                '产品推荐': '推荐高利润产品组合',
            }
        elif r_level == '低' and f_level == '高' and m_level == '高':
            strategy['cluster_name'] = '重要挽留客户'
            strategy['priority'] = '高优先级'
            strategy['strategies'] = {
                '客户关系管理': '主动联系，了解流失原因',
                '忠诚度计划': '推出回归激励政策',
                '营销策略': '个性化优惠召回，限时特惠活动',
                '产品推荐': '推荐最新热门产品',
            }
        elif r_level == '高' and f_level == '低':
            strategy['cluster_name'] = '新客户'
            strategy['priority'] = '中优先级'
            strategy['strategies'] = {
                '客户关系管理': '欢迎礼包，新用户引导',
                '忠诚度计划': '首单优惠，注册奖励',
                '营销策略': '培育客户教育，产品推荐',
                '产品推荐': '入门级产品，热门产品组合',
            }
        elif r_level == '低' and f_level == '低' and m_level == '低':
            strategy['cluster_name'] = '流失客户'
            strategy['priority'] = '低优先级'
            strategy['strategies'] = {
                '客户关系管理': '低成本召回尝试',
                '忠诚度计划': '超大力度回归优惠',
                '营销策略': '定期推送热门产品信息',
                '产品推荐': '特价产品，清仓产品',
            }
        else:
            strategy['cluster_name'] = '一般客户'
            strategy['priority'] = '中优先级'
            strategy['strategies'] = {
                '客户关系管理': '保持常规沟通',
                '忠诚度计划': '常规会员福利',
                '营销策略': '常规营销活动推送',
                '产品推荐': '热门产品，推荐',
            }

        return strategy

    def generate_report(self, data, cluster_col='Cluster', output_path=None):
        """
        生成详细的分析报告

        Args:
            data (pandas.DataFrame): 包含聚类标签的数据
            cluster_col (str): 聚类标签列名
            output_path (str, optional): 输出路径

        Returns:
            str: 报告内容
        """
        if output_path is None:
            output_dir = self._get_output_dir()
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, 'customer_segmentation_report.txt')

        report_lines = []

        # 报告标题
        report_lines.append("=" * 80)
        report_lines.append("客户细分分析报告")
        report_lines.append("=" * 80)
        report_lines.append("")

        # 总体概况
        report_lines.append("一、总体概况")
        report_lines.append("-" * 80)
        report_lines.append("总客户数: {:,}".format(len(data)))
        report_lines.append("聚类数量: {}".format(len(data[cluster_col].unique())))
        report_lines.append("")

        # 各簇概况
        report_lines.append("二、各聚类簇概况")
        report_lines.append("-" * 80)

        for cluster, profile in self.cluster_profiles.items():
            strategy = self.marketing_strategies.get(cluster, {})
            report_lines.append(f"\n【簇 {cluster}】{strategy.get('cluster_name', '未命名')}")
            report_lines.append(f"  客户数量: {profile['customer_count']:,} ({profile['percentage']:.2f}%)")
            report_lines.append(f"  价值等级: {profile['characteristics']['value_level']}")
            report_lines.append(f"  特征描述: {profile['characteristics']['description']}")
            report_lines.append(f"  优先级: {strategy.get('priority', '未确定')}")

        report_lines.append("")

        # 详细特征分析
        report_lines.append("三、详细特征分析")
        report_lines.append("-" * 80)

        for cluster, profile in self.cluster_profiles.items():
            report_lines.append(f"\n【簇 {cluster}】详细统计")
            report_lines.append("  " + "-" * 70)

            stats = profile['stats']
            for key, value in stats.items():
                if isinstance(value, dict):
                    report_lines.append(f"  {key}:")
                    for stat_name, stat_value in value.items():
                        report_lines.append(f"    {stat_name}: {stat_value:.4f}")
                else:
                    report_lines.append(f"  {key}: {value}")

        report_lines.append("")

        # 营销策略建议
        report_lines.append("四、营销策略建议")
        report_lines.append("-" * 80)

        for cluster, strategy in self.marketing_strategies.items():
            profile = self.cluster_profiles.get(cluster, {})
            report_lines.append(f"\n【簇 {cluster}】{strategy.get('cluster_name', '未命名')}")
            report_lines.append(f"  优先级: {strategy.get('priority', '未确定')}")
            report_lines.append(f"  客户数量: {profile.get('customer_count', 0):,} ({profile.get('percentage', 0):.2f}%)")
            report_lines.append("")
            report_lines.append("  营销策略:")
            for key, value in strategy.get('strategies', {}).items():
                report_lines.append(f"    - {key}: {value}")

        report_lines.append("")

        # 总结
        report_lines.append("五、总结与建议")
        report_lines.append("-" * 80)
        report_lines.append("")
        report_lines.append("1. 资源配置建议:")
        report_lines.append("   - 优先向高价值客户分配资源，确保其满意度和忠诚度")
        report_lines.append("   - 对重要发展客户投入资源进行培育，提升其价值")
        report_lines.append("   - 对流失客户采取针对性的召回策略")
        report_lines.append("")
        report_lines.append("2. 营销重点:")
        report_lines.append("   - 高价值客户: 关系维护、增值服务")
        report_lines.append("   - 发展客户: 交叉销售、升级销售")
        report_lines.append("   - 挽留客户: 回归激励、需求调研")
        report_lines.append("   - 新客户: 欢迎引导、体验优化")
        report_lines.append("")
        report_lines.append("3. 后续建议:")
        report_lines.append("   - 定期进行客户细分分析，跟踪客户价值变化")
        report_lines.append("   - 根据营销效果反馈，优化营销策略")
        report_lines.append("   - 建立客户生命周期管理体系")

        report_lines.append("")
        report_lines.append("=" * 80)
        report_lines.append("报告结束")
        report_lines.append("=" * 80)

        # 写入文件
        report_content = "\n".join(report_lines)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_content)

        logger.info(f"分析报告已保存到: {output_path}")

        return report_content

    def save_results(self, data, output_dir=None):
        """
        保存所有结果

        Args:
            data (pandas.DataFrame): 结果数据
            output_dir (str, optional): 输出目录
        """
        if output_dir is None:
            output_dir = self._get_output_dir()

        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)

        # 保存聚类结果
        result_path = os.path.join(output_dir, 'customer_segmentation_results.csv')
        data.to_csv(result_path, index=False, encoding='utf-8')
        logger.info(f"聚类结果已保存到: {result_path}")

        # 生成并保存分析报告
        self.generate_report(data)

        # 保存簇画像
        if self.cluster_profiles:
            profiles_path = os.path.join(output_dir, 'cluster_profiles.csv')

            # 转换为DataFrame
            profiles_data = []
            for cluster, profile in self.cluster_profiles.items():
                row = {
                    'Cluster': cluster,
                    'Customer_Count': profile['customer_count'],
                    'Percentage': profile['percentage'],
                    'Value_Level': profile['characteristics']['value_level'],
                    'Description': profile['characteristics']['description'],
                    'R_Level': profile['characteristics']['r_level'],
                    'F_Level': profile['characteristics']['f_level'],
                    'M_Level': profile['characteristics']['m_level'],
                    'P_Level': profile['characteristics']['p_level'],
                }
                profiles_data.append(row)

            profiles_df = pd.DataFrame(profiles_data)
            profiles_df.to_csv(profiles_path, index=False, encoding='utf-8')
            logger.info(f"簇画像已保存到: {profiles_path}")

    def get_cluster_profiles(self):
        """
        获取聚类簇特征画像

        Returns:
            dict: 聚类簇特征画像
        """
        return self.cluster_profiles

    def get_marketing_strategies(self):
        """
        获取营销策略建议

        Returns:
            dict: 营销策略建议
        """
        return self.marketing_strategies
