# -*- coding: utf-8 -*-
"""
客户细分系统运行脚本
"""

import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.main import CustomerSegmentation


def run_with_sample_data():
    """使用示例数据运行"""
    print("=" * 80)
    print("客户细分系统 - 示例数据演示")
    print("=" * 80)
    print()

    # 创建客户细分系统
    cs = CustomerSegmentation(use_sample_data=True)

    # 执行客户细分
    results = cs.run(
        k_min=2,
        k_max=10,
        k_method='both',
        scoring_method='quantile',
        scoring_levels=5
    )

    return results, cs


def run_with_custom_data(data_path):
    """使用自定义数据运行"""
    print("=" * 80)
    print(f"客户细分系统 - 自定义数据: {data_path}")
    print("=" * 80)
    print()

    # 检查文件是否存在
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")

    # 创建客户细分系统
    cs = CustomerSegmentation(data_path=data_path, use_sample_data=False)

    # 执行客户细分
    results = cs.run(
        k_min=2,
        k_max=10,
        k_method='both',
        scoring_method='quantile',
        scoring_levels=5
    )

    return results, cs


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='客户细分系统')
    parser.add_argument('--data', type=str, help='数据文件路径 (CSV格式)')
    parser.add_argument('--sample', action='store_true', help='使用示例数据')

    args = parser.parse_args()

    try:
        if args.data:
            results, cs = run_with_custom_data(args.data)
        elif args.sample:
            results, cs = run_with_sample_data()
        else:
            print("未指定数据文件，将使用示例数据进行演示...")
            print()
            results, cs = run_with_sample_data()

        # 显示结果摘要
        print()
        print("=" * 80)
        print("客户细分结果摘要")
        print("=" * 80)

        # 显示前几行结果
        print("\n部分客户细分结果:")
        display_cols = ['CustomerID', 'Recency', 'Frequency', 'Monetary', 'Profit',
                        'R_Score', 'F_Score', 'M_Score', 'P_Score',
                        'Normalized_Score', 'Cluster']
        print(results[display_cols].head(10).to_string(index=False))

        # 显示聚类统计
        print("\n" + "-" * 80)
        print("聚类统计信息:")
        print("-" * 80)

        cluster_stats = results.groupby('Cluster').agg({
            'CustomerID': 'count',
            'Recency': 'mean',
            'Frequency': 'mean',
            'Monetary': 'mean',
            'Profit': 'mean',
            'Normalized_Score': 'mean'
        }).round(2)

        cluster_stats.columns = [
            '客户数量', '平均最近购买天数', '平均购买频率',
            '平均消费金额', '平均利润', '平均价值得分'
        ]

        print(cluster_stats.to_string())

        print("\n" + "=" * 80)
        print("分析完成！")
        print("=" * 80)
        print("\n所有结果已保存到 output 目录下，包括:")
        print("  - customer_segmentation_results.csv: 详细的客户细分结果")
        print("  - customer_segmentation_report.txt: 完整的分析报告")
        print("  - cluster_profiles.csv: 聚类簇特征画像")
        print("  - 多个可视化图片 (.png): 手肘法、轮廓系数、聚类分布等")

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
