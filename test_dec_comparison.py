# -*- coding: utf-8 -*-
"""
DEC深度聚类与K-means对比测试脚本

路径处理：使用内联的项目根目录查找函数
"""

import os
import sys
import numpy as np
import logging
from datetime import datetime


def _inline_find_project_root(
    start_dir: str = None,
    markers: list = None,
    max_levels: int = 10
) -> str:
    """
    内联的项目根目录查找函数
    """
    if markers is None:
        markers = ['src', 'requirements.txt', 'setup.py', 'pyproject.toml', '.git', 'config']

    if start_dir is None:
        try:
            if '__file__' in dir():
                script_path = os.path.abspath(__file__)
                start_dir = os.path.dirname(script_path)
            else:
                start_dir = os.getcwd()
        except (NameError, AttributeError):
            start_dir = os.getcwd()

    current_dir = os.path.abspath(start_dir)

    for _ in range(max_levels):
        has_src = os.path.exists(os.path.join(current_dir, 'src'))
        if has_src:
            return current_dir

        parent_dir = os.path.dirname(current_dir)
        if parent_dir == current_dir:
            break
        current_dir = parent_dir

    return start_dir


# 路径初始化
PROJECT_ROOT = _inline_find_project_root()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_kmeans_clustering():
    """
    测试K-means聚类
    """
    from src.main import CustomerSegmentation

    logger.info("=" * 70)
    logger.info("测试K-means聚类")
    logger.info("=" * 70)

    # 创建客户细分系统
    cs = CustomerSegmentation(
        use_sample_data=True,
        output_dir=os.path.join(PROJECT_ROOT, 'output', 'kmeans'),
        log_level="INFO",
        clustering_method='kmeans'
    )

    # 执行客户细分
    start_time = datetime.now()
    results = cs.run(
        k_min=2,
        k_max=8,
        k_method='both',
        scoring_method='quantile',
        scoring_levels=5
    )
    end_time = datetime.now()

    # 获取评估指标
    cluster_profiles = cs.get_cluster_profiles()
    marketing_strategies = cs.get_marketing_strategies()

    logger.info(f"\nK-means聚类完成，耗时: {end_time - start_time}")
    logger.info(f"最优K值: {cs.get_optimal_k()}")

    # 显示聚类分布
    cluster_counts = results['Cluster'].value_counts().sort_index()
    logger.info("\n聚类分布:")
    for cluster, count in cluster_counts.items():
        percentage = count / len(results) * 100
        logger.info(f"  簇 {cluster}: {count} 个客户 ({percentage:.2f}%)")

    return {
        'method': 'kmeans',
        'optimal_k': cs.get_optimal_k(),
        'elapsed_time': end_time - start_time,
        'results': results,
        'cluster_profiles': cluster_profiles,
        'marketing_strategies': marketing_strategies,
        'cluster_labels': cs.get_cluster_labels()
    }


def test_dec_clustering():
    """
    测试DEC深度聚类
    """
    from src.main import CustomerSegmentation

    logger.info("\n" + "=" * 70)
    logger.info("测试DEC深度聚类")
    logger.info("=" * 70)

    # 创建客户细分系统
    cs = CustomerSegmentation(
        use_sample_data=True,
        output_dir=os.path.join(PROJECT_ROOT, 'output', 'dec'),
        log_level="INFO",
        clustering_method='dec',
        latent_dim=8,
        pretrain_epochs=50,  # 减少轮数以加快测试
        finetune_epochs=100,
        gamma=1.0
    )

    # 执行客户细分
    start_time = datetime.now()
    results = cs.run(
        k_min=2,
        k_max=8,
        k_method='both',
        scoring_method='quantile',
        scoring_levels=5
    )
    end_time = datetime.now()

    # 获取评估指标
    cluster_profiles = cs.get_cluster_profiles()
    marketing_strategies = cs.get_marketing_strategies()
    embeddings = cs.get_embeddings()

    logger.info(f"\nDEC深度聚类完成，耗时: {end_time - start_time}")
    logger.info(f"最优K值: {cs.get_optimal_k()}")
    if embeddings is not None:
        logger.info(f"嵌入表示维度: {embeddings.shape[1]}")

    # 显示聚类分布
    cluster_counts = results['Cluster'].value_counts().sort_index()
    logger.info("\n聚类分布:")
    for cluster, count in cluster_counts.items():
        percentage = count / len(results) * 100
        logger.info(f"  簇 {cluster}: {count} 个客户 ({percentage:.2f}%)")

    return {
        'method': 'dec',
        'optimal_k': cs.get_optimal_k(),
        'elapsed_time': end_time - start_time,
        'results': results,
        'cluster_profiles': cluster_profiles,
        'marketing_strategies': marketing_strategies,
        'cluster_labels': cs.get_cluster_labels(),
        'embeddings': embeddings
    }


def compare_results(kmeans_result, dec_result):
    """
    比较K-means和DEC的聚类结果

    Args:
        kmeans_result: K-means结果
        dec_result: DEC结果
    """
    logger.info("\n" + "=" * 70)
    logger.info("K-means vs DEC 聚类结果对比")
    logger.info("=" * 70)

    # 对比表格
    logger.info("\n【对比表格】")
    logger.info("-" * 70)
    logger.info(f"{'指标':<25} {'K-means':<25} {'DEC':<25}")
    logger.info("-" * 70)
    logger.info(f"{'最优K值':<25} {kmeans_result['optimal_k']:<25} {dec_result['optimal_k']:<25}")
    logger.info(f"{'运行时间':<25} {str(kmeans_result['elapsed_time']):<25} {str(dec_result['elapsed_time']):<25}")

    # 聚类分布对比
    logger.info("\n【聚类分布对比】")
    logger.info("-" * 70)

    kmeans_counts = kmeans_result['results']['Cluster'].value_counts().sort_index()
    dec_counts = dec_result['results']['Cluster'].value_counts().sort_index()

    logger.info("K-means聚类分布:")
    for cluster, count in kmeans_counts.items():
        percentage = count / len(kmeans_result['results']) * 100
        logger.info(f"  簇 {cluster}: {count} 个客户 ({percentage:.2f}%)")

    logger.info("\nDEC聚类分布:")
    for cluster, count in dec_counts.items():
        percentage = count / len(dec_result['results']) * 100
        logger.info(f"  簇 {cluster}: {count} 个客户 ({percentage:.2f}%)")

    # 保存对比结果
    output_dir = os.path.join(PROJECT_ROOT, 'output', 'comparison')
    os.makedirs(output_dir, exist_ok=True)

    # 保存结果对比
    kmeans_results_path = os.path.join(output_dir, 'kmeans_results.csv')
    dec_results_path = os.path.join(output_dir, 'dec_results.csv')

    kmeans_result['results'].to_csv(kmeans_results_path, index=False, encoding='utf-8-sig')
    dec_result['results'].to_csv(dec_results_path, index=False, encoding='utf-8-sig')

    logger.info(f"\n【结果已保存】")
    logger.info(f"K-means结果: {kmeans_results_path}")
    logger.info(f"DEC结果: {dec_results_path}")

    # 生成对比报告
    report_path = os.path.join(output_dir, 'comparison_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("K-means vs DEC 聚类结果对比报告\n")
        f.write("=" * 70 + "\n\n")

        f.write("【基本信息】\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'指标':<25} {'K-means':<25} {'DEC':<25}\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'最优K值':<25} {kmeans_result['optimal_k']:<25} {dec_result['optimal_k']:<25}\n")
        f.write(f"{'运行时间':<25} {str(kmeans_result['elapsed_time']):<25} {str(dec_result['elapsed_time']):<25}\n")

        f.write("\n【K-means聚类分布】\n")
        for cluster, count in kmeans_counts.items():
            percentage = count / len(kmeans_result['results']) * 100
            f.write(f"  簇 {cluster}: {count} 个客户 ({percentage:.2f}%)\n")

        f.write("\n【DEC聚类分布】\n")
        for cluster, count in dec_counts.items():
            percentage = count / len(dec_result['results']) * 100
            f.write(f"  簇 {cluster}: {count} 个客户 ({percentage:.2f}%)\n")

        if dec_result['embeddings'] is not None:
            f.write(f"\n【DEC嵌入信息】\n")
            f.write(f"  嵌入维度: {dec_result['embeddings'].shape[1]}\n")
            f.write(f"  嵌入形状: {dec_result['embeddings'].shape}\n")

    logger.info(f"对比报告: {report_path}")


def main():
    """主函数"""
    logger.info("开始K-means与DEC聚类对比测试...")
    logger.info("-" * 70)

    try:
        # 测试K-means
        kmeans_result = test_kmeans_clustering()

        # 测试DEC
        dec_result = test_dec_clustering()

        # 对比结果
        compare_results(kmeans_result, dec_result)

        logger.info("\n" + "=" * 70)
        logger.info("对比测试完成！")
        logger.info("=" * 70)

    except Exception as e:
        logger.error(f"测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
