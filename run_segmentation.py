# -*- coding: utf-8 -*-
"""
客户细分系统运行脚本
"""

import os
import sys
import argparse
import logging

# 获取项目根目录并添加到sys.path
# 只在入口脚本中设置一次路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 导入项目模块
from src.main import CustomerSegmentation


def setup_global_logging(
    log_level: str = "INFO",
    log_to_console: bool = True,
    log_to_file: bool = False,
    log_file_path: str = None,
    silent: bool = False
):
    """
    配置全局日志

    Args:
        log_level: 日志级别
        log_to_console: 是否输出到控制台
        log_to_file: 是否输出到文件
        log_file_path: 日志文件路径
        silent: 是否静默模式
    """
    if silent:
        # 静默模式：配置根日志器使用 NullHandler
        root_logger = logging.getLogger()
        root_logger.addHandler(logging.NullHandler())
        return

    # 配置根日志器
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # 移除现有处理器
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # 创建格式化器
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # 控制台处理器
    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    # 文件处理器
    if log_to_file and log_file_path:
        # 确保目录存在
        log_dir = os.path.dirname(log_file_path)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir)

        file_handler = logging.FileHandler(log_file_path, encoding='utf-8')
        file_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)


def run_with_sample_data(
    output_dir: str = None,
    log_level: str = "INFO",
    silent: bool = False,
    clustering_method: str = 'kmeans',
    latent_dim: int = 10,
    pretrain_epochs: int = 100,
    finetune_epochs: int = 200,
    gamma: float = 1.0,
    device: str = None
):
    """
    使用示例数据运行

    Args:
        output_dir: 输出目录
        log_level: 日志级别
        silent: 是否静默模式
        clustering_method: 聚类方法 ('kmeans' 或 'dec')
        latent_dim: DEC嵌入空间维度
        pretrain_epochs: DEC预训练轮数
        finetune_epochs: DEC微调轮数
        gamma: DEC聚类损失权重
        device: 计算设备

    Returns:
        CustomerSegmentation: 客户细分系统实例
    """
    # 创建客户细分系统
    cs = CustomerSegmentation(
        use_sample_data=True,
        output_dir=output_dir,
        log_level=log_level,
        silent=silent,
        clustering_method=clustering_method,
        latent_dim=latent_dim,
        pretrain_epochs=pretrain_epochs,
        finetune_epochs=finetune_epochs,
        gamma=gamma,
        device=device
    )

    # 执行客户细分
    results = cs.run(
        k_min=2,
        k_max=10,
        k_method='both',
        scoring_method='quantile',
        scoring_levels=5
    )

    return cs


def run_with_custom_data(
    data_path: str,
    output_dir: str = None,
    log_level: str = "INFO",
    silent: bool = False,
    clustering_method: str = 'kmeans',
    latent_dim: int = 10,
    pretrain_epochs: int = 100,
    finetune_epochs: int = 200,
    gamma: float = 1.0,
    device: str = None
):
    """
    使用自定义数据运行

    Args:
        data_path: 数据文件路径
        output_dir: 输出目录
        log_level: 日志级别
        silent: 是否静默模式
        clustering_method: 聚类方法 ('kmeans' 或 'dec')
        latent_dim: DEC嵌入空间维度
        pretrain_epochs: DEC预训练轮数
        finetune_epochs: DEC微调轮数
        gamma: DEC聚类损失权重
        device: 计算设备

    Returns:
        CustomerSegmentation: 客户细分系统实例
    """
    # 检查文件是否存在
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")

    # 创建客户细分系统
    cs = CustomerSegmentation(
        data_path=data_path,
        use_sample_data=False,
        output_dir=output_dir,
        log_level=log_level,
        silent=silent,
        clustering_method=clustering_method,
        latent_dim=latent_dim,
        pretrain_epochs=pretrain_epochs,
        finetune_epochs=finetune_epochs,
        gamma=gamma,
        device=device
    )

    # 执行客户细分
    results = cs.run(
        k_min=2,
        k_max=10,
        k_method='both',
        scoring_method='quantile',
        scoring_levels=5
    )

    return cs


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='客户细分系统')

    # 数据参数
    parser.add_argument('--data', type=str, help='数据文件路径 (CSV格式)')
    parser.add_argument('--sample', action='store_true', help='使用示例数据')
    parser.add_argument('--output', type=str, help='输出目录路径')

    # 聚类方法选择
    parser.add_argument('--method', type=str, default='kmeans',
                        choices=['kmeans', 'dec'],
                        help='聚类方法: kmeans (传统K-means) 或 dec (深度聚类) (默认: kmeans)')

    # DEC深度聚类参数
    parser.add_argument('--latent-dim', type=int, default=10,
                        help='DEC嵌入空间维度 (默认: 10)')
    parser.add_argument('--pretrain-epochs', type=int, default=100,
                        help='DEC自编码器预训练轮数 (默认: 100)')
    parser.add_argument('--finetune-epochs', type=int, default=200,
                        help='DEC微调轮数 (默认: 200)')
    parser.add_argument('--gamma', type=float, default=1.0,
                        help='DEC聚类损失权重 (默认: 1.0)')
    parser.add_argument('--device', type=str, default=None,
                        choices=['cuda', 'cpu'],
                        help='计算设备 (默认: 自动选择, 优先cuda)')

    # 日志参数
    parser.add_argument('--log-level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                        help='日志级别 (默认: INFO)')
    parser.add_argument('--silent', action='store_true', help='静默模式，不输出任何日志')
    parser.add_argument('--log-file', type=str, help='日志文件路径')

    args = parser.parse_args()

    # 配置全局日志
    setup_global_logging(
        log_level=args.log_level,
        log_to_console=not args.silent,
        log_to_file=args.log_file is not None,
        log_file_path=args.log_file,
        silent=args.silent
    )

    # 获取日志器
    logger = logging.getLogger(__name__)

    try:
        # 确定输出目录
        output_dir = args.output
        if output_dir is None:
            output_dir = os.path.join(PROJECT_ROOT, 'output')

        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)

        # 运行客户细分
        if args.data:
            if not args.silent:
                method_name = "DEC深度聚类" if args.method == 'dec' else "K-means聚类"
                logger.info(f"使用 {method_name}, 数据文件: {args.data}")
            cs = run_with_custom_data(
                data_path=args.data,
                output_dir=output_dir,
                log_level=args.log_level,
                silent=args.silent,
                clustering_method=args.method,
                latent_dim=args.latent_dim,
                pretrain_epochs=args.pretrain_epochs,
                finetune_epochs=args.finetune_epochs,
                gamma=args.gamma,
                device=args.device
            )
        elif args.sample:
            if not args.silent:
                method_name = "DEC深度聚类" if args.method == 'dec' else "K-means聚类"
                logger.info(f"使用示例数据，聚类方法: {method_name}")
            cs = run_with_sample_data(
                output_dir=output_dir,
                log_level=args.log_level,
                silent=args.silent,
                clustering_method=args.method,
                latent_dim=args.latent_dim,
                pretrain_epochs=args.pretrain_epochs,
                finetune_epochs=args.finetune_epochs,
                gamma=args.gamma,
                device=args.device
            )
        else:
            if not args.silent:
                logger.warning("未指定数据文件，将使用示例数据进行演示")
            cs = run_with_sample_data(
                output_dir=output_dir,
                log_level=args.log_level,
                silent=args.silent,
                clustering_method=args.method,
                latent_dim=args.latent_dim,
                pretrain_epochs=args.pretrain_epochs,
                finetune_epochs=args.finetune_epochs,
                gamma=args.gamma,
                device=args.device
            )

        # 显示结果摘要（非静默模式）
        if not args.silent:
            results = cs.get_results()
            if results is not None:
                logger.info("\n" + "=" * 60)
                logger.info("客户细分结果摘要")
                logger.info("=" * 60)

                # 聚类方法
                method_used = cs.get_clustering_method()
                method_name = "DEC深度聚类" if method_used == 'dec' else "K-means聚类"
                logger.info(f"\n使用聚类方法: {method_name}")

                # 聚类分布
                logger.info("\n聚类分布:")
                cluster_counts = results['Cluster'].value_counts().sort_index()
                for cluster, count in cluster_counts.items():
                    percentage = count / len(results) * 100
                    logger.info(f"  簇 {cluster}: {count} 个客户 ({percentage:.2f}%)")

                # 如果是DEC，显示嵌入维度
                if method_used == 'dec':
                    embeddings = cs.get_embeddings()
                    if embeddings is not None:
                        logger.info(f"\n嵌入表示维度: {embeddings.shape[1]}")

            logger.info("\n" + "=" * 60)
            logger.info("分析完成！")
            logger.info("=" * 60)
            logger.info(f"\n所有结果已保存到: {output_dir}")

    except Exception as e:
        logger.error(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
