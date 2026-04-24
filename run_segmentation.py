# -*- coding: utf-8 -*-
"""
客户细分系统运行脚本

路径处理说明：
1. 使用内联函数安全查找项目根目录（不依赖 __file__）
2. 支持脚本在任意子目录运行
3. 支持交互式环境
"""

import os
import sys
import argparse
import logging


def _inline_find_project_root(
    start_dir: str = None,
    markers: list = None,
    max_levels: int = 10
) -> str:
    """
    内联的项目根目录查找函数
    不依赖任何外部模块，确保在导入项目模块前就能正确初始化路径

    解决的问题：
    1. __file__ 在交互式环境中可能未定义 → 使用 os.getcwd() 回退
    2. 脚本在子目录时 → 向上查找标记文件
    3. 打包工具的特殊处理 → 多种回退方案

    Args:
        start_dir: 起始目录
        markers: 标记文件/目录列表
        max_levels: 最大向上查找层数

    Returns:
        str: 项目根目录路径
    """
    # 默认标记：用于识别项目根目录的文件/目录
    if markers is None:
        markers = [
            'src',                # 源代码目录（最可靠的标记）
            'requirements.txt',   # Python依赖文件
            'setup.py',           # 安装脚本
            'pyproject.toml',     # 现代Python项目配置
            '.git',               # Git仓库
            'config',             # 配置目录
            'run_segmentation.py' # 本脚本（如果在根目录）
        ]

    # 步骤1：安全获取起始目录
    if start_dir is None:
        try:
            # 尝试使用 __file__
            if '__file__' in dir():
                script_path = os.path.abspath(__file__)
                start_dir = os.path.dirname(script_path)
            else:
                # __file__ 未定义（如交互式环境）
                start_dir = os.getcwd()
        except (NameError, AttributeError):
            # 任何异常都回退到当前工作目录
            start_dir = os.getcwd()

    # 步骤2：从起始目录向上查找标记
    current_dir = os.path.abspath(start_dir)

    for _ in range(max_levels):
        # 检查当前目录是否包含标记
        has_src = os.path.exists(os.path.join(current_dir, 'src'))
        has_marker = False

        for marker in markers:
            if os.path.exists(os.path.join(current_dir, marker)):
                has_marker = True
                break

        # 关键：必须有 src 目录才认为是项目根
        # （因为我们所有的核心模块都在 src/ 下）
        if has_src:
            return current_dir

        # 向上移动一级
        parent_dir = os.path.dirname(current_dir)
        if parent_dir == current_dir:
            # 到达文件系统根目录，停止
            break
        current_dir = parent_dir

    # 步骤3：如果找不到，返回起始目录作为最后手段
    return start_dir


# ============================================================================
# 路径初始化：这是最重要的部分，必须在导入任何项目模块之前执行
# ============================================================================

# 1. 查找项目根目录
PROJECT_ROOT = _inline_find_project_root()

# 2. 将项目根目录添加到 sys.path（确保可以导入 src 下的模块）
# 使用 insert(0, ...) 确保优先级高于其他路径
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 3. （可选）验证：确保可以找到 src 目录
_src_path = os.path.join(PROJECT_ROOT, 'src')
if not os.path.exists(_src_path):
    # 这种情况不应该发生，因为 _inline_find_project_root 会确保有 src
    # 但为了极端鲁棒性，添加一个警告
    import warnings
    warnings.warn(
        f"Warning: src directory not found at {_src_path}. "
        f"Project root detected as: {PROJECT_ROOT}. "
        f"Imports may fail."
    )

# ============================================================================
# 现在可以安全地导入项目模块了
# ============================================================================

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
