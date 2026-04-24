# -*- coding: utf-8 -*-
"""
深度聚类（DEC - Deep Embedded Clustering）模块
基于自编码器 + 聚类损失联合优化
"""

import numpy as np
import os
import logging
from typing import Optional, List, Tuple, Dict, Any
import warnings

warnings.filterwarnings('ignore')

# 获取日志器
logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from tqdm import tqdm

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available. Deep clustering will not work.")


class Autoencoder(nn.Module):
    """
    自编码器网络
    用于学习数据的低维嵌入表示
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 10,
        hidden_dims: Optional[List[int]] = None,
        activation: str = 'relu',
        dropout: float = 0.1
    ):
        """
        初始化自编码器

        Args:
            input_dim: 输入特征维度
            latent_dim: 嵌入空间维度（低维表示）
            hidden_dims: 隐藏层维度列表
            activation: 激活函数类型 ('relu', 'leaky_relu', 'selu')
            dropout: Dropout比率
        """
        super(Autoencoder, self).__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        if hidden_dims is None:
            # 默认隐藏层：逐渐减小维度
            hidden_dims = []
            current_dim = input_dim
            while current_dim > latent_dim * 2:
                next_dim = max(latent_dim * 2, current_dim // 2)
                hidden_dims.append(next_dim)
                current_dim = next_dim

        self.hidden_dims = hidden_dims

        # 构建编码器
        encoder_layers = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                self._get_activation(activation),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim

        # 嵌入层
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        # 构建解码器
        decoder_layers = []
        prev_dim = latent_dim

        # 反向隐藏层
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                self._get_activation(activation),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim

        # 输出层（使用线性激活，因为输入是标准化的）
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

        # 初始化权重
        self._initialize_weights()

    def _get_activation(self, activation: str) -> nn.Module:
        """获取激活函数"""
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'leaky_relu':
            return nn.LeakyReLU(0.2)
        elif activation == 'selu':
            return nn.SELU()
        else:
            return nn.ReLU()

    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            Tuple[嵌入表示, 重构输出]
        """
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return z, x_recon

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """编码"""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """解码"""
        return self.decoder(z)


class DEC(nn.Module):
    """
    Deep Embedded Clustering (DEC) 模型
    联合优化自编码器重构损失和聚类损失
    """

    def __init__(
        self,
        autoencoder: Autoencoder,
        n_clusters: int,
        alpha: float = 1.0
    ):
        """
        初始化DEC模型

        Args:
            autoencoder: 预训练的自编码器
            n_clusters: 聚类数量
            alpha: Student's t-distribution的自由度参数
        """
        super(DEC, self).__init__()

        self.autoencoder = autoencoder
        self.n_clusters = n_clusters
        self.alpha = alpha

        # 聚类中心（可学习参数）
        self.cluster_centers = nn.Parameter(
            torch.Tensor(n_clusters, autoencoder.latent_dim)
        )

        # 初始化聚类中心
        nn.init.xavier_uniform_(self.cluster_centers)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """获取嵌入表示"""
        return self.autoencoder.encode(x)

    def soft_assignment(self, z: torch.Tensor) -> torch.Tensor:
        """
        计算软分配（Student's t-distribution）
        q_ij = (1 + ||z_i - u_j||^2 / alpha)^(-(alpha+1)/2)
        然后归一化

        Args:
            z: 嵌入表示 (n_samples, latent_dim)

        Returns:
            软分配概率矩阵 (n_samples, n_clusters)
        """
        # 计算每个样本到每个聚类中心的距离平方
        # z: (n, d), cluster_centers: (k, d)
        # 结果: (n, k)
        dist_squared = torch.sum(
            (z.unsqueeze(1) - self.cluster_centers.unsqueeze(0)) ** 2,
            dim=2
        )

        # Student's t-distribution核
        q = 1.0 / (1.0 + dist_squared / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)

        # 归一化
        q = q / torch.sum(q, dim=1, keepdim=True)

        return q

    def target_distribution(self, q: torch.Tensor) -> torch.Tensor:
        """
        计算目标分布（辅助分布）
        p_ij = q_ij^2 / sum_i q_ij

        Args:
            q: 软分配概率矩阵

        Returns:
            目标分布概率矩阵
        """
        weight = q ** 2 / q.sum(0)
        p = weight / weight.sum(1, keepdim=True)
        return p

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            Tuple[嵌入表示, 重构输出, 软分配概率]
        """
        z = self.get_embedding(x)
        x_recon = self.autoencoder.decode(z)
        q = self.soft_assignment(z)
        return z, x_recon, q


class DECTrainer:
    """
    DEC模型训练器
    包含预训练（自编码器）和微调（联合优化）两个阶段
    """

    def __init__(
        self,
        device: Optional[str] = None,
        random_state: int = 42
    ):
        """
        初始化训练器

        Args:
            device: 计算设备 ('cuda', 'cpu', None)
            random_state: 随机种子
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is not installed. Please install it with: "
                "pip install torch torchvision"
            )

        self.random_state = random_state
        torch.manual_seed(random_state)
        np.random.seed(random_state)

        # 设置设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        logger.info(f"Using device: {self.device}")

        # 训练状态
        self.autoencoder = None
        self.dec_model = None
        self.pretrain_losses = []
        self.finetune_losses = []
        self.n_clusters = None

    def pretrain_autoencoder(
        self,
        features: np.ndarray,
        latent_dim: int = 10,
        hidden_dims: Optional[List[int]] = None,
        epochs: int = 100,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        activation: str = 'relu',
        dropout: float = 0.1,
        verbose: bool = True
    ) -> Autoencoder:
        """
        预训练自编码器

        Args:
            features: 输入特征矩阵 (n_samples, n_features)
            latent_dim: 嵌入空间维度
            hidden_dims: 隐藏层维度列表
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            weight_decay: 权重衰减
            activation: 激活函数
            dropout: Dropout比率
            verbose: 是否显示训练进度

        Returns:
            训练好的自编码器
        """
        logger.info("=" * 60)
        logger.info("开始预训练自编码器")
        logger.info("=" * 60)
        logger.info(f"输入维度: {features.shape[1]}, 嵌入维度: {latent_dim}")
        logger.info(f"训练轮数: {epochs}, 批次大小: {batch_size}")

        # 转换为PyTorch张量
        X = torch.FloatTensor(features).to(self.device)

        # 创建数据加载器
        dataset = TensorDataset(X)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False
        )

        # 创建自编码器
        input_dim = features.shape[1]
        self.autoencoder = Autoencoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            dropout=dropout
        ).to(self.device)

        # 定义损失函数和优化器
        criterion = nn.MSELoss()
        optimizer = optim.Adam(
            self.autoencoder.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # 学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6
        )

        self.pretrain_losses = []
        best_loss = float('inf')
        best_state = None

        # 训练循环
        for epoch in range(epochs):
            self.autoencoder.train()
            epoch_loss = 0.0
            n_batches = 0

            for batch in dataloader:
                x_batch = batch[0]

                # 前向传播
                z, x_recon = self.autoencoder(x_batch)

                # 计算重构损失
                loss = criterion(x_recon, x_batch)

                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / n_batches
            self.pretrain_losses.append(avg_loss)

            # 更新学习率
            scheduler.step(avg_loss)

            # 保存最佳模型
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_state = {
                    k: v.cpu().clone() for k, v in self.autoencoder.state_dict().items()
                }

            if verbose and (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1:
                logger.info(
                    f"Epoch [{epoch + 1}/{epochs}] - "
                    f"Reconstruction Loss: {avg_loss:.6f}, "
                    f"Best Loss: {best_loss:.6f}"
                )

        # 加载最佳权重
        if best_state is not None:
            self.autoencoder.load_state_dict(best_state)

        logger.info(f"自编码器预训练完成，最终重构损失: {best_loss:.6f}")

        return self.autoencoder

    def initialize_cluster_centers(
        self,
        features: np.ndarray,
        n_clusters: int,
        method: str = 'kmeans'
    ) -> torch.Tensor:
        """
        初始化聚类中心

        Args:
            features: 输入特征
            n_clusters: 聚类数量
            method: 初始化方法 ('kmeans')

        Returns:
            聚类中心张量
        """
        if self.autoencoder is None:
            raise ValueError("请先预训练自编码器")

        logger.info(f"使用 {method} 初始化聚类中心...")

        # 获取嵌入表示
        self.autoencoder.eval()
        with torch.no_grad():
            X = torch.FloatTensor(features).to(self.device)
            z = self.autoencoder.encode(X).cpu().numpy()

        if method == 'kmeans':
            from sklearn.cluster import KMeans
            kmeans = KMeans(
                n_clusters=n_clusters,
                init='k-means++',
                n_init=10,
                random_state=self.random_state
            )
            kmeans.fit(z)
            centers = kmeans.cluster_centers_
        else:
            # 随机初始化
            indices = np.random.choice(z.shape[0], n_clusters, replace=False)
            centers = z[indices]

        logger.info(f"聚类中心初始化完成，形状: {centers.shape}")

        return torch.FloatTensor(centers).to(self.device)

    def finetune_dec(
        self,
        features: np.ndarray,
        n_clusters: int,
        epochs: int = 200,
        batch_size: int = 64,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        update_interval: int = 1,
        tol: float = 1e-3,
        gamma: float = 1.0,
        verbose: bool = True
    ) -> DEC:
        """
        微调DEC模型（联合优化）

        Args:
            features: 输入特征
            n_clusters: 聚类数量
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            weight_decay: 权重衰减
            update_interval: 更新目标分布的间隔（轮数）
            tol: 收敛阈值（标签变化率）
            gamma: 聚类损失权重
            verbose: 是否显示训练进度

        Returns:
            训练好的DEC模型
        """
        if self.autoencoder is None:
            raise ValueError("请先预训练自编码器")

        logger.info("=" * 60)
        logger.info("开始微调DEC模型（联合优化）")
        logger.info("=" * 60)
        logger.info(f"聚类数量: {n_clusters}")
        logger.info(f"训练轮数: {epochs}, 批次大小: {batch_size}")
        logger.info(f"聚类损失权重: {gamma}")

        self.n_clusters = n_clusters

        # 转换为PyTorch张量
        X = torch.FloatTensor(features).to(self.device)

        # 创建数据加载器
        dataset = TensorDataset(X)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False
        )

        # 创建DEC模型
        self.dec_model = DEC(
            autoencoder=self.autoencoder,
            n_clusters=n_clusters,
            alpha=1.0
        ).to(self.device)

        # 初始化聚类中心
        initial_centers = self.initialize_cluster_centers(features, n_clusters)
        self.dec_model.cluster_centers.data = initial_centers

        # 定义优化器
        optimizer = optim.Adam(
            self.dec_model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # 损失函数
        recon_criterion = nn.MSELoss()

        # 获取初始预测标签
        self.dec_model.eval()
        with torch.no_grad():
            _, _, q_initial = self.dec_model(X)
            previous_labels = torch.argmax(q_initial, dim=1).cpu().numpy()

        self.finetune_losses = []
        best_loss = float('inf')
        best_state = None

        # 训练循环
        for epoch in range(epochs):
            self.dec_model.train()
            epoch_recon_loss = 0.0
            epoch_cluster_loss = 0.0
            n_batches = 0

            # 每隔update_interval轮更新一次目标分布
            if epoch % update_interval == 0:
                self.dec_model.eval()
                with torch.no_grad():
                    _, _, q = self.dec_model(X)
                    p = self.dec_model.target_distribution(q)

                    # 检查收敛
                    current_labels = torch.argmax(q, dim=1).cpu().numpy()
                    label_change = np.sum(current_labels != previous_labels) / len(current_labels)
                    previous_labels = current_labels.copy()

                    if epoch > 0 and label_change < tol:
                        logger.info(
                            f"Early stopping at epoch {epoch + 1}, "
                            f"label change rate: {label_change:.6f} < {tol}"
                        )
                        break

            for batch in dataloader:
                x_batch = batch[0]

                # 前向传播
                z, x_recon, q_batch = self.dec_model(x_batch)

                # 获取对应批次的目标分布
                batch_indices = []
                for i in range(len(dataloader.dataset)):
                    if torch.allclose(dataloader.dataset[i][0], x_batch[0]):
                        batch_indices.append(i)
                        if len(batch_indices) == len(x_batch):
                            break

                if len(batch_indices) == len(x_batch):
                    p_batch = p[batch_indices]
                else:
                    # 如果找不到对应索引，重新计算目标分布
                    p_batch = self.dec_model.target_distribution(q_batch)

                # 计算损失
                # 1. 重构损失
                recon_loss = recon_criterion(x_recon, x_batch)

                # 2. 聚类损失（KL散度）
                # KL(P || Q) = sum(P * log(P/Q))
                kl_loss = torch.sum(
                    p_batch * (torch.log(p_batch + 1e-8) - torch.log(q_batch + 1e-8))
                ) / len(x_batch)

                # 总损失
                loss = recon_loss + gamma * kl_loss

                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_recon_loss += recon_loss.item()
                epoch_cluster_loss += kl_loss.item()
                n_batches += 1

            avg_recon_loss = epoch_recon_loss / n_batches
            avg_cluster_loss = epoch_cluster_loss / n_batches
            avg_total_loss = avg_recon_loss + gamma * avg_cluster_loss

            self.finetune_losses.append({
                'recon_loss': avg_recon_loss,
                'cluster_loss': avg_cluster_loss,
                'total_loss': avg_total_loss
            })

            # 保存最佳模型
            if avg_total_loss < best_loss:
                best_loss = avg_total_loss
                best_state = {
                    k: v.cpu().clone() for k, v in self.dec_model.state_dict().items()
                }

            if verbose and (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1:
                logger.info(
                    f"Epoch [{epoch + 1}/{epochs}] - "
                    f"Recon Loss: {avg_recon_loss:.6f}, "
                    f"Cluster Loss: {avg_cluster_loss:.6f}, "
                    f"Total Loss: {avg_total_loss:.6f}"
                )

        # 加载最佳权重
        if best_state is not None:
            self.dec_model.load_state_dict(best_state)

        logger.info(f"DEC微调完成，最佳总损失: {best_loss:.6f}")

        return self.dec_model

    def predict(
        self,
        features: np.ndarray,
        return_embeddings: bool = False
    ) -> np.ndarray:
        """
        预测聚类标签

        Args:
            features: 输入特征
            return_embeddings: 是否返回嵌入表示

        Returns:
            聚类标签，或（标签，嵌入表示）
        """
        if self.dec_model is None:
            raise ValueError("请先训练DEC模型")

        self.dec_model.eval()
        with torch.no_grad():
            X = torch.FloatTensor(features).to(self.device)
            z, _, q = self.dec_model(X)
            labels = torch.argmax(q, dim=1).cpu().numpy()

        if return_embeddings:
            return labels, z.cpu().numpy()
        return labels

    def get_cluster_centers(self) -> np.ndarray:
        """
        获取聚类中心

        Returns:
            聚类中心数组
        """
        if self.dec_model is None:
            raise ValueError("请先训练DEC模型")

        return self.dec_model.cluster_centers.data.cpu().numpy()

    def get_embedding(self, features: np.ndarray) -> np.ndarray:
        """
        获取嵌入表示

        Args:
            features: 输入特征

        Returns:
            嵌入表示数组
        """
        if self.autoencoder is None:
            raise ValueError("请先预训练自编码器")

        self.autoencoder.eval()
        with torch.no_grad():
            X = torch.FloatTensor(features).to(self.device)
            z = self.autoencoder.encode(X).cpu().numpy()

        return z

    def save_model(self, path: str):
        """
        保存模型

        Args:
            path: 保存路径
        """
        if self.dec_model is None:
            raise ValueError("没有可保存的DEC模型")

        # 确保目录存在
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # 保存模型状态
        torch.save({
            'autoencoder_state': self.autoencoder.state_dict() if self.autoencoder else None,
            'dec_state': self.dec_model.state_dict(),
            'n_clusters': self.n_clusters,
            'pretrain_losses': self.pretrain_losses,
            'finetune_losses': self.finetune_losses,
            'autoencoder_config': {
                'input_dim': self.autoencoder.input_dim,
                'latent_dim': self.autoencoder.latent_dim,
                'hidden_dims': self.autoencoder.hidden_dims,
            } if self.autoencoder else None,
            'random_state': self.random_state
        }, path)

        logger.info(f"模型已保存到: {path}")

    def load_model(self, path: str):
        """
        加载模型

        Args:
            path: 模型路径
        """
        checkpoint = torch.load(path, map_location=self.device)

        # 重建自编码器
        if checkpoint['autoencoder_config']:
            config = checkpoint['autoencoder_config']
            self.autoencoder = Autoencoder(
                input_dim=config['input_dim'],
                latent_dim=config['latent_dim'],
                hidden_dims=config['hidden_dims']
            ).to(self.device)

            if checkpoint['autoencoder_state']:
                self.autoencoder.load_state_dict(checkpoint['autoencoder_state'])

        # 重建DEC模型
        self.n_clusters = checkpoint['n_clusters']
        self.dec_model = DEC(
            autoencoder=self.autoencoder,
            n_clusters=self.n_clusters
        ).to(self.device)
        self.dec_model.load_state_dict(checkpoint['dec_state'])

        # 恢复训练记录
        self.pretrain_losses = checkpoint.get('pretrain_losses', [])
        self.finetune_losses = checkpoint.get('finetune_losses', [])

        logger.info(f"模型已从 {path} 加载")
