"""
Gaussian Discriminant Analysis (GDA) Classifier for Few-Shot Segmentation

Models foreground and background features as class-conditional multivariate
Gaussians. Estimates distribution parameters (mean, covariance) from support
samples and applies Bayesian decision rules for per-patch classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict


class GDAClassifier:
    """
    高斯判别分析分类器，用于少样本分割的像素级分类

    支持两种GDA变体：
    1. QDA (Quadratic Discriminant Analysis): 每类使用独立的协方差矩阵
    2. LDA (Linear Discriminant Analysis): 所有类共享协方差矩阵

    核心思想：
    - 从support图像的mask区域提取前景特征
    - 从support图像的非mask区域提取背景特征
    - 使用MLE估计两类高斯分布参数
    - 对query图像的每个patch特征计算属于前景的后验概率
    """

    def __init__(
        self,
        use_lda: bool = False,
        regularization: float = 1e-4,
        use_mahalanobis: bool = True,
        temperature: float = 1.0,
        min_samples: int = 5,
        use_ks_estimator: bool = False,
        use_diagonal_cov: bool = False,
        fg_only: bool = False,
        device: str = "cuda",
    ):
        """
        Args:
            use_lda: 是否使用LDA（共享协方差），否则使用QDA
            regularization: 协方差矩阵正则化系数，防止奇异
            use_mahalanobis: 是否使用马氏距离，否则使用欧氏距离
            temperature: softmax温度系数，控制概率的尖锐程度
            min_samples: 最小样本数量，低于此值使用简化估计
            use_ks_estimator: 是否使用 ICLR24 KS 估计器 (trace 正则化)
            use_diagonal_cov: 是否只使用对角协方差（忽略特征间相关性）
            fg_only: 是否仅使用前景建模
            device: 计算设备
        """
        self.use_lda = use_lda
        self.regularization = regularization
        self.use_mahalanobis = use_mahalanobis
        self.temperature = temperature
        self.min_samples = min_samples
        self.use_ks_estimator = use_ks_estimator
        self.use_diagonal_cov = use_diagonal_cov
        self.fg_only = fg_only
        self.device = device

        # 存储估计的参数
        self.fg_mean = None  # 前景均值 [D]
        self.bg_mean = None  # 背景均值 [D]
        self.fg_cov = None  # 前景协方差 [D, D]
        self.bg_cov = None  # 背景协方差 [D, D]
        self.shared_cov = None  # 共享协方差 (LDA)
        self.fg_cov_inv = None  # 前景协方差逆
        self.bg_cov_inv = None  # 背景协方差逆
        self.shared_cov_inv = None

        # 先验概率
        self.fg_prior = 0.5
        self.bg_prior = 0.5

    def fit(self, features: torch.Tensor, masks: torch.Tensor, estimate_priors: bool = True) -> None:
        """
        从support样本拟合GDA参数

        Args:
            features: support特征 [N_support, H*W, D]
            masks: support掩码 [N_support, H*W]，值为0或1
            estimate_priors: 是否根据样本数估计先验概率
        """
        # 展平处理
        features = features.reshape(-1, features.shape[-1])  # [N_total, D]
        masks = masks.reshape(-1)  # [N_total]

        # 分离前景和背景特征
        fg_mask = masks > 0.5
        bg_mask = masks <= 0.5

        fg_features = features[fg_mask]  # [N_fg, D]
        bg_features = features[bg_mask]  # [N_bg, D]

        n_fg = fg_features.shape[0]
        n_bg = bg_features.shape[0]

        # 估计先验概率
        if estimate_priors:
            total = n_fg + n_bg
            self.fg_prior = n_fg / total if total > 0 else 0.5
            self.bg_prior = n_bg / total if total > 0 else 0.5

        # 估计均值
        self.fg_mean = fg_features.mean(dim=0) if n_fg > 0 else torch.zeros(features.shape[-1], device=self.device)
        self.bg_mean = bg_features.mean(dim=0) if n_bg > 0 else torch.zeros(features.shape[-1], device=self.device)

        # 估计协方差
        if self.use_mahalanobis:
            self._estimate_covariance(fg_features, bg_features)

    def _estimate_covariance(self, fg_features: torch.Tensor, bg_features: torch.Tensor) -> None:
        """估计协方差矩阵"""
        n_fg = fg_features.shape[0]
        n_bg = bg_features.shape[0]
        D = fg_features.shape[-1] if n_fg > 0 else bg_features.shape[-1]

        # 初始化为单位矩阵（正则化）
        reg_matrix = self.regularization * torch.eye(D, device=self.device)

        if n_fg >= self.min_samples:
            fg_centered = fg_features - self.fg_mean
            if self.use_diagonal_cov:
                # 对角协方差：只保留方差，忽略特征间相关性
                fg_var = (fg_centered**2).mean(dim=0) + self.regularization
                self.fg_cov = torch.diag(fg_var)
            else:
                self.fg_cov = (fg_centered.T @ fg_centered) / (n_fg - 1) + reg_matrix
        else:
            # 样本太少，使用单位协方差
            self.fg_cov = torch.eye(D, device=self.device)

        if n_bg >= self.min_samples and not self.fg_only:
            bg_centered = bg_features - self.bg_mean
            if self.use_diagonal_cov:
                # 对角协方差
                bg_var = (bg_centered**2).mean(dim=0) + self.regularization
                self.bg_cov = torch.diag(bg_var)
            else:
                self.bg_cov = (bg_centered.T @ bg_centered) / (n_bg - 1) + reg_matrix
        else:
            self.bg_cov = torch.eye(D, device=self.device)

        if self.use_lda:
            # LDA: 计算池化协方差
            if n_fg >= self.min_samples and n_bg >= self.min_samples:
                self.shared_cov = ((n_fg - 1) * self.fg_cov + (n_bg - 1) * self.bg_cov) / (n_fg + n_bg - 2)
            else:
                self.shared_cov = (self.fg_cov + self.bg_cov) / 2

            if self.use_ks_estimator:
                # ICLR24 KS 估计器: cov_inv = D * pinv((n-1)*Σ + trace(Σ)*I)
                n_total = n_fg + n_bg
                trace_reg = self.shared_cov.trace() * torch.eye(D, device=self.device)
                self.shared_cov_inv = D * torch.linalg.pinv((n_total - 1) * self.shared_cov + trace_reg)
            else:
                self.shared_cov_inv = self._safe_inverse(self.shared_cov)
        else:
            # QDA: 独立协方差
            if self.use_ks_estimator:
                # 对前景和背景分别应用 KS 估计器
                fg_trace_reg = self.fg_cov.trace() * torch.eye(D, device=self.device)
                bg_trace_reg = self.bg_cov.trace() * torch.eye(D, device=self.device)
                self.fg_cov_inv = D * torch.linalg.pinv((n_fg - 1) * self.fg_cov + fg_trace_reg)
                self.bg_cov_inv = D * torch.linalg.pinv((n_bg - 1) * self.bg_cov + bg_trace_reg)
            else:
                self.fg_cov_inv = self._safe_inverse(self.fg_cov)
                self.bg_cov_inv = self._safe_inverse(self.bg_cov)

    def _safe_inverse(self, matrix: torch.Tensor) -> torch.Tensor:
        """安全的矩阵求逆，使用SVD处理奇异情况"""
        try:
            return torch.linalg.inv(matrix)
        except:
            # 使用伪逆
            return torch.linalg.pinv(matrix)

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        """
        预测每个特征属于前景的概率

        Args:
            features: query特征 [N, D] 或 [H*W, D]
            is_pointwise: 是否使用点对点余弦相似度进行预测 (变体A)
            support_fg_features: 用于点对点计算的前景特征

        Returns:
            prob: 前景概率 [N] 或 [H*W]
        """
        if self.fg_mean is None:
            raise RuntimeError("GDA classifier not fitted. Call fit() first.")

        original_shape = features.shape[:-1]
        features = features.reshape(-1, features.shape[-1])

        if self.use_mahalanobis:
            probs = self._predict_mahalanobis(features)
        else:
            probs = self._predict_euclidean(features)

        return probs.reshape(original_shape)

    def _predict_euclidean(self, features: torch.Tensor) -> torch.Tensor:
        """使用欧氏距离预测"""
        # 计算到两个类均值的欧氏距离
        fg_dist = torch.sum((features - self.fg_mean) ** 2, dim=-1)
        
        if self.fg_only:
            # 仅建模前景，距离越小越有可能是前景
            # 转化为概率 [0, 1]，使用指数函数或者直接转换
            prob = torch.exp(-fg_dist / self.temperature)
            return torch.clamp(prob, 0, 1)

        bg_dist = torch.sum((features - self.bg_mean) ** 2, dim=-1)

        # 转换为概率（负距离 -> softmax）
        logits = torch.stack([-fg_dist, -bg_dist], dim=-1) / self.temperature
        probs = F.softmax(logits, dim=-1)

        return probs[..., 0]  # 返回前景概率

    def _predict_mahalanobis(self, features: torch.Tensor) -> torch.Tensor:
        """使用马氏距离和完整的GDA决策规则预测"""
        if self.use_lda:
            # LDA决策规则
            fg_dist = self._mahalanobis_distance(features, self.fg_mean, self.shared_cov_inv)
            if not self.fg_only:
                bg_dist = self._mahalanobis_distance(features, self.bg_mean, self.shared_cov_inv)
        else:
            # QDA决策规则
            fg_dist = self._mahalanobis_distance(features, self.fg_mean, self.fg_cov_inv)
            fg_logdet = torch.logdet(self.fg_cov)
            fg_dist = fg_dist + fg_logdet
            
            if not self.fg_only:
                bg_dist = self._mahalanobis_distance(features, self.bg_mean, self.bg_cov_inv)
                bg_logdet = torch.logdet(self.bg_cov)
                bg_dist = bg_dist + bg_logdet

        if self.fg_only:
            # 仅依靠前景决定，使用基于距离的阈值函数转换
            prob = torch.exp(-fg_dist / self.temperature)
            prob = (prob - prob.min()) / (prob.max() - prob.min() + 1e-6)
            return prob

        # 加入先验概率
        fg_log_prob = -0.5 * fg_dist + torch.log(torch.tensor(self.fg_prior, device=self.device))
        bg_log_prob = -0.5 * bg_dist + torch.log(torch.tensor(self.bg_prior, device=self.device))

        # Softmax转换为概率
        logits = torch.stack([fg_log_prob, bg_log_prob], dim=-1) / self.temperature
        probs = F.softmax(logits, dim=-1)

        return probs[..., 0]

    def _mahalanobis_distance(self, x: torch.Tensor, mean: torch.Tensor, cov_inv: torch.Tensor) -> torch.Tensor:
        """
        计算马氏距离的平方
        d^2 = (x - μ)^T Σ^(-1) (x - μ)
        """
        diff = x - mean  # [N, D]
        # (N, D) @ (D, D) -> (N, D)
        # 对每个样本: diff @ cov_inv @ diff.T
        left = diff @ cov_inv  # [N, D]
        dist = torch.sum(left * diff, dim=-1)  # [N]
        return dist

    def get_decision_boundary_params(self) -> Dict:
        """获取决策边界参数，用于可视化或调试"""
        return {
            "fg_mean": self.fg_mean.cpu().numpy() if self.fg_mean is not None else None,
            "bg_mean": self.bg_mean.cpu().numpy() if self.bg_mean is not None else None,
            "fg_cov": self.fg_cov.cpu().numpy() if self.fg_cov is not None else None,
            "bg_cov": self.bg_cov.cpu().numpy() if self.bg_cov is not None else None,
            "fg_prior": self.fg_prior,
            "bg_prior": self.bg_prior,
        }


class PrototypicalGDA(GDAClassifier):
    """
    原型增强的GDA分类器

    结合原型学习和GDA：
    1. 使用K-means或加权平均计算多个前景/背景原型
    2. 对每个原型单独估计高斯分布
    3. 使用混合高斯模型进行最终预测
    """

    def __init__(self, num_prototypes: int = 3, prototype_method: str = "kmeans", **kwargs):
        super().__init__(**kwargs)
        self.num_prototypes = num_prototypes
        self.prototype_method = prototype_method

        # 前景参数
        self.fg_prototypes = None
        self.fg_covs = None
        self.fg_covs_inv = None
        self.fg_weights = None

        # 背景参数
        self.bg_prototypes = None
        self.bg_covs = None
        self.bg_covs_inv = None
        self.bg_weights = None

    def fit(self, features: torch.Tensor, masks: torch.Tensor, estimate_priors: bool = True) -> None:
        """扩展fit方法，支持多原型"""
        features_flat = features.reshape(-1, features.shape[-1])
        masks_flat = masks.reshape(-1)

        fg_mask = masks_flat > 0.5
        bg_mask = masks_flat <= 0.5

        fg_features = features_flat[fg_mask]
        bg_features = features_flat[bg_mask]

        n_fg = fg_features.shape[0]
        n_bg = bg_features.shape[0]

        # 估计先验
        if estimate_priors:
            total = n_fg + n_bg
            self.fg_prior = n_fg / total if total > 0 else 0.5
            self.bg_prior = n_bg / total if total > 0 else 0.5

        # 拟合前景GMM
        self.fg_prototypes, self.fg_covs, self.fg_covs_inv, self.fg_weights = self._fit_gmm(
            fg_features, self.num_prototypes
        )

        # 拟合背景GMM (背景通常更复杂，使用相同数量的原型)
        self.bg_prototypes, self.bg_covs, self.bg_covs_inv, self.bg_weights = self._fit_gmm(
            bg_features, self.num_prototypes
        )

        # 如果启用LDA，计算共享协方差
        if self.use_lda:
            # 收集所有协方差矩阵
            all_covs = self.fg_covs + self.bg_covs
            if len(all_covs) > 0:
                # 平均所有协方差
                shared_cov = torch.mean(torch.stack(all_covs), dim=0)

                # 使用 KS 估计器计算共享协方差逆
                if self.use_ks_estimator:
                    D = shared_cov.shape[0]
                    n_total = len(self.fg_prototypes) + len(self.bg_prototypes)
                    trace_reg = shared_cov.trace() * torch.eye(D, device=self.device)
                    shared_cov_inv = D * torch.linalg.pinv((n_total - 1) * shared_cov + trace_reg)
                else:
                    shared_cov_inv = self._safe_inverse(shared_cov)

                # 替换为共享协方差
                self.fg_covs = [shared_cov] * len(self.fg_covs)
                self.fg_covs_inv = [shared_cov_inv] * len(self.fg_covs_inv)
                self.bg_covs = [shared_cov] * len(self.bg_covs)
                self.bg_covs_inv = [shared_cov_inv] * len(self.bg_covs_inv)

        # 兼容性：设置fg_mean/bg_mean为第一个原型
        self.fg_mean = self.fg_prototypes[0]
        self.bg_mean = self.bg_prototypes[0]

    def _fit_gmm(self, features: torch.Tensor, n_prototypes: int):
        """拟合高斯混合模型"""
        n_samples = features.shape[0]
        D = features.shape[-1]

        # 如果样本太少，退化为单高斯
        if n_samples < n_prototypes * self.min_samples:
            mean = features.mean(dim=0) if n_samples > 0 else torch.zeros(D, device=self.device)
            if n_samples >= self.min_samples:
                centered = features - mean
                reg_matrix = self.regularization * torch.eye(D, device=self.device)
                if self.use_diagonal_cov:
                    var = (centered**2).mean(dim=0) + self.regularization
                    cov = torch.diag(var)
                else:
                    cov = (centered.T @ centered) / (n_samples - 1) + reg_matrix

                if self.use_ks_estimator:
                    trace_reg = cov.trace() * torch.eye(D, device=self.device)
                    cov_inv = D * torch.linalg.pinv((n_samples - 1) * cov + trace_reg)
                else:
                    cov_inv = self._safe_inverse(cov)
            else:
                cov = torch.eye(D, device=self.device)
                cov_inv = self._safe_inverse(cov)

            return [mean], [cov], [cov_inv], [1.0]

        # 使用K-Means聚类
        from sklearn.cluster import KMeans

        features_np = features.cpu().numpy()

        # 尝试聚类，如果失败（例如样本太少或重复），减少簇数量
        try:
            kmeans = KMeans(n_clusters=n_prototypes, random_state=0, n_init=10)
            labels = kmeans.fit_predict(features_np)
        except:
            # 回退到单高斯
            return self._fit_gmm(features, 1)

        prototypes = []
        covs = []
        covs_inv = []
        weights = []

        reg_matrix = self.regularization * torch.eye(D, device=self.device)

        for k in range(n_prototypes):
            cluster_mask = labels == k
            cluster_features = features[cluster_mask]
            n_cluster = cluster_features.shape[0]

            if n_cluster == 0:
                continue

            # 原型（均值）
            prototype = cluster_features.mean(dim=0)
            prototypes.append(prototype)

            # 权重（样本比例）
            weight = n_cluster / len(labels)
            weights.append(weight)

            # 协方差
            if n_cluster >= self.min_samples:
                centered = cluster_features - prototype
                if self.use_diagonal_cov:
                    # 对角协方差
                    var = (centered**2).mean(dim=0) + self.regularization
                    cov = torch.diag(var)
                else:
                    cov = (centered.T @ centered) / (n_cluster - 1) + reg_matrix

                # KS 估计器
                if self.use_ks_estimator:
                    trace_reg = cov.trace() * torch.eye(D, device=self.device)
                    cov_inv = D * torch.linalg.pinv((n_cluster - 1) * cov + trace_reg)
                else:
                    cov_inv = self._safe_inverse(cov)
            else:
                cov = torch.eye(D, device=self.device)
                cov_inv = self._safe_inverse(cov)
            covs.append(cov)
            covs_inv.append(cov_inv)

        return prototypes, covs, covs_inv, weights

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        """使用混合高斯模型预测"""
        original_shape = features.shape[:-1]
        features = features.reshape(-1, features.shape[-1])

        # 计算前景对数概率 log P(x|FG)
        fg_log_probs = []
        for k in range(len(self.fg_prototypes)):
            dist = self._mahalanobis_distance(features, self.fg_prototypes[k], self.fg_covs_inv[k])
            logdet = torch.logdet(self.fg_covs[k])
            log_prob = -0.5 * (dist + logdet)
            log_prob = log_prob + torch.log(torch.tensor(self.fg_weights[k], device=self.device))
            fg_log_probs.append(log_prob)

        # logsumexp聚合: log(sum(w_k * N(x|mu_k, Sigma_k)))
        fg_log_likelihood = torch.logsumexp(torch.stack(fg_log_probs, dim=0), dim=0)
        fg_log_posterior = fg_log_likelihood + torch.log(torch.tensor(self.fg_prior, device=self.device))

        # 计算背景对数概率 log P(x|BG)
        bg_log_probs = []
        for k in range(len(self.bg_prototypes)):
            dist = self._mahalanobis_distance(features, self.bg_prototypes[k], self.bg_covs_inv[k])
            logdet = torch.logdet(self.bg_covs[k])
            log_prob = -0.5 * (dist + logdet)
            log_prob = log_prob + torch.log(torch.tensor(self.bg_weights[k], device=self.device))
            bg_log_probs.append(log_prob)

        bg_log_likelihood = torch.logsumexp(torch.stack(bg_log_probs, dim=0), dim=0)
        bg_log_posterior = bg_log_likelihood + torch.log(torch.tensor(self.bg_prior, device=self.device))

        # Softmax
        logits = torch.stack([fg_log_posterior, bg_log_posterior], dim=-1) / self.temperature
        probs = F.softmax(logits, dim=-1)

        return probs[..., 0].reshape(original_shape)

    def predict_logits(self, features: torch.Tensor) -> torch.Tensor:
        """返回前景相对于背景的Logits (log P(FG|x) - log P(BG|x))"""
        original_shape = features.shape[:-1]
        features = features.reshape(-1, features.shape[-1])

        # 计算前景对数概率 log P(x|FG)
        fg_log_probs = []
        for k in range(len(self.fg_prototypes)):
            dist = self._mahalanobis_distance(features, self.fg_prototypes[k], self.fg_covs_inv[k])
            logdet = torch.logdet(self.fg_covs[k])
            log_prob = -0.5 * (dist + logdet)
            log_prob = log_prob + torch.log(torch.tensor(self.fg_weights[k], device=self.device))
            fg_log_probs.append(log_prob)

        fg_log_likelihood = torch.logsumexp(torch.stack(fg_log_probs, dim=0), dim=0)
        fg_log_posterior = fg_log_likelihood + torch.log(torch.tensor(self.fg_prior, device=self.device))

        # 计算背景对数概率 log P(x|BG)
        bg_log_probs = []
        for k in range(len(self.bg_prototypes)):
            dist = self._mahalanobis_distance(features, self.bg_prototypes[k], self.bg_covs_inv[k])
            logdet = torch.logdet(self.bg_covs[k])
            log_prob = -0.5 * (dist + logdet)
            log_prob = log_prob + torch.log(torch.tensor(self.bg_weights[k], device=self.device))
            bg_log_probs.append(log_prob)

        bg_log_likelihood = torch.logsumexp(torch.stack(bg_log_probs, dim=0), dim=0)
        bg_log_posterior = bg_log_likelihood + torch.log(torch.tensor(self.bg_prior, device=self.device))

        # Logits = (FG - BG) / T
        logits = (fg_log_posterior - bg_log_posterior) / self.temperature

        return logits.reshape(original_shape)
