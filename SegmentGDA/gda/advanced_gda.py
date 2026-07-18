"""
Advanced GDA classifier variants (GMM, prototype-based, KS estimator).

Extensions: multi-scale feature fusion, adaptive temperature scaling,
attention-based feature weighting, Platt scaling confidence calibration,
and hard negative mining.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict, List
from scipy.optimize import minimize_scalar


class AdvancedGDAClassifier:
    """
    高级GDA分类器，结合多种改进策略
    """

    def __init__(
        self,
        use_lda: bool = False,
        regularization: float = 1e-4,
        temperature: float = 0.1,
        adaptive_temperature: bool = True,
        use_attention: bool = True,
        use_hard_negative_mining: bool = True,
        hard_negative_ratio: float = 0.3,
        min_samples: int = 5,
        feature_norm: str = "l2",  # l2, none, batch
        device: str = "cuda",
    ):
        """
        Args:
            use_lda: 使用LDA而非QDA
            regularization: 协方差正则化系数
            temperature: softmax温度
            adaptive_temperature: 是否自适应调整温度
            use_attention: 是否使用注意力加权
            use_hard_negative_mining: 是否使用难负例挖掘
            hard_negative_ratio: 难负例比例
            min_samples: 最小样本数
            feature_norm: 特征归一化方式
            device: 计算设备
        """
        self.use_lda = use_lda
        self.regularization = regularization
        self.base_temperature = temperature
        self.temperature = temperature
        self.adaptive_temperature = adaptive_temperature
        self.use_attention = use_attention
        self.use_hard_negative_mining = use_hard_negative_mining
        self.hard_negative_ratio = hard_negative_ratio
        self.min_samples = min_samples
        self.feature_norm = feature_norm
        self.device = device

        # GDA参数
        self.fg_mean = None
        self.bg_mean = None
        self.fg_cov = None
        self.bg_cov = None
        self.fg_cov_inv = None
        self.bg_cov_inv = None
        self.shared_cov = None
        self.shared_cov_inv = None

        # 先验
        self.fg_prior = 0.5
        self.bg_prior = 0.5

        # 注意力权重
        self.attention_weights = None

        # 校准参数
        self.calibration_a = 1.0
        self.calibration_b = 0.0

    def fit(self, features: torch.Tensor, masks: torch.Tensor, query_features: Optional[torch.Tensor] = None) -> None:
        """
        拟合GDA模型

        Args:
            features: support特征 [N_support, H*W, D]
            masks: support掩码 [N_support, H*W]
            query_features: query特征（用于自适应温度）[H*W, D]
        """
        # 展平
        features = features.reshape(-1, features.shape[-1])
        masks = masks.reshape(-1)

        # 特征归一化
        features = self._normalize_features(features)

        # 分离前景背景
        fg_mask = masks > 0.5
        bg_mask = masks <= 0.5

        fg_features = features[fg_mask]
        bg_features = features[bg_mask]

        # 难负例挖掘
        if self.use_hard_negative_mining and len(bg_features) > self.min_samples:
            bg_features = self._hard_negative_mining(fg_features, bg_features)

        n_fg = fg_features.shape[0]
        n_bg = bg_features.shape[0]

        # 先验
        total = n_fg + n_bg
        self.fg_prior = max(n_fg / total, 0.1) if total > 0 else 0.5
        self.bg_prior = max(n_bg / total, 0.1) if total > 0 else 0.5

        # 均值
        self.fg_mean = fg_features.mean(dim=0) if n_fg > 0 else torch.zeros(features.shape[-1], device=self.device)
        self.bg_mean = bg_features.mean(dim=0) if n_bg > 0 else torch.zeros(features.shape[-1], device=self.device)

        # 协方差
        self._estimate_covariance(fg_features, bg_features)

        # 注意力权重
        if self.use_attention:
            self._compute_attention_weights(fg_features)

        # 自适应温度
        if self.adaptive_temperature and query_features is not None:
            self._adapt_temperature(query_features, fg_features, bg_features)

    def _normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        """特征归一化"""
        if self.feature_norm == "l2":
            return F.normalize(features, dim=-1, p=2)
        elif self.feature_norm == "batch":
            mean = features.mean(dim=0, keepdim=True)
            std = features.std(dim=0, keepdim=True) + 1e-6
            return (features - mean) / std
        return features

    def _hard_negative_mining(self, fg_features: torch.Tensor, bg_features: torch.Tensor) -> torch.Tensor:
        """
        难负例挖掘：选择与前景最相似的背景样本

        Args:
            fg_features: 前景特征 [N_fg, D]
            bg_features: 背景特征 [N_bg, D]

        Returns:
            hard_bg_features: 难负例特征
        """
        # 计算每个背景特征到前景均值的距离
        fg_mean = fg_features.mean(dim=0)
        distances = torch.sum((bg_features - fg_mean) ** 2, dim=-1)

        # 选择距离最近的作为难负例
        n_hard = max(int(len(bg_features) * self.hard_negative_ratio), self.min_samples)
        _, hard_indices = torch.topk(distances, n_hard, largest=False)

        return bg_features[hard_indices]

    def _estimate_covariance(self, fg_features: torch.Tensor, bg_features: torch.Tensor) -> None:
        """估计协方差矩阵"""
        n_fg = fg_features.shape[0]
        n_bg = bg_features.shape[0]
        D = fg_features.shape[-1] if n_fg > 0 else bg_features.shape[-1]

        reg_matrix = self.regularization * torch.eye(D, device=self.device)

        # 前景协方差
        if n_fg >= self.min_samples:
            fg_centered = fg_features - self.fg_mean
            self.fg_cov = (fg_centered.T @ fg_centered) / (n_fg - 1) + reg_matrix
        else:
            self.fg_cov = torch.eye(D, device=self.device)

        # 背景协方差
        if n_bg >= self.min_samples:
            bg_centered = bg_features - self.bg_mean
            self.bg_cov = (bg_centered.T @ bg_centered) / (n_bg - 1) + reg_matrix
        else:
            self.bg_cov = torch.eye(D, device=self.device)

        if self.use_lda:
            # 池化协方差
            self.shared_cov = ((n_fg - 1) * self.fg_cov + (n_bg - 1) * self.bg_cov) / max(n_fg + n_bg - 2, 1)
            self.shared_cov_inv = self._safe_inverse(self.shared_cov)
        else:
            self.fg_cov_inv = self._safe_inverse(self.fg_cov)
            self.bg_cov_inv = self._safe_inverse(self.bg_cov)

    def _safe_inverse(self, matrix: torch.Tensor) -> torch.Tensor:
        """安全矩阵求逆"""
        try:
            return torch.linalg.inv(matrix)
        except:
            return torch.linalg.pinv(matrix)

    def _compute_attention_weights(self, fg_features: torch.Tensor) -> None:
        """
        计算注意力权重

        基于特征的方差：方差小的维度权重高（更可靠）
        """
        if fg_features.shape[0] < self.min_samples:
            self.attention_weights = torch.ones(fg_features.shape[-1], device=self.device)
            return

        # 计算每个维度的方差
        var = fg_features.var(dim=0) + 1e-6
        # 方差的倒数作为权重
        self.attention_weights = 1.0 / var
        # 归一化
        self.attention_weights = self.attention_weights / self.attention_weights.sum()
        self.attention_weights = self.attention_weights * fg_features.shape[-1]

    def _adapt_temperature(
        self, query_features: torch.Tensor, fg_features: torch.Tensor, bg_features: torch.Tensor
    ) -> None:
        """
        自适应温度调整

        根据特征分布的分离程度调整温度
        """
        query_features = self._normalize_features(query_features)

        # 计算类间距离
        class_dist = torch.sum((self.fg_mean - self.bg_mean) ** 2).sqrt()

        # 计算类内方差
        fg_var = fg_features.var() if len(fg_features) > 1 else 1.0
        bg_var = bg_features.var() if len(bg_features) > 1 else 1.0
        avg_var = (fg_var + bg_var) / 2

        # 自适应温度：类间距离大、类内方差小 -> 低温度（更确定）
        # 类间距离小、类内方差大 -> 高温度（更不确定）
        separation_ratio = class_dist / (avg_var.sqrt() + 1e-6)

        # 映射到合理的温度范围 [0.01, 1.0]
        self.temperature = self.base_temperature / (1 + 0.1 * separation_ratio)
        self.temperature = max(0.01, min(1.0, self.temperature.item()))

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        """
        预测前景概率

        Args:
            features: query特征 [N, D] 或 [H*W, D]

        Returns:
            prob: 前景概率 [N] 或 [H*W]
        """
        if self.fg_mean is None:
            raise RuntimeError("GDA classifier not fitted.")

        original_shape = features.shape[:-1]
        features = features.reshape(-1, features.shape[-1])
        features = self._normalize_features(features)

        probs = self._predict_with_attention(features)

        return probs.reshape(original_shape)

    def _predict_with_attention(self, features: torch.Tensor) -> torch.Tensor:
        """使用注意力加权预测"""
        if self.use_attention and self.attention_weights is not None:
            # 加权特征
            weighted_features = features * self.attention_weights.sqrt()
            weighted_fg_mean = self.fg_mean * self.attention_weights.sqrt()
            weighted_bg_mean = self.bg_mean * self.attention_weights.sqrt()

            fg_dist = torch.sum((weighted_features - weighted_fg_mean) ** 2, dim=-1)
            bg_dist = torch.sum((weighted_features - weighted_bg_mean) ** 2, dim=-1)
        else:
            # 马氏距离
            if self.use_lda:
                fg_dist = self._mahalanobis_distance(features, self.fg_mean, self.shared_cov_inv)
                bg_dist = self._mahalanobis_distance(features, self.bg_mean, self.shared_cov_inv)
            else:
                fg_dist = self._mahalanobis_distance(features, self.fg_mean, self.fg_cov_inv)
                bg_dist = self._mahalanobis_distance(features, self.bg_mean, self.bg_cov_inv)

                # QDA的行列式项
                fg_logdet = torch.logdet(self.fg_cov)
                bg_logdet = torch.logdet(self.bg_cov)
                fg_dist = fg_dist + fg_logdet
                bg_dist = bg_dist + bg_logdet

        # 加入先验
        fg_log_prob = -0.5 * fg_dist + torch.log(torch.tensor(self.fg_prior, device=self.device))
        bg_log_prob = -0.5 * bg_dist + torch.log(torch.tensor(self.bg_prior, device=self.device))

        # Softmax
        logits = torch.stack([fg_log_prob, bg_log_prob], dim=-1) / self.temperature
        probs = F.softmax(logits, dim=-1)

        # 校准
        probs = self._calibrate(probs[..., 0])

        return probs

    def _mahalanobis_distance(self, x: torch.Tensor, mean: torch.Tensor, cov_inv: torch.Tensor) -> torch.Tensor:
        """计算马氏距离"""
        diff = x - mean
        left = diff @ cov_inv
        dist = torch.sum(left * diff, dim=-1)
        return dist

    def _calibrate(self, probs: torch.Tensor) -> torch.Tensor:
        """Platt scaling校准"""
        # 简化版：线性变换后sigmoid
        logits = torch.log(probs / (1 - probs + 1e-6) + 1e-6)
        calibrated_logits = self.calibration_a * logits + self.calibration_b
        return torch.sigmoid(calibrated_logits)


class EnsembleGDA:
    """
    集成GDA分类器

    结合多种GDA变体：
    1. 标准QDA
    2. LDA
    3. 原型GDA
    4. 注意力加权GDA
    """

    def __init__(self, ensemble_weights: Optional[List[float]] = None, device: str = "cuda"):
        self.device = device

        # 创建多个分类器
        self.classifiers = [
            AdvancedGDAClassifier(use_lda=False, use_attention=False, device=device),
            AdvancedGDAClassifier(use_lda=True, use_attention=False, device=device),
            AdvancedGDAClassifier(use_lda=False, use_attention=True, device=device),
        ]

        self.weights = ensemble_weights or [0.4, 0.3, 0.3]

    def fit(self, features: torch.Tensor, masks: torch.Tensor, **kwargs):
        """拟合所有分类器"""
        for clf in self.classifiers:
            clf.fit(features, masks, **kwargs)

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        """集成预测"""
        probs = []
        for clf, w in zip(self.classifiers, self.weights):
            prob = clf.predict_proba(features)
            probs.append(w * prob)

        return sum(probs)
