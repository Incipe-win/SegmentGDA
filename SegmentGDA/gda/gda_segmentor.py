"""
    GDA Segmentor: Few-shot segmentation via Gaussian Discriminant Analysis.
    Integrates frozen foundation encoder features with SAM for mask decoding.
    Implements K-means++ prompt sampling, multi-mask fusion, and iterative refinement.

Integrates frozen DINOv2/DINOv3 encoder features with SAM/SAM2 for mask
decoding. Adopts K-means++ clustering and multi-mask fusion from Matcher.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
import cv2
from sklearn.cluster import KMeans

from .gda_classifier import GDAClassifier, PrototypicalGDA
from .pamr import PAMR  # NACLIP 的 Pixel-Adaptive Mask Refinement


class GDASegmentor:
    """
    GDA-based few-shot segmentor.

    Pipeline:
    1. 1. Extract patch features from support and query images
    2. 2. Fit GDA classifier on support foreground/background features
    3. 3. Generate dense posterior probability map for the query
    4. 4. Convert posterior map to spatially diverse point prompts
    5. 5. Feed prompts into SAM for final mask decoding.
    """

    def __init__(
        self,
        dinov3_encoder,
        sam2_predictor,
        input_size: int = 1024,
        encoder_size: Optional[int] = None,
        gda_config: Optional[Dict] = None,
        sam_config: Optional[Dict] = None,
        device: str = "cuda",
        dinov3_processor=None,
        use_dinov2: bool = False,
        use_sam: bool = False,
    ):
        """
        Args:
            dinov3_encoder: dinov3特征提取器 (HuggingFace Transformers model)
            sam2_predictor: SAM2 图像预测器
            input_size: SAM输入图像大小 (默认1024)
            encoder_size: 编码器输入图像大小 (默认None，自动选择: DINOv2=518, DINOv3=input_size)
            gda_config: GDA分类器配置
            sam_config: SAM相关配置
            device: 计算设备
            dinov3_processor: DINOv3图像处理器 (HuggingFace)
            use_dinov2: Use DINOv2 encoder (paper method)
            use_sam: Use SAM decoder (paper method)
        """
        self.encoder = dinov3_encoder
        self.sam_predictor = sam2_predictor
        self.dinov3_processor = dinov3_processor
        self.device = device
        self.use_dinov2 = use_dinov2
        self.use_sam = use_sam

        if not isinstance(input_size, tuple):
            input_size = (input_size, input_size)
        self.input_size = input_size

        # 编码器输入尺寸 (GF-SAM策略: 为编码器选择最佳尺寸)
        if encoder_size is None:
            # 自动选择: DINOv2用518 (518÷14=37完美整除), DINOv3用input_size
            encoder_size = 518 if use_dinov2 else input_size[0]

        if not isinstance(encoder_size, tuple):
            encoder_size = (encoder_size, encoder_size)
        self.encoder_size = encoder_size

        # 模型配置 (根据使用的模型类型)
        if use_dinov2:
            # DINOv2 配置 (patch_size=14, no register tokens)
            self.patch_size = 14
            self.num_register_tokens = 0
            self.num_prefix_tokens = 1  # 只有CLS token
            self.feat_size = self.encoder_size[0] // self.patch_size
        else:
            # DINOv3 配置 (HuggingFace Transformers)
            # patch_size=16, num_register_tokens=4
            self.patch_size = self.encoder.config.patch_size
            self.num_register_tokens = self.encoder.config.num_register_tokens
            self.num_prefix_tokens = 1 + self.num_register_tokens  # CLS + registers
            self.feat_size = self.encoder_size[0] // self.patch_size

        # GDA配置
        default_gda_config = {
            "use_lda": False,
            "regularization": 1e-4,
            "use_mahalanobis": True,
            "temperature": 0.15,  # 超参数搜索最优值
            "use_prototypes": False,
            "num_prototypes": 3,
            # Matcher-inspired: K-means++ 聚类配置
            "use_kmeans_clustering": True,
            "num_cluster_centers": 8,
            # Matcher-inspired: 背景点采样配置 (实验表明会降低性能，默认关闭)
            "use_background_points": False,
            "num_bg_centers": 3,
            # Matcher-inspired: 多Mask融合配置
            "use_multi_mask_fusion": True,
            "num_fusion_masks": 5,
            # Matcher-inspired: RobustPromptSampler配置
            "use_robust_sampling": True,
            "sample_range": (4, 6),  # 每次采样4-6个点
            "max_sample_iterations": 30,  # 最多30次采样
            # Test-Time Augmentation (TTA) 配置
            "use_tta": False,
            "tta_flip": True,
            "tta_scales": [1.0],
            # GF-SAM inspired: 正负相似度融合
            "use_pos_neg_fusion": True,
            # === Variant / ablation config ===
            "pca_dim": 0,          # 如果 > 0，在进行GDA前应用PCA降维
            "use_pointwise": False,# 如果 True，退化为平均余弦相似度匹配（Baseline）
            "fg_only": False,      # 如果 True，仅建模前景分布
            "no_sam": False,       # 如果 True，直接输出GDA概率图作为最终分割结果
            # === PAMR (Pixel-Adaptive Mask Refinement) 配置 ===
            "use_pamr": True,  # 启用 PAMR 后处理
            "pamr_steps": 10,  # PAMR 迭代次数
            "pamr_stride": (8, 16),  # PAMR 膨胀步长
        }
        self.gda_config = {**default_gda_config, **(gda_config or {})}

        # SAM配置
        default_sam_config = {
            "num_points": 10,
            "point_threshold": 0.7,
            "multimask_output": True,
            "use_box_prompt": True,
            "num_merging_masks": 5,
        }
        self.sam_config = {**default_sam_config, **(sam_config or {})}

        # 图像预处理
        self._setup_transforms()

        # 状态变量
        self.ref_imgs = None
        self.ref_masks = None
        self.tar_img = None
        self.tar_img_np = None
        self.gda_classifier = None
        self.pca_model = None  # 用于保存PCA模型

        # PAMR 模块初始化
        if self.gda_config.get("use_pamr", True):
            pamr_steps = self.gda_config.get("pamr_steps", 10)
            pamr_stride = self.gda_config.get("pamr_stride", (8, 16))
            try:
                self.pamr = PAMR(num_iter=pamr_steps, dilations=list(pamr_stride)).to(device)
                print(f"[GDASegmentor] PAMR 初始化成功: steps={pamr_steps}, stride={pamr_stride}")
            except Exception as e:
                print(f"[GDASegmentor] PAMR 初始化失败: {e}")
                self.pamr = None
        else:
            print("[GDASegmentor] PAMR 已禁用 (use_pamr=False)")
            self.pamr = None

    def _setup_transforms(self):
        """设置图像预处理"""
        from torchvision import transforms

        # DINOv3的标准化参数
        self.encoder_transform = transforms.Compose(
            [
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    def set_reference(self, imgs: torch.Tensor, masks: torch.Tensor) -> None:
        """
        设置参考(support)图像和掩码

        Args:
            imgs: support图像 [N_shot, 3, H, W] 或 [1, N_shot, 3, H, W]
            masks: support掩码 [N_shot, H, W] 或 [1, N_shot, H, W]
        """
        # 处理输入维度
        if imgs.dim() == 5:
            imgs = imgs.squeeze(0)
        if masks.dim() == 4:
            masks = masks.squeeze(0)

        self.ref_imgs = imgs.to(self.device)  # [N_shot, 3, H, W]

        # 将掩码下采样到DINOv3特征图大小 (14x14 for 224x224 input)
        masks = masks.float().unsqueeze(1)  # [N_shot, 1, H, W]
        # 使用 interpolate 调整到 feat_size x feat_size
        masks_resized = F.interpolate(
            masks, size=(self.feat_size, self.feat_size), mode="bilinear", align_corners=False
        )
        self.ref_masks = (masks_resized > 0.5).float().squeeze(1)  # [N_shot, H_feat, W_feat]

        # 提取support特征并拟合GDA
        self._fit_gda()

    def _fit_gda(self) -> None:
        """使用support样本拟合GDA分类器"""
        # 提取support特征
        ref_feats = self._extract_features(self.ref_imgs)  # [N_shot, H*W, D]

        # L2归一化
        ref_feats = F.normalize(ref_feats, dim=-1, p=2)

        # === PCA dimensionality reduction ===
        pca_dim = self.gda_config.get("pca_dim", 0)
        self.pca_model = None
        if pca_dim > 0:
            from sklearn.decomposition import PCA
            
            # 展平特征以拟合PCA
            features_np = ref_feats.reshape(-1, ref_feats.shape[-1]).cpu().numpy()
            n_samples = features_np.shape[0]
            
            # 安全检查PCA维度
            n_components = min(pca_dim, n_samples)
            
            self.pca_model = PCA(n_components=n_components)
            self.pca_model.fit(features_np)
            
            # 转换Support特征
            features_pca = self.pca_model.transform(features_np)
            ref_feats = torch.tensor(features_pca, device=self.device, dtype=torch.float32)
            ref_feats = ref_feats.reshape(self.ref_imgs.shape[0], -1, n_components)
            
            # 对降维后的特征再次进行L2归一化是有帮助的
            ref_feats = F.normalize(ref_feats, dim=-1, p=2)

        # 缓存特征供可视化使用
        self.ref_feats_cache = ref_feats
        self.ref_masks_cache = self.ref_masks

        # 创建GDA分类器
        if self.gda_config["use_prototypes"]:
            self.gda_classifier = PrototypicalGDA(
                num_prototypes=self.gda_config["num_prototypes"],
                use_lda=self.gda_config["use_lda"],
                regularization=self.gda_config["regularization"],
                use_mahalanobis=self.gda_config["use_mahalanobis"],
                temperature=self.gda_config["temperature"],
                use_ks_estimator=self.gda_config.get("use_ks_estimator", False),
                use_diagonal_cov=self.gda_config.get("use_diagonal_cov", False),
                fg_only=self.gda_config.get("fg_only", False),
                device=self.device,
            )
        else:
            self.gda_classifier = GDAClassifier(
                use_lda=self.gda_config["use_lda"],
                regularization=self.gda_config["regularization"],
                use_mahalanobis=self.gda_config["use_mahalanobis"],
                temperature=self.gda_config["temperature"],
                use_ks_estimator=self.gda_config.get("use_ks_estimator", False),
                use_diagonal_cov=self.gda_config.get("use_diagonal_cov", False),
                fg_only=self.gda_config.get("fg_only", False),
                device=self.device,
            )

        # 拟合
        masks_flat = self.ref_masks.reshape(ref_feats.shape[0], -1)  # [N_shot, H*W]
        self.gda_classifier.fit(ref_feats, masks_flat)

    def _extract_features(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        使用DINO提取图像特征

        Args:
            imgs: 输入图像 [B, 3, H, W]，值在[0, 1]范围

        Returns:
            features: patch特征 [B, H*W, D]
        """
        B = imgs.shape[0]

        # 1. 调整图像大小到编码器输入尺寸 (GF-SAM策略)
        imgs_resized = F.interpolate(imgs, size=self.encoder_size, mode="bilinear", align_corners=False)

        # 2. 预处理（标准化）
        imgs_normalized = self.encoder_transform(imgs_resized)

        # 3. 前向传播 (根据模型类型)
        with torch.no_grad():
            if self.use_dinov2:
                # DINOv2: 使用forward_features
                output = self.encoder.forward_features(imgs_normalized)
                features = output["x_prenorm"][:, 1:]  # 去掉CLS token
            else:
                # DINOv3: HuggingFace Transformers模型
                outputs = self.encoder(imgs_normalized, interpolate_pos_encoding=True)
                hidden_states = outputs.last_hidden_state
                features = hidden_states[:, self.num_prefix_tokens :]

            # Power Transform (Tukey's Ladder of Powers)
            # 使特征分布更接近高斯分布
            features = torch.sign(features) * torch.sqrt(torch.abs(features))

        return features

    def set_target(self, img: torch.Tensor) -> None:
        """
        设置目标(query)图像

        Args:
            img: query图像 [1, 3, H, W] 或 [3, H, W]
        """
        if img.dim() == 3:
            img = img.unsqueeze(0)

        self.tar_img = img.to(self.device)

        # 转换为numpy供SAM使用
        img_np = img.mul(255).byte()
        img_np = img_np.squeeze(0).permute(1, 2, 0).cpu().numpy()
        self.tar_img_np = img_np

    def predict(self, vis_path: Optional[str] = None, gt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        执行预测

        Returns:
            pred_mask: 预测掩码 [1, H, W]
        """
        if self.gda_classifier is None:
            raise RuntimeError("Reference not set. Call set_reference() first.")
        if self.tar_img is None:
            raise RuntimeError("Target not set. Call set_target() first.")

        # 1. 提取query特征
        tar_feats = self._extract_features(self.tar_img)  # [1, L, D]
        tar_feats = F.normalize(tar_feats, dim=-1, p=2)

        # === PCA dimensionality reduction ===
        if self.pca_model is not None:
            features_np = tar_feats.reshape(-1, tar_feats.shape[-1]).cpu().numpy()
            features_pca = self.pca_model.transform(features_np)
            tar_feats = torch.tensor(features_pca, device=self.device, dtype=torch.float32)
            tar_feats = tar_feats.reshape(1, -1, tar_feats.shape[-1])
            tar_feats = F.normalize(tar_feats, dim=-1, p=2)

        # 动态计算特征图大小
        L = tar_feats.shape[1]
        H_feat = int(np.sqrt(L))
        if H_feat * H_feat != L:
            # 如果不是正方形，尝试使用预设的feat_size
            H_feat = self.feat_size

        # 2. GDA预测 / Point-wise预测
        use_pointwise = self.gda_config.get("use_pointwise", False)

        if use_pointwise:
            # === Point-wise cosine similarity matching baseline ===
            supp_feats_flat = self.ref_feats_cache.reshape(-1, self.ref_feats_cache.shape[-1])
            supp_masks_flat = self.ref_masks_cache.reshape(-1)
            
            # 取出背景/前景特征
            fg_feats = supp_feats_flat[supp_masks_flat > 0.5]
            
            tar_feats_flat = tar_feats.squeeze(0)  # [L, D]
            
            if fg_feats.shape[0] > 0:
                # 计算与所有前景特征的余弦相似度并取平均
                # tar_feats_flat: [L, D], fg_feats: [N_fg, D]
                # sim: [L, N_fg]
                sim = torch.mm(tar_feats_flat, fg_feats.t())
                avg_sim = sim.mean(dim=1)  # [L]
            else:
                avg_sim = torch.zeros(L, device=self.device)
            
            # 缩放到 [0, 1] 视作概率
            fg_prob_map = (avg_sim - avg_sim.min()) / (avg_sim.max() - avg_sim.min() + 1e-6)
            fg_prob_map = fg_prob_map.reshape(H_feat, H_feat)
        else:
            # 概率图用于生成Prompt (前景概率)
            fg_prob_map = self.gda_classifier.predict_proba(tar_feats.squeeze(0))  # [L]
            fg_prob_map = fg_prob_map.reshape(H_feat, H_feat)

        # === GF-SAM inspired: 正负相似度融合 ===
        use_pos_neg_fusion = self.gda_config.get("use_pos_neg_fusion", True)
        if use_pos_neg_fusion:
            # 背景概率 = 1 - 前景概率
            bg_prob_map = 1 - fg_prob_map

            # 归一化到 [0, 1]
            fg_norm = (fg_prob_map - fg_prob_map.min()) / (fg_prob_map.max() - fg_prob_map.min() + 1e-6)
            bg_norm = (bg_prob_map - bg_prob_map.min()) / (bg_prob_map.max() - bg_prob_map.min() + 1e-6)

            # 融合: 前景高 且 背景低 的区域更可信
            # cross_sim = fg * (1 - bg_normalized)
            prob_map = fg_norm * (1 - bg_norm)

            # 过滤背景占优的区域
            neg_region = bg_norm > fg_norm
            prob_map = prob_map * (~neg_region).float()

            # 归一化
            prob_map = (prob_map - prob_map.min()) / (prob_map.max() - prob_map.min() + 1e-6)
        else:
            prob_map = fg_prob_map

        # === PAMR: Pixel-Adaptive Mask Refinement (from NACLIP) ===
        # 利用图像的颜色/纹理信息精细化概率图边界
        if self.pamr is not None and self.gda_config.get("use_pamr", True):
            print("111111111" * 50)
            # 准备图像 (需要调整到概率图大小再应用 PAMR)
            # 将 tar_img 缩放到合适大小
            tar_img_pamr = F.interpolate(
                self.tar_img, size=(H_feat * 8, H_feat * 8), mode="bilinear", align_corners=False
            )
            prob_map_pamr = F.interpolate(
                prob_map.unsqueeze(0).unsqueeze(0), size=(H_feat * 8, H_feat * 8), mode="bilinear", align_corners=False
            )

            # 应用 PAMR
            try:
                refined_prob = self.pamr(tar_img_pamr, prob_map_pamr)
                # 缩放回原始特征图大小
                refined_prob = (
                    F.interpolate(refined_prob, size=(H_feat, H_feat), mode="bilinear", align_corners=False)
                    .squeeze(0)
                    .squeeze(0)
                )

                # 归一化
                refined_prob = (refined_prob - refined_prob.min()) / (refined_prob.max() - refined_prob.min() + 1e-6)
                prob_map = refined_prob
            except Exception as e:
                # PAMR 失败时使用原始概率图
                pass

        # === No SAM variant ===
        if self.gda_config.get("no_sam", False):
            # 直接将GDA概率图阈值化作为最终结果
            prob_map_full = F.interpolate(
                prob_map.unsqueeze(0).unsqueeze(0), size=self.input_size, mode="bilinear", align_corners=False
            ).squeeze()
            pred_mask = (prob_map_full > 0.5).float()
            pred_mask = pred_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
            
            if vis_path:
                self._visualize(vis_path, prob_map, np.array([]), np.array([]), None, pred_mask, gt_mask, tar_feats)
                
            return pred_mask

        # Logits用于可视化 (如果需要)
        logits_map = None
        if vis_path:
            logits_map = self.gda_classifier.predict_logits(tar_feats.squeeze(0))
            logits_map = logits_map.reshape(H_feat, H_feat)

        # 3. 从概率图生成prompt点
        points, labels, box = self._generate_prompts(prob_map)

        # 4. 使用SAM2进行分割 (Round 1)
        pred_mask = self._sam_predict(points, labels, box, prob_map)

        # === Iterative Refinement (Expert Strategy) ===
        # 利用GDA概率图修正SAM的预测结果
        # 这是一个合规的推理策略：使用模型自身的置信度来完善Prompt

        # 准备全分辨率概率图
        prob_map_full = (
            F.interpolate(
                prob_map.unsqueeze(0).unsqueeze(0), size=self.input_size, mode="bilinear", align_corners=False
            )
            .squeeze()
            .cpu()
            .numpy()
        )

        curr_mask = pred_mask.squeeze().cpu().numpy() > 0.5

        # 策略：
        # 1. False Negatives (漏检): GDA非常确信是前景(>0.8)，但SAM没预测 -> 添加正点
        # 2. False Positives (误检): GDA非常确信是背景(<0.2)，但SAM预测了 -> 添加负点

        fn_mask = (prob_map_full > 0.8) & (~curr_mask)
        fp_mask = (prob_map_full < 0.2) & (curr_mask)

        fn_coords = np.argwhere(fn_mask)
        fp_coords = np.argwhere(fp_mask)

        new_points = []
        new_labels = []

        # 添加修正点 (限制数量以防过拟合噪声)
        if len(fn_coords) > 0:
            # 取概率最高点
            probs = prob_map_full[fn_coords[:, 0], fn_coords[:, 1]]
            idx = np.argmax(probs)
            y, x = fn_coords[idx]
            new_points.append([x, y])
            new_labels.append(1)

        if len(fp_coords) > 0:
            # 取概率最低点
            probs = prob_map_full[fp_coords[:, 0], fp_coords[:, 1]]
            idx = np.argmin(probs)
            y, x = fp_coords[idx]
            new_points.append([x, y])
            new_labels.append(0)

        if len(new_points) > 0:
            # 更新Prompts并重新预测
            points = np.concatenate([points, np.array(new_points)])
            labels = np.concatenate([labels, np.array(new_labels)])

            # Round 2
            pred_mask = self._sam_predict(points, labels, box, prob_map)
            
        self.last_points = points
        self.last_labels = labels

        if vis_path:
            self._visualize(vis_path, logits_map, points, labels, box, pred_mask, gt_mask, tar_feats)

        return pred_mask

    def _visualize(
        self,
        save_path: str,
        prob_map: torch.Tensor,
        points: np.ndarray,
        labels: np.ndarray,
        box: Optional[np.ndarray],
        pred_mask: torch.Tensor,
        gt_mask: Optional[torch.Tensor] = None,
        tar_feats: Optional[torch.Tensor] = None,
    ):
        """可视化预测结果 (Matplotlib版本)"""
        import os

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        import matplotlib

        matplotlib.use("Agg")  # 非交互式后端
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from sklearn.decomposition import PCA

        # 准备数据
        img = self.tar_img_np.copy()  # RGB
        h, w = img.shape[:2]

        # 创建画布
        fig = plt.figure(figsize=(24, 12))
        gs = fig.add_gridspec(2, 3)

        # 1. Query Image + GT (Yellow)
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(img)
        ax1.set_title("Query Image + GT (Yellow)")
        ax1.axis("off")

        if gt_mask is not None:
            gt = gt_mask.squeeze().cpu().numpy()
            if gt.shape != (h, w):
                gt = cv2.resize(gt.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            # 使用contour画轮廓
            if gt.max() > 0:
                ax1.contour(gt, levels=[0.5], colors="yellow", linewidths=2)

        # 2. GDA Logits (Heatmap)
        ax2 = fig.add_subplot(gs[0, 1])
        prob = prob_map.detach().cpu().numpy()
        prob = cv2.resize(prob, (w, h))

        # 使用diverging colormap centered at 0 for logits
        # 如果是logits，范围可能是负到正
        if prob.min() < 0:
            # Logits
            limit = max(abs(prob.min()), abs(prob.max()))
            im2 = ax2.imshow(prob, cmap="seismic", vmin=-limit, vmax=limit)
            ax2.set_title("GDA Logits (FG - BG)")
        else:
            # Probability
            im2 = ax2.imshow(prob, cmap="jet", vmin=0, vmax=1)
            ax2.set_title("GDA Probability")

        ax2.axis("off")
        plt.colorbar(im2, ax=ax2)

        # 3. Generated Prompts
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(img)
        ax3.set_title("Generated Prompts")
        ax3.axis("off")

        if points is not None and len(points) > 0:
            # 分离正负点
            pos_points = points[labels == 1]
            neg_points = points[labels == 0]

            if len(pos_points) > 0:
                ax3.scatter(
                    pos_points[:, 0], pos_points[:, 1], c="lime", marker="*", s=100, label="Pos", edgecolors="black"
                )
            if len(neg_points) > 0:
                ax3.scatter(neg_points[:, 0], neg_points[:, 1], c="red", marker="x", s=100, label="Neg", linewidths=2)

        if box is not None:
            rect = Rectangle(
                (box[0], box[1]),
                box[2] - box[0],
                box[3] - box[1],
                linewidth=2,
                edgecolor="blue",
                facecolor="none",
                label="Box",
            )
            ax3.add_patch(rect)

        ax3.legend(loc="upper right")

        # 4. Final SAM2 Prediction
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.imshow(img)

        pred = pred_mask.squeeze().cpu().numpy()
        if pred.shape != (h, w):
            pred = cv2.resize(pred.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

        # 创建半透明Mask
        mask_overlay = np.zeros((h, w, 4))
        mask_overlay[pred > 0] = [0, 1, 0, 0.4]  # Green, alpha=0.4
        ax4.imshow(mask_overlay)
        ax4.set_title("Final SAM2 Prediction")
        ax4.axis("off")

        # 5. Feature Space (PCA)
        ax5 = fig.add_subplot(gs[1, 1:])  # 跨两列
        ax5.set_title("Feature Space (PCA)")

        if tar_feats is not None and hasattr(self, "ref_feats_cache"):
            # 准备PCA数据
            # Support Features
            ref_feats = self.ref_feats_cache.reshape(-1, self.ref_feats_cache.shape[-1]).cpu().numpy()
            ref_masks = self.ref_masks_cache.reshape(-1).cpu().numpy()

            supp_fg = ref_feats[ref_masks > 0.5]
            supp_bg = ref_feats[ref_masks <= 0.5]

            # Query Features
            tar_feats_flat = tar_feats.squeeze(0).cpu().numpy()  # [H*W, D]

            # 如果有GT，用GT划分Query特征；否则用预测结果
            if gt_mask is not None:
                # 需要将GT resize到特征图大小
                gt_small = F.interpolate(
                    gt_mask.float().unsqueeze(0), size=(self.feat_size, self.feat_size), mode="nearest"
                )
                gt_flat = gt_small.reshape(-1).cpu().numpy()
                query_fg = tar_feats_flat[gt_flat > 0.5]
                query_bg = tar_feats_flat[gt_flat <= 0.5]
            else:
                # 使用预测结果
                pred_small = F.interpolate(
                    pred_mask.float().unsqueeze(0), size=(self.feat_size, self.feat_size), mode="nearest"
                )
                pred_flat = pred_small.reshape(-1).cpu().numpy()
                query_fg = tar_feats_flat[pred_flat > 0.5]
                query_bg = tar_feats_flat[pred_flat <= 0.5]

            # 采样以减少点数 (PCA太慢且点太多看不清)
            max_points = 500

            def sample(arr):
                if len(arr) > max_points:
                    idx = np.random.choice(len(arr), max_points, replace=False)
                    return arr[idx]
                return arr

            supp_fg_s = sample(supp_fg)
            supp_bg_s = sample(supp_bg)
            query_fg_s = sample(query_fg)
            query_bg_s = sample(query_bg)

            # 合并数据进行PCA
            all_data = np.vstack([x for x in [supp_fg_s, supp_bg_s, query_fg_s, query_bg_s] if len(x) > 0])

            if len(all_data) > 0:
                pca = PCA(n_components=2)
                pca_res = pca.fit_transform(all_data)

                # 拆分结果
                curr = 0
                for name, data, color, marker, alpha in [
                    ("Support FG", supp_fg_s, "green", "o", 0.5),
                    ("Support BG", supp_bg_s, "red", "x", 0.3),
                    ("Query FG", query_fg_s, "lime", ".", 0.8),
                    ("Query BG", query_bg_s, "pink", ".", 0.3),
                ]:
                    n = len(data)
                    if n > 0:
                        pts = pca_res[curr : curr + n]
                        ax5.scatter(pts[:, 0], pts[:, 1], c=color, marker=marker, label=name, alpha=alpha, s=20)
                        curr += n

                ax5.legend()
                ax5.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        plt.savefig(save_path, dpi=100)
        plt.close(fig)

    def _generate_prompts(self, prob_map: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        从概率图生成SAM的prompt点

        使用K-means++聚类生成更均匀分布的prompt点 (Matcher-inspired)
        同时采样前景和背景点

        Args:
            prob_map: 前景概率图 [H_feat, W_feat]

        Returns:
            points: 点坐标 [N, 2]
            labels: 点标签 [N]，1为前景，0为背景
            box: 边界框 [4] 或 None
        """
        prob_map_np = prob_map.cpu().numpy()

        # 上采样概率图到原始分辨率
        prob_map_full = cv2.resize(
            prob_map_np, (self.input_size[1], self.input_size[0]), interpolation=cv2.INTER_LINEAR
        )

        threshold = self.sam_config["point_threshold"]
        use_kmeans = self.gda_config.get("use_kmeans_clustering", True)
        num_centers = self.gda_config.get("num_cluster_centers", 8)
        use_bg_points = self.gda_config.get("use_background_points", True)
        num_bg_centers = self.gda_config.get("num_bg_centers", 3)

        # 找前景点（高概率区域）
        fg_mask = prob_map_full > threshold
        fg_coords = np.argwhere(fg_mask)  # [N_fg, 2] (y, x)

        # 找背景点（低概率区域）
        bg_threshold = 1 - threshold
        bg_mask = prob_map_full < bg_threshold
        bg_coords = np.argwhere(bg_mask)  # [N_bg, 2] (y, x)

        points = []
        labels = []

        # === 前景点采样 ===
        if len(fg_coords) > 0:
            if use_kmeans and len(fg_coords) >= num_centers:
                fg_coords_xy = fg_coords[:, ::-1]  # (y,x) -> (x,y)
                n_clusters = min(num_centers, len(fg_coords_xy))
                kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=0)
                kmeans.fit(fg_coords_xy)

                centers = kmeans.cluster_centers_.astype(np.int32)
                for center in centers:
                    x, y = center
                    x = np.clip(x, 0, self.input_size[1] - 1)
                    y = np.clip(y, 0, self.input_size[0] - 1)
                    points.append([x, y])
                    labels.append(1)
            else:
                num_points = self.sam_config["num_points"]
                n_fg_points = min(num_points // 2 + 1, len(fg_coords))
                fg_probs = prob_map_full[fg_coords[:, 0], fg_coords[:, 1]]
                fg_probs = fg_probs / fg_probs.sum()
                indices = np.random.choice(len(fg_coords), n_fg_points, replace=False, p=fg_probs)
                for idx in indices:
                    y, x = fg_coords[idx]
                    points.append([x, y])
                    labels.append(1)

        # === 背景点采样 (新增) ===
        if use_bg_points and len(bg_coords) > 0:
            if use_kmeans and len(bg_coords) >= num_bg_centers:
                bg_coords_xy = bg_coords[:, ::-1]  # (y,x) -> (x,y)
                n_clusters = min(num_bg_centers, len(bg_coords_xy))
                kmeans_bg = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=0)
                kmeans_bg.fit(bg_coords_xy)

                bg_centers = kmeans_bg.cluster_centers_.astype(np.int32)
                for center in bg_centers:
                    x, y = center
                    x = np.clip(x, 0, self.input_size[1] - 1)
                    y = np.clip(y, 0, self.input_size[0] - 1)
                    points.append([x, y])
                    labels.append(0)
            else:
                # 选择概率最低的几个点作为背景
                n_bg_points = min(num_bg_centers, len(bg_coords))
                bg_probs = prob_map_full[bg_coords[:, 0], bg_coords[:, 1]]
                indices = np.argsort(bg_probs)[:n_bg_points]
                for idx in indices:
                    y, x = bg_coords[idx]
                    points.append([x, y])
                    labels.append(0)

        # 如果没有足够的点，使用概率图的峰值
        if len(points) < 3:
            max_idx = np.unravel_index(np.argmax(prob_map_full), prob_map_full.shape)
            points.append([max_idx[1], max_idx[0]])
            labels.append(1)

            min_idx = np.unravel_index(np.argmin(prob_map_full), prob_map_full.shape)
            points.append([min_idx[1], min_idx[0]])
            labels.append(0)

        points = np.array(points)
        labels = np.array(labels)

        # 生成边界框（可选）
        box = None
        if self.sam_config["use_box_prompt"] and len(fg_coords) > 0:
            y_min, x_min = fg_coords.min(axis=0)
            y_max, x_max = fg_coords.max(axis=0)
            margin = 10
            box = np.array(
                [
                    max(x_min - margin, 0),
                    max(y_min - margin, 0),
                    min(x_max + margin, self.input_size[1] - 1),
                    min(y_max + margin, self.input_size[0] - 1),
                ]
            )

        return points, labels, box

    def _sam_predict(
        self, points: np.ndarray, labels: np.ndarray, box: Optional[np.ndarray], prob_map: torch.Tensor
    ) -> torch.Tensor:
        """
        使用SAM2进行分割

        支持RobustPromptSampler: 多次随机采样prompt子集，生成多个候选mask (Matcher-inspired)

        Args:
            points: 点坐标 [N, 2]
            labels: 点标签 [N]
            box: 边界框 [4] 或 None
            prob_map: GDA概率图（用于选择最佳mask）

        Returns:
            pred_mask: 预测掩码 [1, H, W]
        """
        # 设置图像
        self.sam_predictor.set_image(self.tar_img_np)

        use_robust_sampling = self.gda_config.get("use_robust_sampling", True)
        sample_range = self.gda_config.get("sample_range", (4, 6))
        max_iterations = self.gda_config.get("max_sample_iterations", 30)

        all_masks = []
        all_scores = []

        if use_robust_sampling and len(points) >= sample_range[0]:
            # === RobustPromptSampler: 多次随机采样 ===
            import random

            # 生成多个采样子集
            for sample_size in range(sample_range[0], min(sample_range[1] + 1, len(points) + 1)):
                n_samples = min(max_iterations, max(1, 30 // (sample_range[1] - sample_range[0] + 1)))
                for _ in range(n_samples):
                    # 随机选择点子集
                    indices = random.sample(range(len(points)), sample_size)
                    sampled_points = points[indices]
                    sampled_labels = labels[indices]

                    # SAM预测
                    try:
                        masks, scores, _ = self.sam_predictor.predict(
                            point_coords=sampled_points,
                            point_labels=sampled_labels,
                            box=box,
                            multimask_output=self.sam_config["multimask_output"],
                        )
                        for mask in masks:
                            all_masks.append(mask)
                    except:
                        continue

            # 同时使用全部点预测
            try:
                masks, scores, _ = self.sam_predictor.predict(
                    point_coords=points,
                    point_labels=labels,
                    box=box,
                    multimask_output=self.sam_config["multimask_output"],
                )
                for mask in masks:
                    all_masks.append(mask)
            except:
                pass
        else:
            # 传统方式：只用全部点
            masks, scores, logits = self.sam_predictor.predict(
                point_coords=points, point_labels=labels, box=box, multimask_output=self.sam_config["multimask_output"]
            )
            all_masks = list(masks)

        if len(all_masks) == 0:
            # Fallback: 返回空mask
            pred_mask = torch.zeros(1, *self.input_size).to(self.device)
            return pred_mask

        all_masks = np.array(all_masks)

        # 使用purity+coverage评分选择最佳mask
        use_multi_mask_fusion = self.gda_config.get("use_multi_mask_fusion", True)
        num_fusion_masks = self.gda_config.get("num_fusion_masks", 5)

        if len(all_masks) > 1:
            if use_multi_mask_fusion:
                pred_mask = self._fuse_masks(all_masks, prob_map, num_fusion_masks)
            else:
                best_idx = self._select_best_mask(all_masks, prob_map)
                pred_mask = all_masks[best_idx]
        else:
            pred_mask = all_masks[0]

        # 转换为tensor
        pred_mask = torch.from_numpy(pred_mask).float().unsqueeze(0).to(self.device)

        return pred_mask

    def _fuse_masks(self, masks: np.ndarray, prob_map: torch.Tensor, num_fusion: int) -> np.ndarray:
        """
        融合多个mask (Matcher-inspired)

        选择Top-K个与GDA概率最一致的mask，融合成最终结果

        Args:
            masks: SAM生成的多个mask [N_masks, H, W]
            prob_map: GDA概率图 [H_feat, W_feat]
            num_fusion: 融合的mask数量

        Returns:
            fused_mask: 融合后的mask [H, W]
        """
        prob_map_full = (
            F.interpolate(
                prob_map.unsqueeze(0).unsqueeze(0), size=self.input_size, mode="bilinear", align_corners=False
            )
            .squeeze()
            .cpu()
            .numpy()
        )

        # 计算每个mask的质量分数
        mask_scores = []
        for i, mask in enumerate(masks):
            # Purity: mask内的高概率点比例
            if mask.sum() > 0:
                purity = (prob_map_full * mask).sum() / mask.sum()
            else:
                purity = 0

            # Coverage: 高概率区域被mask覆盖的比例
            high_prob_region = prob_map_full > 0.5
            if high_prob_region.sum() > 0:
                coverage = (mask * high_prob_region).sum() / high_prob_region.sum()
            else:
                coverage = 0

            # 综合分数
            score = purity * coverage
            mask_scores.append(score)

        mask_scores = np.array(mask_scores)

        # 选择Top-K个mask进行融合
        topk = min(num_fusion, len(masks))
        topk_indices = np.argsort(mask_scores)[::-1][:topk]

        # 加权融合 (分数越高权重越大)
        fused_mask = np.zeros_like(masks[0], dtype=np.float32)
        total_weight = 0
        for idx in topk_indices:
            weight = mask_scores[idx] + 1e-6
            fused_mask += masks[idx].astype(np.float32) * weight
            total_weight += weight

        if total_weight > 0:
            fused_mask = fused_mask / total_weight

        # 二值化
        fused_mask = (fused_mask > 0.5).astype(np.float32)

        return fused_mask

    def _select_best_mask(self, masks: np.ndarray, prob_map: torch.Tensor) -> int:
        """
        根据GDA概率图选择最佳mask

        Args:
            masks: SAM生成的多个mask [N_masks, H, W]
            prob_map: GDA概率图 [H_feat, W_feat]

        Returns:
            best_idx: 最佳mask的索引
        """
        prob_map_full = (
            F.interpolate(
                prob_map.unsqueeze(0).unsqueeze(0), size=self.input_size, mode="bilinear", align_corners=False
            )
            .squeeze()
            .cpu()
            .numpy()
        )

        best_score = -float("inf")
        best_idx = 0

        for i, mask in enumerate(masks):
            # 计算mask与概率图的一致性
            # 高概率区域应该在mask内，低概率区域应该在mask外
            fg_score = (prob_map_full * mask).sum() / (mask.sum() + 1e-6)
            bg_score = ((1 - prob_map_full) * (1 - mask)).sum() / ((1 - mask).sum() + 1e-6)
            score = fg_score + bg_score

            if score > best_score:
                best_score = score
                best_idx = i

        return best_idx

    def predict_with_prob_map(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        执行预测并返回概率图（用于调试和可视化）

        Returns:
            pred_mask: 预测掩码 [1, H, W]
            prob_map: GDA概率图 [H, W]
        """
        if self.gda_classifier is None:
            raise RuntimeError("Reference not set. Call set_reference() first.")
        if self.tar_img is None:
            raise RuntimeError("Target not set. Call set_target() first.")

        # 提取query特征
        tar_feats = self._extract_features(self.tar_img)
        tar_feats = F.normalize(tar_feats, dim=-1, p=2)

        # GDA预测概率图
        prob_map = self.gda_classifier.predict_proba(tar_feats.squeeze(0))
        prob_map = prob_map.reshape(self.feat_size, self.feat_size)

        # 生成prompt点
        points, labels, box = self._generate_prompts(prob_map)

        # SAM预测
        pred_mask = self._sam_predict(points, labels, box, prob_map)

        # 上采样概率图
        prob_map_full = F.interpolate(
            prob_map.unsqueeze(0).unsqueeze(0), size=self.input_size, mode="bilinear", align_corners=False
        ).squeeze()

        return pred_mask, prob_map_full

    def clear(self) -> None:
        """清除状态"""
        self.tar_img = None
        self.tar_img_np = None

    def predict_with_tta(self, vis_path: Optional[str] = None, gt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        使用Test-Time Augmentation进行预测

        TTA策略:
        1. 水平翻转 (horizontal flip)
        2. 多尺度推理 (multi-scale inference)

        Returns:
            pred_mask: 融合后的预测掩码 [1, H, W]
        """
        if self.gda_classifier is None:
            raise RuntimeError("Reference not set. Call set_reference() first.")
        if self.tar_img is None:
            raise RuntimeError("Target not set. Call set_target() first.")

        use_flip = self.gda_config.get("tta_flip", True)
        scales = self.gda_config.get("tta_scales", [1.0])

        # 保存原始图像
        original_img = self.tar_img.clone()
        original_img_np = self.tar_img_np.copy()
        original_size = self.input_size

        # 收集所有预测的概率图
        all_prob_maps = []

        for scale in scales:
            # 缩放图像
            if scale != 1.0:
                scaled_size = (int(original_size[0] * scale), int(original_size[1] * scale))
                scaled_img = F.interpolate(original_img, size=scaled_size, mode="bilinear", align_corners=False)
            else:
                scaled_img = original_img
                scaled_size = original_size

            # === 原始方向预测 ===
            self.set_target(scaled_img.squeeze(0))
            prob_map = self._get_gda_prob_map()

            # 恢复到原始尺寸
            if scale != 1.0:
                prob_map = F.interpolate(
                    prob_map.unsqueeze(0).unsqueeze(0), size=original_size, mode="bilinear", align_corners=False
                ).squeeze()
            all_prob_maps.append(prob_map)

            # === 水平翻转预测 ===
            if use_flip:
                flipped_img = torch.flip(scaled_img, dims=[-1])
                self.set_target(flipped_img.squeeze(0))
                prob_map_flipped = self._get_gda_prob_map()

                # 翻转回原始方向
                prob_map_flipped = torch.flip(prob_map_flipped, dims=[-1])

                # 恢复到原始尺寸
                if scale != 1.0:
                    prob_map_flipped = F.interpolate(
                        prob_map_flipped.unsqueeze(0).unsqueeze(0),
                        size=original_size,
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze()
                all_prob_maps.append(prob_map_flipped)

        # 融合所有概率图 (平均)
        fused_prob_map = torch.stack(all_prob_maps).mean(dim=0)

        # 恢复原始图像状态用于SAM预测
        self.tar_img = original_img
        self.tar_img_np = original_img_np

        # 下采样到特征图尺寸用于prompt生成
        fused_prob_map_feat = F.interpolate(
            fused_prob_map.unsqueeze(0).unsqueeze(0),
            size=(self.feat_size, self.feat_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze()

        # 从融合的概率图生成prompt
        points, labels, box = self._generate_prompts(fused_prob_map_feat)

        # SAM预测
        pred_mask = self._sam_predict(points, labels, box, fused_prob_map_feat)

        # Iterative refinement
        prob_map_full = fused_prob_map.cpu().numpy()
        curr_mask = pred_mask.squeeze().cpu().numpy() > 0.5
        fn_mask = (prob_map_full > 0.8) & (~curr_mask)
        fp_mask = (prob_map_full < 0.2) & (curr_mask)

        fn_coords = np.argwhere(fn_mask)
        fp_coords = np.argwhere(fp_mask)

        new_points = []
        new_labels = []

        if len(fn_coords) > 0:
            probs = prob_map_full[fn_coords[:, 0], fn_coords[:, 1]]
            idx = np.argmax(probs)
            y, x = fn_coords[idx]
            new_points.append([x, y])
            new_labels.append(1)

        if len(fp_coords) > 0:
            probs = prob_map_full[fp_coords[:, 0], fp_coords[:, 1]]
            idx = np.argmin(probs)
            y, x = fp_coords[idx]
            new_points.append([x, y])
            new_labels.append(0)

        if len(new_points) > 0:
            points = np.concatenate([points, np.array(new_points)])
            labels = np.concatenate([labels, np.array(new_labels)])
            pred_mask = self._sam_predict(points, labels, box, fused_prob_map_feat)

        if vis_path:
            self._visualize(vis_path, fused_prob_map_feat, points, labels, box, pred_mask, gt_mask, None)

        return pred_mask

    def _get_gda_prob_map(self) -> torch.Tensor:
        """
        获取当前target图像的GDA概率图 (用于TTA)

        Returns:
            prob_map: 概率图 [H, W] (输入尺寸)
        """
        tar_feats = self._extract_features(self.tar_img)
        tar_feats = F.normalize(tar_feats, dim=-1, p=2)

        # === PCA dimensionality reduction ===
        if self.pca_model is not None:
            features_np = tar_feats.reshape(-1, tar_feats.shape[-1]).cpu().numpy()
            features_pca = self.pca_model.transform(features_np)
            tar_feats = torch.tensor(features_pca, device=self.device, dtype=torch.float32)
            tar_feats = tar_feats.reshape(1, -1, tar_feats.shape[-1])
            tar_feats = F.normalize(tar_feats, dim=-1, p=2)

        L = tar_feats.shape[1]
        H_feat = int(np.sqrt(L))
        if H_feat * H_feat != L:
            H_feat = self.feat_size

        use_pointwise = self.gda_config.get("use_pointwise", False)

        if use_pointwise:
            supp_feats_flat = self.ref_feats_cache.reshape(-1, self.ref_feats_cache.shape[-1])
            supp_masks_flat = self.ref_masks_cache.reshape(-1)
            fg_feats = supp_feats_flat[supp_masks_flat > 0.5]
            tar_feats_flat = tar_feats.squeeze(0)
            
            if fg_feats.shape[0] > 0:
                sim = torch.mm(tar_feats_flat, fg_feats.t())
                avg_sim = sim.mean(dim=1)
            else:
                avg_sim = torch.zeros(L, device=self.device)
            
            prob_map = (avg_sim - avg_sim.min()) / (avg_sim.max() - avg_sim.min() + 1e-6)
            prob_map = prob_map.reshape(H_feat, H_feat)
        else:
            prob_map = self.gda_classifier.predict_proba(tar_feats.squeeze(0))
            prob_map = prob_map.reshape(H_feat, H_feat)

        # === PAMR: Pixel-Adaptive Mask Refinement (from NACLIP) ===
        if self.pamr is not None and self.gda_config.get("use_pamr", True):
            # 准备图像
            tar_img_pamr = F.interpolate(
                self.tar_img, size=(H_feat * 8, H_feat * 8), mode="bilinear", align_corners=False
            )
            prob_map_pamr = F.interpolate(
                prob_map.unsqueeze(0).unsqueeze(0), size=(H_feat * 8, H_feat * 8), mode="bilinear", align_corners=False
            )

            try:
                refined_prob = self.pamr(tar_img_pamr, prob_map_pamr)
                refined_prob = (
                    F.interpolate(refined_prob, size=(H_feat, H_feat), mode="bilinear", align_corners=False)
                    .squeeze(0)
                    .squeeze(0)
                )

                refined_prob = (refined_prob - refined_prob.min()) / (refined_prob.max() - refined_prob.min() + 1e-6)
                prob_map = refined_prob
            except Exception as e:
                pass

        # 上采样到输入尺寸
        prob_map = F.interpolate(
            prob_map.unsqueeze(0).unsqueeze(0), size=self.input_size, mode="bilinear", align_corners=False
        ).squeeze()

        return prob_map


def build_gda_segmentor(
    dinov3_model_name: str,
    sam2_config: str,
    sam2_weights: str,
    input_size: int = 518,
    gda_config: Optional[Dict] = None,
    sam_config: Optional[Dict] = None,
    device: str = "cuda",
) -> GDASegmentor:
    """
    构建GDA分割器

    Args:
        dinov3_model_name: HuggingFace模型名称 (如 "facebook/dinov3-vitl16-pretrain-lvd1689m")
        sam2_config: SAM2配置文件
        sam2_weights: SAM2权重路径
        input_size: 输入图像大小
        gda_config: GDA配置
        sam_config: SAM配置
        device: 计算设备

    Returns:
        segmentor: GDASegmentor实例
    """
    from transformers import AutoModel
    import sys
    import os

    # 加载dinov3 (HuggingFace Transformers)
    dinov3_encoder = AutoModel.from_pretrained(dinov3_model_name)
    dinov3_encoder = dinov3_encoder.to(device)
    dinov3_encoder.eval()

    # 加载SAM2
    # 添加sam2路径到系统路径
    sam2_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "sam2")
    if sam2_path not in sys.path:
        sys.path.insert(0, sam2_path)

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    sam2_model = build_sam2(sam2_config, sam2_weights, device=device)
    sam2_predictor = SAM2ImagePredictor(sam2_model)

    # 创建分割器
    segmentor = GDASegmentor(
        dinov3_encoder=dinov3_encoder,
        sam2_predictor=sam2_predictor,
        input_size=input_size,
        gda_config=gda_config,
        sam_config=sam_config,
        device=device,
    )

    return segmentor
