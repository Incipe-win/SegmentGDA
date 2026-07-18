"""
SegmentGDA: Training-Free Few-Shot Segmentation via
Gaussian Discriminant Analysis on Vision Foundation Features

Main evaluation script for few-shot segmentation benchmarks.
Supports both DINOv2+SAM (paper main method) and DINOv3+SAM2 (extended version).
"""

import argparse
import os
import sys
import random

import torch
import torch.nn.functional as F
import numpy as np


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


setup_seed(0)


def _setup_project_path():
    """Set up project path for imports. Works both from the repo root
    and from within the SegmentGDA package directory."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # If main.py is at the repo root, PROJECT_ROOT is the parent of current_dir.
    # If main.py is inside SegmentGDA/, PROJECT_ROOT is current_dir itself.
    if os.path.basename(current_dir) == "SegmentGDA":
        project_root = os.path.dirname(current_dir)
    else:
        project_root = current_dir
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    return project_root


PROJECT_ROOT = _setup_project_path()

from SegmentGDA.common.logger import Logger, AverageMeter
from SegmentGDA.common.evaluation import Evaluator
from SegmentGDA.common import utils
from SegmentGDA.data.dataset import FSSDataset


def build_gda_segmentor(args):
    """
    构建GDA分割器

    Args:
        args: 命令行参数

    Returns:
        segmentor: GDA分割器实例
    """
    device = args.device

    # === 特征提取器选择 ===
    if getattr(args, "use_dinov2", False):
        # Paper main method: DINOv2 (as described in the paper)
        Logger.info("Loading DINOv2 encoder...")

        # DINOv2 code is bundled in the dinov2/ directory
        dinov2_path = os.path.join(PROJECT_ROOT, "dinov2")
        if dinov2_path not in sys.path:
            sys.path.insert(0, dinov2_path)

        from dinov2.models import vision_transformer as vits
        import dinov2.utils.utils as dinov2_utils

        dinov2_kwargs = dict(
            img_size=518,
            patch_size=14,
            init_values=1e-5,
            ffn_layer="mlp",
            block_chunks=0,
            qkv_bias=True,
            proj_bias=True,
            ffn_bias=True,
        )
        encoder = vits.__dict__[args.dinov2_size](**dinov2_kwargs)

        weights_path = os.path.join(PROJECT_ROOT, args.dinov2_weights)
        dinov2_utils.load_pretrained_weights(encoder, weights_path, "teacher")
        encoder.eval()
        encoder.to(device=device)

        args.dinov3_processor = None  # DINOv2不需要processor
        Logger.info("DINOv2 encoder loaded successfully.")
    else:
        # 默认: 使用DINOv3
        Logger.info("Loading DINOv3 encoder via Hugging Face Transformers...")
        from transformers import AutoImageProcessor, AutoModel

        dinov3_model_name = "facebook/dinov3-vitl16-pretrain-lvd1689m"
        dinov3_processor = AutoImageProcessor.from_pretrained(dinov3_model_name)
        encoder = AutoModel.from_pretrained(dinov3_model_name)
        encoder = encoder.to(device)
        encoder.eval()

        args.dinov3_processor = dinov3_processor
        Logger.info("DINOv3 encoder loaded successfully.")

    # === 分割器选择 ===
    if getattr(args, "use_sam", False):
        # Paper main method: SAM (as described in the paper)
        Logger.info("Loading SAM...")

        # SAM code is bundled in segment_anything/
        sam_path = os.path.join(PROJECT_ROOT, "segment_anything")
        if sam_path not in sys.path:
            sys.path.insert(0, sam_path)

        from segment_anything import sam_model_registry, SamPredictor

        sam_checkpoint = os.path.join(PROJECT_ROOT, "checkpoints", "sam_vit_h_4b8939.pth")
        sam = sam_model_registry["vit_h"](checkpoint=sam_checkpoint)
        sam.to(device=device)
        predictor = SamPredictor(sam)
        Logger.info("SAM loaded successfully.")
    else:
        # Extended: SAM2 (requires full SAM2 installation)
        Logger.info("Loading SAM2...")
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError:
            raise ImportError(
                "SAM2 is not installed. To use SAM2 mode, please install SAM2:\n"
                "  pip install sam2\n"
                "Or use the paper configuration with --use_sam flag for SAM."
            )

        sam2_checkpoint = os.path.join(PROJECT_ROOT, "checkpoints", "sam2.1_hiera_large.pt")
        sam2_config = os.path.join(PROJECT_ROOT, "sam2", "sam2", "configs", "sam2.1", "sam2.1_hiera_l.yaml")

        sam2_model = build_sam2(config_file=sam2_config, ckpt_path=sam2_checkpoint, device=device)
        predictor = SAM2ImagePredictor(sam2_model)
        Logger.info("SAM2 loaded successfully.")

    # 3. 创建GDA分割器
    from SegmentGDA.gda.gda_segmentor import GDASegmentor

    gda_config = {
        "use_lda": args.use_lda,
        "regularization": args.regularization,
        "use_mahalanobis": args.use_mahalanobis,
        "temperature": args.temperature,
        "use_prototypes": args.use_prototypes,
        "num_prototypes": args.num_prototypes,
        # ICLR24 KS 估计器和对角协方差
        "use_ks_estimator": args.use_ks_estimator,
        "use_diagonal_cov": args.use_diagonal_cov,
        # Matcher-inspired: K-means++ 聚类
        "use_kmeans_clustering": args.use_kmeans_clustering,
        "num_cluster_centers": args.num_cluster_centers,
        # Matcher-inspired: 多Mask融合
        "use_multi_mask_fusion": args.use_multi_mask_fusion,
        "num_fusion_masks": args.num_fusion_masks,
        # TTA配置 (只用flip，不用multi-scale避免特征尺寸问题)
        "use_tta": args.use_tta,
        "tta_flip": True,
        "tta_scales": [1.0],  # 禁用多尺度，只用水平翻转
        # PAMR 后处理
        "use_pamr": args.use_pamr,
        # === Ablation / variant config ===
        "pca_dim": args.pca_dim,
        "use_pointwise": args.use_pointwise,
        "fg_only": args.fg_only,
        "no_sam": args.no_sam,
        "use_background_points": getattr(args, "use_bg_points", False),
    }

    sam_config = {
        "num_points": args.num_points,
        "point_threshold": args.point_threshold,
        "multimask_output": args.multimask_output,
        "use_box_prompt": args.use_box_prompt,
        "num_merging_masks": args.num_merging_masks,
    }

    segmentor = GDASegmentor(
        dinov3_encoder=encoder,
        sam2_predictor=predictor,
        input_size=args.img_size,
        gda_config=gda_config,
        sam_config=sam_config,
        device=device,
        use_dinov2=getattr(args, "use_dinov2", False),
        use_sam=getattr(args, "use_sam", False),
    )

    return segmentor


def test(segmentor, dataloader, args=None):
    """
    测试GDA分割器

    Args:
        segmentor: GDA分割器
        dataloader: 测试数据加载器
        args: 参数

    Returns:
        miou: 平均IoU
        fb_iou: 前景-背景IoU
    """
    # 固定随机种子
    utils.fix_randseed(0)
    average_meter = AverageMeter(dataloader.dataset)

    for idx, batch in enumerate(dataloader):
        if args.max_episodes > 0 and idx >= args.max_episodes:
            break

        batch = utils.to_cuda(batch)
        query_img, query_mask, support_imgs, support_masks = (
            batch["query_img"],
            batch["query_mask"],
            batch["support_imgs"],
            batch["support_masks"],
        )

        # 1. 设置参考(support)图像
        segmentor.set_reference(support_imgs, support_masks)

        # 2. 设置目标(query)图像
        segmentor.set_target(query_img)

        # 3. 预测
        vis_path = None
        if args.visualize:
            vis_dir = os.path.join(args.log_root, "vis")
            vis_path = os.path.join(vis_dir, f"{idx:05d}.jpg")

        # 使用TTA或普通预测
        if segmentor.gda_config.get("use_tta", False):
            pred_mask = segmentor.predict_with_tta(vis_path=vis_path, gt_mask=query_mask)
        else:
            pred_mask = segmentor.predict(vis_path=vis_path, gt_mask=query_mask)
        # 4. 评估
        area_inter, area_union = Evaluator.classify_prediction(pred_mask.clone(), batch)
        average_meter.update(area_inter, area_union, batch["class_id"], loss=None)
        average_meter.write_process(idx, len(dataloader), epoch=-1, write_batch_idx=50)

    # 输出最终结果
    average_meter.write_result("Test", 0)
    miou, fb_iou, _ = average_meter.compute_iou()

    return miou, fb_iou


if __name__ == "__main__":

    # 参数解析
    parser = argparse.ArgumentParser(description="GDA Few-Shot Segmentation")

    # 数据集参数
    parser.add_argument("--datapath", type=str, default="./data")
    parser.add_argument("--benchmark", type=str, default="coco", choices=["pascal", "fss", "coco", "lvis"])
    parser.add_argument("--bsz", type=int, default=1)
    parser.add_argument("--nworker", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--nshot", type=int, default=1)
    parser.add_argument("--max_episodes", type=int, default=0, help="Maximum number of episodes to test (0 for all)")
    parser.add_argument("--img-size", type=int, default=1024, help="SAM input image size (1024 for SAM, 518 for DINOv2 encoder)")
    parser.add_argument("--use_original_imgsize", action="store_true")
    parser.add_argument("--log-root", type=str, default="output/gda")

    # DINOv3参数
    parser.add_argument(
        "--dinov3-weights",
        type=str,
        default="checkpoints/dinov3-vitl16-pretrain.safetensors",
    )

    # SAM2参数 (optional, requires full SAM2 installation)
    parser.add_argument("--sam2-config", type=str, default="sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--sam2-weights", type=str, default="checkpoints/sam2.1_hiera_large.pt")

    # Model selection: DINOv2+SAM (paper) vs DINOv3+SAM2 (extended)
    parser.add_argument("--use_dinov2", action="store_true", help="Use DINOv2 encoder (paper method)")
    parser.add_argument("--use_sam", action="store_true", help="Use SAM decoder (paper method)")
    parser.add_argument("--dinov2_size", type=str, default="vit_large", help="DINOv2 model size")
    parser.add_argument("--dinov2_weights", type=str, default="checkpoints/dinov2_vitl14_pretrain.pth")

    # GDA参数
    parser.add_argument("--use_lda", action="store_true", help="Use LDA instead of QDA")
    parser.add_argument("--regularization", type=float, default=1e-4, help="Covariance regularization")
    parser.add_argument("--use_mahalanobis", action="store_true", default=True, help="Use Mahalanobis distance")
    parser.add_argument("--no_mahalanobis", action="store_false", dest="use_mahalanobis", help="Disable Mahalanobis distance (use Euclidean)")
    parser.add_argument("--temperature", type=float, default=0.12, help="Softmax temperature")
    parser.add_argument("--use_prototypes", action="store_true", help="Use prototype-based GDA")
    parser.add_argument("--num_prototypes", type=int, default=1, help="Number of prototypes for prototype-based GDA")
    parser.add_argument("--use_ks_estimator", action="store_true", help="Use ICLR24 KS estimator for covariance")
    parser.add_argument("--use_diagonal_cov", action="store_true", help="Use diagonal covariance only")

    # Matcher-inspired: K-means++ 聚类参数
    parser.add_argument(
        "--use_kmeans_clustering", action="store_true", default=True, help="Use K-means++ for prompt clustering"
    )
    parser.add_argument("--num_cluster_centers", type=int, default=8, help="Number of K-means cluster centers")

    # Matcher-inspired: 多Mask融合参数
    parser.add_argument("--use_multi_mask_fusion", action="store_true", default=True, help="Enable multi-mask fusion")
    parser.add_argument("--num_fusion_masks", type=int, default=5, help="Number of masks to fuse")

    # Test-Time Augmentation (TTA) 参数
    parser.add_argument("--use_tta", action="store_true", help="Enable TTA (flip + multi-scale)")
    parser.add_argument("--use_pamr", action="store_true", default=True, help="Enable PAMR post-processing")
    parser.add_argument("--no_pamr", action="store_false", dest="use_pamr", help="Disable PAMR post-processing")

    # SAM prompt参数
    parser.add_argument("--num_points", type=int, default=10, help="Number of prompt points")
    parser.add_argument("--point_threshold", type=float, default=0.7, help="Probability threshold for point selection")
    parser.add_argument("--multimask_output", type=int, default=1, help="Whether SAM outputs multiple masks")
    parser.add_argument("--use_box_prompt", action="store_true", default=True, help="Use box prompt for SAM")
    parser.add_argument("--num_merging_masks", type=int, default=5, help="Number of masks to merge")
    parser.add_argument("--visualize", action="store_true", help="Visualize the prediction results")

    # === Additional variant parameters ===
    parser.add_argument("--use_pointwise", action="store_true", help="Ablation: Use point-wise cosine similarity instead of GDA")
    parser.add_argument("--fg_only", action="store_true", help="Ablation: Model only foreground distribution (disable background modeling)")
    parser.add_argument("--pca_dim", type=int, default=0, help="Ablation: Use PCA to reduce feature dimensionality (0 to disable)")
    parser.add_argument("--no_sam", action="store_true", help="Ablation: Disable SAM and output GDA probabilities directly")
    parser.add_argument("--use_bg_points", action="store_true", help="Ablation: Include negative points (background) in SAM prompts")

    args = parser.parse_args()

    if not os.path.exists(args.log_root):
        os.makedirs(args.log_root)

    Logger.initialize(args, root=args.log_root)

    # 设备设置
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.device = device
    Logger.info("# available GPUs: %d" % torch.cuda.device_count())

    # 模型初始化
    segmentor = build_gda_segmentor(args)

    # 评估器初始化
    Evaluator.initialize()

    # 数据集初始化
    FSSDataset.initialize(
        img_size=args.img_size, datapath=args.datapath, use_original_imgsize=args.use_original_imgsize
    )
    dataloader_test = FSSDataset.build_dataloader(args.benchmark, args.bsz, args.nworker, args.fold, "test", args.nshot)

    # 测试
    with torch.no_grad():
        miou, fb_iou = test(segmentor, dataloader_test, args)

    Logger.info(f"\nFinal Results:")
    Logger.info(f"mIoU: {miou:.2f}")
    Logger.info(f"FB-IoU: {fb_iou:.2f}")
