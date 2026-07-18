"""
Evaluation metrics for few-shot segmentation (mIoU, FB-IoU).

Consistent with Matcher [18] evaluation protocol.
"""

import torch


class Evaluator:
    """
    预测结果评估器

    计算预测掩码与真实掩码的交集和并集
    """

    @classmethod
    def initialize(cls):
        """初始化，设置忽略索引"""
        cls.ignore_index = 255

    @classmethod
    def classify_prediction(cls, pred_mask, batch):
        """
        评估预测结果

        Args:
            pred_mask: 预测掩码 [B, H, W]
            batch: 包含真实掩码的batch dict

        Returns:
            area_inter: 交集面积 [2, B]
            area_union: 并集面积 [2, B]
        """
        gt_mask = batch.get("query_mask")

        # 处理PASCAL-5i的忽略区域
        query_ignore_idx = batch.get("query_ignore_idx")
        if query_ignore_idx is not None:
            assert torch.logical_and(query_ignore_idx, gt_mask).sum() == 0
            query_ignore_idx *= cls.ignore_index
            gt_mask = gt_mask + query_ignore_idx
            pred_mask[gt_mask == cls.ignore_index] = cls.ignore_index

        # 计算每个样本的交集和并集
        area_inter, area_pred, area_gt = [], [], []
        for _pred_mask, _gt_mask in zip(pred_mask, gt_mask):
            _inter = _pred_mask[_pred_mask == _gt_mask]
            if _inter.size(0) == 0:
                _area_inter = torch.tensor([0, 0], device=_pred_mask.device)
            else:
                _area_inter = torch.histc(_inter, bins=2, min=0, max=1)
            area_inter.append(_area_inter)
            area_pred.append(torch.histc(_pred_mask, bins=2, min=0, max=1))
            area_gt.append(torch.histc(_gt_mask, bins=2, min=0, max=1))

        area_inter = torch.stack(area_inter).t()
        area_pred = torch.stack(area_pred).t()
        area_gt = torch.stack(area_gt).t()
        area_union = area_pred + area_gt - area_inter

        return area_inter, area_union
