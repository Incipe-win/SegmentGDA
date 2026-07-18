"""
Utility functions: seed fixing, image processing, etc.
"""

import random
import numpy as np
import torch


def fix_randseed(seed: int):
    """
    固定随机种子以保证可复现性

    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_cuda(batch: dict) -> dict:
    """
    将batch中的tensor移动到GPU

    Args:
        batch: 包含tensor的字典

    Returns:
        batch: GPU上的batch
    """
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.cuda(non_blocking=True)
    return batch


def count_parameters(model: torch.nn.Module) -> int:
    """
    统计模型参数数量

    Args:
        model: PyTorch模型

    Returns:
        n_params: 参数总数
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model: torch.nn.Module) -> str:
    """
    获取模型信息字符串

    Args:
        model: PyTorch模型

    Returns:
        info: 模型信息
    """
    n_params = count_parameters(model)
    if n_params > 1e9:
        info = f"Model parameters: {n_params / 1e9:.2f}B"
    elif n_params > 1e6:
        info = f"Model parameters: {n_params / 1e6:.2f}M"
    else:
        info = f"Model parameters: {n_params / 1e3:.2f}K"
    return info
