# Copyright (c) 2024
# GDA-based Few-Shot Segmentation - Data Module

from .dataset import FSSDataset
from .coco import DatasetCOCO
from .fss import DatasetFSS
from .lvis import DatasetLVIS
from .pascal import DatasetPASCAL

__all__ = ["FSSDataset", "DatasetCOCO", "DatasetFSS", "DatasetLVIS", "DatasetPASCAL"]
