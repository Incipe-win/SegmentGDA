"""
PASCAL-5i Few-Shot Semantic Segmentation Dataset

Adapted from FS-SAM2 [8] for the SegmentGDA interface.
"""

import os

from torch.utils.data import Dataset
import torch.nn.functional as F
import torch
import PIL.Image as Image
import numpy as np


class DatasetPASCAL(Dataset):
    """
    PASCAL-5i数据集

    将PASCAL VOC的20类分为4折，每折5类作为测试集
    """

    def __init__(self, datapath, fold, transform, split, shot, use_original_imgsize):
        """
        Args:
            datapath: 数据集根目录
            fold: 0-3，表示第几折
            transform: 图像变换
            split: 'trn', 'val', 'test'
            shot: support样本数
            use_original_imgsize: 是否使用原始图像尺寸
        """
        self.split = "val" if split in ["val", "test"] else "trn"
        self.fold = fold
        self.nfolds = 4
        self.nclass = 20
        self.benchmark = "pascal"
        self.shot = shot
        self.base_path = os.path.join(datapath, "VOC2012")
        self.img_path = os.path.join(datapath, "VOC2012/JPEGImages/")
        self.ann_path = os.path.join(datapath, "VOC2012/SegmentationClassAug/")
        self.transform = transform
        self.use_original_imgsize = use_original_imgsize

        self.class_ids = self.build_class_ids()
        self.img_metadata = self.build_img_metadata()
        self.img_metadata_classwise = self.build_img_metadata_classwise()

    def __len__(self):
        # 测试时固定1000个样本
        return len(self.img_metadata) if self.split == "trn" else 1000

    def __getitem__(self, idx):
        query_name, query_img, query_mask, support_names, support_imgs, support_masks, class_sample = (
            self.sample_episode(idx)
        )

        # transform query
        query_img = self.transform(query_img)
        if not self.use_original_imgsize:
            query_mask = F.interpolate(
                query_mask.unsqueeze(0).unsqueeze(0).float(), query_img.size()[-2:], mode="nearest"
            ).squeeze()

        # 生成二值掩码和忽略区域
        query_mask, query_ignore_idx = self.binary_mask_with_ignore_idx(query_mask, class_sample)

        # transform supports
        support_ignore_idxs = []
        for s in range(self.shot):
            support_imgs[s] = self.transform(support_imgs[s])
            support_masks[s] = F.interpolate(
                support_masks[s].unsqueeze(0).unsqueeze(0).float(), support_imgs[s].size()[-2:], mode="nearest"
            ).squeeze()
            support_masks[s], support_ignore_idx = self.binary_mask_with_ignore_idx(support_masks[s], class_sample)
            support_ignore_idxs.append(support_ignore_idx)

        batch = {
            "query_img": query_img,
            "query_mask": query_mask,
            "query_name": query_name,
            "query_ignore_idx": query_ignore_idx,
            "support_imgs": torch.stack(support_imgs),
            "support_masks": torch.stack(support_masks),
            "support_names": support_names,
            "support_ignore_idxs": torch.stack(support_ignore_idxs),
            "class_id": torch.tensor(class_sample),
        }

        return batch

    def sample_episode(self, idx):
        """采样一个episode"""
        idx %= len(self.img_metadata)  # 测试时 n_images < 1000
        query_name = self.img_metadata[idx]
        query_img = self.read_img(query_name)
        query_mask = self.read_mask(query_name)  # 0: BG, 1-20: PASCAL FG classes, 255: ignore

        # 从 query image 中采样一个类别
        label_classes = query_mask.unique().tolist()
        if 0 in label_classes:
            label_classes.remove(0)
        if 255 in label_classes:
            label_classes.remove(255)
        # 转为0-indexed并只保留当前fold的类别
        label_classes = [c - 1 for c in label_classes if c - 1 in self.class_ids]
        assert len(label_classes) > 0
        class_sample = np.random.choice(label_classes)

        # 采样 shot 个 support 图像
        valid_support_names = [x for x in self.img_metadata_classwise[class_sample] if x != query_name]
        support_names = np.random.choice(valid_support_names, self.shot, replace=False).tolist()
        support_imgs = [self.read_img(name) for name in support_names]
        support_masks = [self.read_mask(name) for name in support_names]

        return query_name, query_img, query_mask, support_names, support_imgs, support_masks, class_sample

    def read_img(self, img_name):
        """读取RGB图像"""
        img_path = os.path.join(self.img_path, img_name + ".jpg")
        return Image.open(img_path).convert("RGB")

    def read_mask(self, img_name):
        """读取分割掩码"""
        mask_path = os.path.join(self.ann_path, img_name + ".png")
        return torch.tensor(np.array(Image.open(mask_path)))

    def binary_mask_with_ignore_idx(self, mask, class_id):
        """
        生成二值掩码，提取PASCAL忽略边界

        Args:
            mask: 原始多类别掩码
            class_id: 目标类别ID (0-indexed)

        Returns:
            mask: 二值掩码 (0: BG, 1: FG)
            boundary: 忽略区域 (PASCAL 255边界)
        """
        boundary = (mask / 255).floor()
        mask[mask != class_id + 1] = 0
        mask[mask == class_id + 1] = 1
        return mask, boundary

    def build_class_ids(self):
        """构建当前折的类别ID列表"""
        nclass_trn = self.nclass // self.nfolds
        class_ids_val = [self.fold * nclass_trn + i for i in range(nclass_trn)]
        class_ids_trn = [x for x in range(self.nclass) if x not in class_ids_val]

        if self.split == "trn":
            return class_ids_trn
        else:
            return class_ids_val

    def build_img_metadata(self):
        """构建图像元数据列表"""
        # split文件路径（相对于SegmentGDA/data/）
        splits_dir = os.path.join(os.path.dirname(__file__), "splits", "lists", "pascal", "fss_list")

        def read_metadata(split, fold_id):
            fold_n_metadata = os.path.join(splits_dir, split, f"data_list_{fold_id}.txt")
            with open(fold_n_metadata, "r") as f:
                fold_n_metadata = f.read().split("\n")
            fold_n_metadata = list(filter(None, fold_n_metadata))
            return fold_n_metadata

        if self.split == "trn":
            img_metadata = read_metadata("train", self.fold)
        elif self.split == "val":
            img_metadata = read_metadata("val", self.fold)
        else:
            raise Exception("Undefined split %s" % self.split)

        print("Total (%s) images are: %d" % (self.split, len(img_metadata)))
        return img_metadata

    def build_img_metadata_classwise(self):
        """构建按类别组织的图像元数据"""
        splits_dir = os.path.join(os.path.dirname(__file__), "splits", "lists", "pascal", "fss_list")
        split = "train" if self.split == "trn" else "val"
        fold_n_subclsdata = os.path.join(splits_dir, split, f"sub_class_file_list_{self.fold}.txt")

        with open(fold_n_subclsdata, "r") as f:
            fold_n_subclsdata = f.read()

        sub_class_file_list = eval(fold_n_subclsdata)
        img_metadata_classwise = {}
        for sub_cls in sub_class_file_list.keys():
            img_metadata_classwise[sub_cls - 1] = sub_class_file_list[sub_cls]
        return img_metadata_classwise
