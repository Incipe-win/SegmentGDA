"""
COCO-20i Few-Shot Semantic Segmentation Dataset

Data loading consistent with Matcher [18].
"""

import os
import pickle

from torch.utils.data import Dataset
import torch.nn.functional as F
import torch
import PIL.Image as Image
import numpy as np


class DatasetCOCO(Dataset):
    """
    COCO-20i数据集

    将COCO的80类分为4折，每折20类作为测试集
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
        self.nclass = 80
        self.benchmark = "coco"
        self.shot = shot
        self.split_coco = split if split == "val2014" else "train2014"
        self.base_path = os.path.join(datapath, "COCO2014")
        self.transform = transform
        self.use_original_imgsize = use_original_imgsize

        self.class_ids = self.build_class_ids()
        self.img_metadata_classwise = self.build_img_metadata_classwise()
        self.img_metadata = self.build_img_metadata()

    def __len__(self):
        # 测试时固定1000个样本
        return len(self.img_metadata) if self.split == "trn" else 1000

    def __getitem__(self, idx):
        # 统一采样策略：在所有类别中均匀采样
        query_img, query_mask, support_imgs, support_masks, query_name, support_names, class_sample, org_qry_imsize = (
            self.load_frame()
        )

        query_img = self.transform(query_img)

        query_mask = query_mask.float()
        if not self.use_original_imgsize:
            query_mask = F.interpolate(
                query_mask.unsqueeze(0).unsqueeze(0).float(), query_img.size()[-2:], mode="nearest"
            ).squeeze()

        support_imgs = torch.stack([self.transform(support_img) for support_img in support_imgs])
        for midx, smask in enumerate(support_masks):
            support_masks[midx] = F.interpolate(
                smask.unsqueeze(0).unsqueeze(0).float(), support_imgs.size()[-2:], mode="nearest"
            ).squeeze()
        support_masks = torch.stack(support_masks)

        batch = {
            "query_img": query_img,
            "query_mask": query_mask,
            "query_name": query_name,
            "org_query_imsize": org_qry_imsize,
            "support_imgs": support_imgs,
            "support_masks": support_masks,
            "support_names": support_names,
            "class_id": torch.tensor(class_sample),
        }

        return batch

    def build_class_ids(self):
        """构建当前折的类别ID列表"""
        nclass_trn = self.nclass // self.nfolds
        class_ids_val = [self.fold + self.nfolds * v for v in range(nclass_trn)]
        class_ids_trn = [x for x in range(self.nclass) if x not in class_ids_val]
        class_ids = class_ids_trn if self.split == "trn" else class_ids_val
        return class_ids

    def build_img_metadata_classwise(self):
        """加载按类别组织的图像元数据"""
        with open(f"{self.base_path}/splits/{self.split}/fold{self.fold}.pkl", "rb") as f:
            img_metadata_classwise = pickle.load(f)
        return img_metadata_classwise

    def build_img_metadata(self):
        """构建所有图像的列表"""
        img_metadata = []
        for k in self.img_metadata_classwise.keys():
            img_metadata += self.img_metadata_classwise[k]
        return sorted(list(set(img_metadata)))

    def read_mask(self, name):
        """读取分割掩码"""
        mask_path = os.path.join(self.base_path, "annotations", name)
        mask = torch.tensor(np.array(Image.open(mask_path[: mask_path.index(".jpg")] + ".png")))
        return mask

    def load_frame(self):
        """
        加载一个episode:
        - 随机选择一个类别
        - 随机选择query图像
        - 随机选择shot个support图像（与query不同）
        """
        # 随机选择类别
        class_sample = np.random.choice(self.class_ids, 1, replace=False)[0]

        # 随机选择query
        query_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
        query_img = Image.open(os.path.join(self.base_path, query_name)).convert("RGB")
        query_mask = self.read_mask(query_name)

        org_qry_imsize = query_img.size

        # 处理query mask：只保留目标类别
        query_mask[query_mask != class_sample + 1] = 0
        query_mask[query_mask == class_sample + 1] = 1

        # 选择support样本
        support_names = []
        while True:
            support_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
            if query_name != support_name:
                support_names.append(support_name)
            if len(support_names) == self.shot:
                break

        support_imgs = []
        support_masks = []
        for support_name in support_names:
            support_imgs.append(Image.open(os.path.join(self.base_path, support_name)).convert("RGB"))
            support_mask = self.read_mask(support_name)
            support_mask[support_mask != class_sample + 1] = 0
            support_mask[support_mask == class_sample + 1] = 1
            support_masks.append(support_mask)

        return (
            query_img,
            query_mask,
            support_imgs,
            support_masks,
            query_name,
            support_names,
            class_sample,
            org_qry_imsize,
        )
