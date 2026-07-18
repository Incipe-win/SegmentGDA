"""
FSS-1000 Few-Shot Semantic Segmentation Dataset

Data loading consistent with Matcher [18].
"""

import os
import glob

from torch.utils.data import Dataset
import torch.nn.functional as F
import torch
import PIL.Image as Image
import numpy as np


class DatasetFSS(Dataset):
    """
    FSS-1000数据集

    1000类细粒度分割数据集
    - 训练集: 520类
    - 验证集: 240类
    - 测试集: 240类
    """

    def __init__(self, datapath, fold, transform, split, shot, use_original_imgsize):
        """
        Args:
            datapath: 数据集根目录
            fold: 未使用（FSS-1000不需要折）
            transform: 图像变换
            split: 'trn', 'val', 'test'
            shot: support样本数
            use_original_imgsize: 未使用
        """
        self.split = split
        self.benchmark = "fss"
        self.shot = shot

        self.base_path = os.path.join(datapath, "FSS-1000/data")

        # 加载预定义的数据划分
        with open(os.path.join(datapath, "FSS-1000/splits/%s.txt" % split), "r") as f:
            self.categories = f.read().split("\n")[:-1]
        self.categories = sorted(self.categories)

        self.class_ids = self.build_class_ids()
        self.img_metadata = self.build_img_metadata()

        self.transform = transform

    def __len__(self):
        return len(self.img_metadata)

    def __getitem__(self, idx):
        query_name, support_names, class_sample = self.sample_episode(idx)
        query_img, query_mask, support_imgs, support_masks = self.load_frame(query_name, support_names)

        query_img = self.transform(query_img)
        query_mask = F.interpolate(
            query_mask.unsqueeze(0).unsqueeze(0).float(), query_img.size()[-2:], mode="nearest"
        ).squeeze()

        support_imgs = torch.stack([self.transform(support_img) for support_img in support_imgs])

        support_masks_tmp = []
        for smask in support_masks:
            smask = F.interpolate(
                smask.unsqueeze(0).unsqueeze(0).float(), support_imgs.size()[-2:], mode="nearest"
            ).squeeze()
            support_masks_tmp.append(smask)
        support_masks = torch.stack(support_masks_tmp)

        batch = {
            "query_img": query_img,
            "query_mask": query_mask,
            "query_name": query_name,
            "support_imgs": support_imgs,
            "support_masks": support_masks,
            "support_names": support_names,
            "class_id": torch.tensor(class_sample),
        }

        return batch

    def load_frame(self, query_name, support_names):
        """加载图像和掩码"""
        query_img = Image.open(query_name).convert("RGB")
        support_imgs = [Image.open(name).convert("RGB") for name in support_names]

        # 构建掩码路径
        query_id = query_name.split("/")[-1].split(".")[0]
        query_mask_name = os.path.join(os.path.dirname(query_name), query_id) + ".png"
        support_ids = [name.split("/")[-1].split(".")[0] for name in support_names]
        support_mask_names = [
            os.path.join(os.path.dirname(name), sid) + ".png" for name, sid in zip(support_names, support_ids)
        ]

        query_mask = self.read_mask(query_mask_name)
        support_masks = [self.read_mask(name) for name in support_mask_names]

        return query_img, query_mask, support_imgs, support_masks

    def read_mask(self, img_name):
        """读取并二值化掩码"""
        mask = torch.tensor(np.array(Image.open(img_name).convert("L")))
        mask[mask < 128] = 0
        mask[mask >= 128] = 1
        return mask

    def sample_episode(self, idx):
        """
        采样一个episode

        Args:
            idx: 样本索引

        Returns:
            query_name: query图像路径
            support_names: support图像路径列表
            class_sample: 类别ID
        """
        query_name = self.img_metadata[idx]
        class_sample = self.categories.index(query_name.split("/")[-2])

        # 根据split调整类别ID
        if self.split == "val":
            class_sample += 520
        elif self.split == "test":
            class_sample += 760

        # 从同类别的其他图像中采样support
        support_names = []
        while True:
            support_name = np.random.choice(range(1, 11), 1, replace=False)[0]
            support_name = os.path.join(os.path.dirname(query_name), str(support_name)) + ".jpg"
            if query_name != support_name:
                support_names.append(support_name)
            if len(support_names) == self.shot:
                break

        return query_name, support_names, class_sample

    def build_class_ids(self):
        """构建类别ID列表"""
        if self.split == "trn":
            class_ids = range(0, 520)
        elif self.split == "val":
            class_ids = range(520, 760)
        elif self.split == "test":
            class_ids = range(760, 1000)
        return class_ids

    def build_img_metadata(self):
        """构建所有图像路径列表"""
        img_metadata = []
        for cat in self.categories:
            img_paths = sorted([path for path in glob.glob("%s/*" % os.path.join(self.base_path, cat))])
            for img_path in img_paths:
                if os.path.basename(img_path).split(".")[1] == "jpg":
                    img_metadata.append(img_path)
        return img_metadata
