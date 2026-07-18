"""
LVIS-92i Few-Shot Semantic Segmentation Dataset

Data loading consistent with Matcher [18].
"""

import os
import pickle

from torch.utils.data import Dataset
import torch.nn.functional as F
import torch
import PIL.Image as Image
import numpy as np
import cv2

try:
    from detectron2.structures.masks import polygons_to_bitmask
    import pycocotools.mask as mask_util

    HAS_DETECTRON2 = True
except ImportError:
    HAS_DETECTRON2 = False


class DatasetLVIS(Dataset):
    """
    LVIS-92i数据集

    将LVIS数据集分为10折进行评估
    """

    def __init__(self, datapath, fold, transform, split, shot, use_original_imgsize):
        """
        Args:
            datapath: 数据集根目录
            fold: 0-9，表示第几折
            transform: 图像变换
            split: 'trn', 'val', 'test'
            shot: support样本数
            use_original_imgsize: 是否使用原始图像尺寸
        """
        self.split = "val" if split in ["val", "test"] else "trn"
        self.fold = fold
        self.nfolds = 10
        self.benchmark = "lvis"
        self.shot = shot
        self.anno_path = os.path.join(datapath, "LVIS")
        self.base_path = os.path.join(datapath, "LVIS", "coco")
        self.transform = transform
        self.use_original_imgsize = use_original_imgsize

        self.nclass, self.class_ids_ori, self.img_metadata_classwise = self.build_img_metadata_classwise()
        self.class_ids_c = {cid: i for i, cid in enumerate(self.class_ids_ori)}
        self.class_ids = sorted(list(self.class_ids_c.values()))

        self.img_metadata = self.build_img_metadata()

    def __len__(self):
        return len(self.img_metadata) if self.split == "trn" else 2300

    def __getitem__(self, idx):
        idx %= len(self.class_ids)

        query_img, query_mask, support_imgs, support_masks, query_name, support_names, class_sample, org_qry_imsize = (
            self.load_frame(idx)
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
            "class_id": torch.tensor(self.class_ids_c[class_sample]),
        }

        return batch

    def build_img_metadata_classwise(self):
        """构建按类别组织的图像元数据"""
        with open(os.path.join(self.anno_path, "lvis_train.pkl"), "rb") as f:
            train_anno = pickle.load(f)
        with open(os.path.join(self.anno_path, "lvis_val.pkl"), "rb") as f:
            val_anno = pickle.load(f)

        # 筛选有足够样本的类别
        train_cat_ids = [i for i in list(train_anno.keys()) if len(train_anno[i]) > self.shot]
        val_cat_ids = [i for i in list(val_anno.keys()) if len(val_anno[i]) > self.shot]

        trn_nclass = len(train_cat_ids)
        val_nclass = len(val_cat_ids)

        nclass_val_split = val_nclass // self.nfolds

        # 分配类别到训练集和验证集
        class_ids_val = [val_cat_ids[self.fold + self.nfolds * v] for v in range(nclass_val_split)]
        class_ids_trn = [x for x in train_cat_ids if x not in class_ids_val]

        class_ids = class_ids_trn if self.split == "trn" else class_ids_val
        nclass = trn_nclass if self.split == "trn" else val_nclass
        img_metadata_classwise = train_anno if self.split == "trn" else val_anno

        return nclass, class_ids, img_metadata_classwise

    def build_img_metadata(self):
        """构建所有图像列表"""
        img_metadata = []
        for k in self.img_metadata_classwise.keys():
            img_metadata.extend(list(self.img_metadata_classwise[k].keys()))
        return sorted(list(set(img_metadata)))

    def get_mask(self, segm, image_size):
        """
        从多种格式的分割标注生成二值掩码

        Args:
            segm: 分割标注（polygon, RLE, 或数组）
            image_size: 图像尺寸 (width, height)

        Returns:
            mask: 二值掩码tensor
        """
        if isinstance(segm, list):
            # Polygon格式
            if HAS_DETECTRON2:
                polygons = [np.asarray(p) for p in segm]
                mask = polygons_to_bitmask(polygons, *image_size[::-1])
            else:
                # 简化实现：使用OpenCV
                mask = np.zeros(image_size[::-1], dtype=np.uint8)
                for poly in segm:
                    poly = np.array(poly).reshape(-1, 2).astype(np.int32)
                    cv2.fillPoly(mask, [poly], 1)
        elif isinstance(segm, dict):
            # COCO RLE格式
            if HAS_DETECTRON2:
                mask = mask_util.decode(segm)
            else:
                # 简化RLE解码
                raise NotImplementedError("RLE decoding requires pycocotools")
        elif isinstance(segm, np.ndarray):
            assert segm.ndim == 2
            mask = segm
        else:
            raise NotImplementedError(f"Unknown segmentation type: {type(segm)}")

        return torch.tensor(mask)

    def load_frame(self, idx):
        """加载一个episode"""
        class_sample = self.class_ids_ori[idx]

        # 随机选择query
        query_name = np.random.choice(list(self.img_metadata_classwise[class_sample].keys()), 1, replace=False)[0]
        query_info = self.img_metadata_classwise[class_sample][query_name]
        query_img = Image.open(os.path.join(self.base_path, query_name)).convert("RGB")
        org_qry_imsize = query_img.size
        query_annos = query_info["annotations"]

        # 合并所有该类别的分割掩码
        segms = []
        for anno in query_annos:
            segms.append(self.get_mask(anno["segmentation"], org_qry_imsize)[None, ...].float())
        query_mask = torch.cat(segms, dim=0)
        query_mask = query_mask.sum(0) > 0

        # 选择support样本
        support_names = []
        support_pre_masks = []
        while True:
            support_name = np.random.choice(list(self.img_metadata_classwise[class_sample].keys()), 1, replace=False)[0]
            if query_name != support_name:
                support_names.append(support_name)
                support_info = self.img_metadata_classwise[class_sample][support_name]
                support_annos = support_info["annotations"]
                support_segms = [anno["segmentation"] for anno in support_annos]
                support_pre_masks.append(support_segms)

            if len(support_names) == self.shot:
                break

        support_imgs = []
        support_masks = []
        for support_name, support_segms in zip(support_names, support_pre_masks):
            support_img = Image.open(os.path.join(self.base_path, support_name)).convert("RGB")
            support_imgs.append(support_img)

            support_img_size = support_img.size
            segms = []
            for segm in support_segms:
                segms.append(self.get_mask(segm, support_img_size)[None, ...].float())
            support_mask = torch.cat(segms, dim=0)
            support_mask = support_mask.sum(0) > 0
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
