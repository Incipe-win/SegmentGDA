"""
Logging utilities for experiment tracking.

Consistent with Matcher [18] logging format.
"""

import datetime
import logging
import os

import torch


class AverageMeter:
    """
    存储和计算评估指标
    """

    def __init__(self, dataset):
        """
        Args:
            dataset: 数据集对象，用于获取benchmark和class_ids信息
        """
        self.benchmark = dataset.benchmark
        self.class_ids_interest = dataset.class_ids
        self.class_ids_interest = torch.tensor(self.class_ids_interest).cuda()

        # 根据数据集设置类别数
        if self.benchmark == "pascal":
            self.nclass = 20
        elif self.benchmark == "coco":
            self.nclass = 80
        elif self.benchmark == "fss":
            self.nclass = 1000
        elif self.benchmark == "lvis":
            self.nclass = 1203
        else:
            self.nclass = 1000  # 默认值

        # 交集和并集缓冲区 [2, nclass]
        # 第0行：背景，第1行：前景
        self.intersection_buf = torch.zeros([2, self.nclass]).float().cuda()
        self.union_buf = torch.zeros([2, self.nclass]).float().cuda()
        self.ones = torch.ones_like(self.union_buf)
        self.loss_buf = []

    def update(self, inter_b, union_b, class_id, loss):
        """
        更新统计量

        Args:
            inter_b: 交集 [2, B]
            union_b: 并集 [2, B]
            class_id: 类别ID [B]
            loss: 损失值（可选）
        """
        self.intersection_buf.index_add_(1, class_id, inter_b.float())
        self.union_buf.index_add_(1, class_id, union_b.float())
        if loss is None:
            loss = torch.tensor(0.0)
        self.loss_buf.append(loss)

    def compute_iou(self):
        """
        计算IoU指标

        Returns:
            miou: 平均IoU
            fb_iou: 前景-背景IoU
            cats_iou: 每个类别的IoU
        """
        # 避免除零
        iou = self.intersection_buf.float() / torch.max(torch.stack([self.union_buf, self.ones]), dim=0)[0]
        # 只计算感兴趣的类别
        iou = iou.index_select(1, self.class_ids_interest)
        miou = iou[1].mean() * 100

        # FB-IoU：前景和背景的平均IoU
        fb_iou = (
            self.intersection_buf.index_select(1, self.class_ids_interest).sum(dim=1)
            / self.union_buf.index_select(1, self.class_ids_interest).sum(dim=1)
        ).mean() * 100

        return miou, fb_iou, iou[1][: min(len(iou[1]), 20)]

    def write_result(self, split, epoch):
        """
        输出评估结果

        Args:
            split: 'Train' 或 'Test'
            epoch: 当前epoch（测试时为-1）
        """
        iou, fb_iou, cats_iou = self.compute_iou()

        loss_buf = torch.stack(self.loss_buf)
        msg = "\n*** %s " % split
        msg += "[@Epoch %02d] " % epoch
        msg += "Avg L: %6.5f  " % loss_buf.mean()
        msg += "mIoU: %5.2f   " % iou
        msg += "FB-IoU: %5.2f   " % fb_iou
        for cat, cat_iou in enumerate(cats_iou):
            cat_iou = cat_iou * 100
            msg += f" |  {cat}:" + " %5.2f   " % cat_iou

        msg += "***\n"
        Logger.info(msg)

    def write_process(self, batch_idx, datalen, epoch, write_batch_idx=20):
        """
        输出当前进度

        Args:
            batch_idx: 当前batch索引
            datalen: 总batch数
            epoch: 当前epoch
            write_batch_idx: 每多少个batch输出一次
        """
        if batch_idx % write_batch_idx == 0:
            msg = "[Epoch: %02d] " % epoch if epoch != -1 else ""
            msg += "[Batch: %04d/%04d] " % (batch_idx + 1, datalen)
            iou, fb_iou, cats_iou = self.compute_iou()
            if epoch != -1:
                loss_buf = torch.stack(self.loss_buf)
                msg += "L: %6.5f  " % loss_buf[-1]
                msg += "Avg L: %6.5f  " % loss_buf.mean()
            msg += "mIoU: %5.2f  |  " % iou
            msg += "FB-IoU: %5.2f" % fb_iou
            for cat, cat_iou in enumerate(cats_iou):
                cat_iou = cat_iou * 100
                msg += f" |  {cat}:" + " %5.2f   " % cat_iou

            Logger.info(msg)


class Logger:
    """
    日志记录器
    """

    @classmethod
    def initialize(cls, args, root="logs"):
        """
        初始化日志器

        Args:
            args: 参数对象
            root: 日志根目录
        """
        logtime = datetime.datetime.now().__format__("%m%d_%H%M%S")
        logpath = "_TEST_" + logtime

        cls.logpath = os.path.join(root, logpath + ".log")
        cls.benchmark = args.benchmark
        os.makedirs(cls.logpath, exist_ok=True)

        logging.basicConfig(
            filemode="w",
            filename=os.path.join(cls.logpath, "log.txt"),
            level=logging.INFO,
            format="%(message)s",
            datefmt="%m-%d %H:%M:%S",
        )

        # 同时输出到控制台
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        formatter = logging.Formatter("%(message)s")
        console.setFormatter(formatter)
        logging.getLogger("").addHandler(console)

        # 记录参数
        cls.info("\n===== Arguments =====")
        for k, v in vars(args).items():
            cls.info(f"{k}: {v}")
        cls.info("=====================\n")

    @classmethod
    def info(cls, msg):
        """输出信息"""
        logging.info(msg)

    @classmethod
    def debug(cls, msg):
        """输出调试信息"""
        logging.debug(msg)

    @classmethod
    def warning(cls, msg):
        """输出警告"""
        logging.warning(msg)
