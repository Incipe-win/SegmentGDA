"""
Few-Shot Segmentation dataset loader.

Evaluation protocol consistent with Matcher [18].
"""

from torchvision import transforms
from torch.utils.data import DataLoader

from .coco import DatasetCOCO
from .fss import DatasetFSS
from .lvis import DatasetLVIS
from .pascal import DatasetPASCAL


class FSSDataset:
    """
    少样本分割数据集工厂类

    支持的数据集:
    - PASCAL-5i: PASCAL VOC的4折划分
    - COCO-20i: COCO数据集的4折划分
    - FSS-1000: 1000类细粒度分割数据集
    - LVIS-92i: LVIS数据集的10折划分
    """

    @classmethod
    def initialize(cls, img_size: int, datapath: str, use_original_imgsize: bool = False):
        """
        初始化数据集配置

        Args:
            img_size: 输入图像大小（调整后）
            datapath: 数据集根目录
            use_original_imgsize: 是否使用原始图像尺寸
        """
        cls.datasets = {
            "pascal": DatasetPASCAL,
            "coco": DatasetCOCO,
            "fss": DatasetFSS,
            "lvis": DatasetLVIS,
        }

        cls.datapath = datapath
        cls.use_original_imgsize = use_original_imgsize

        # 图像变换：调整大小 + 转为Tensor
        cls.transform = transforms.Compose([transforms.Resize(size=(img_size, img_size)), transforms.ToTensor()])

    @classmethod
    def build_dataloader(
        cls, benchmark: str, bsz: int, nworker: int, fold: int, split: str, shot: int = 1
    ) -> DataLoader:
        """
        构建数据加载器

        Args:
            benchmark: 数据集名称 ('coco', 'fss', 'lvis')
            bsz: batch size
            nworker: 数据加载线程数
            fold: 折数（用于交叉验证）
            split: 'trn', 'val', 或 'test'
            shot: support样本数

        Returns:
            dataloader: PyTorch DataLoader
        """
        # 训练时打乱数据
        shuffle = split == "trn"
        # 测试时不使用多线程
        nworker = nworker if split == "trn" else 0

        dataset = cls.datasets[benchmark](
            cls.datapath,
            fold=fold,
            transform=cls.transform,
            split=split,
            shot=shot,
            use_original_imgsize=cls.use_original_imgsize,
        )
        dataloader = DataLoader(dataset, batch_size=bsz, shuffle=shuffle, num_workers=nworker)

        return dataloader
