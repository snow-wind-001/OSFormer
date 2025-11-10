"""
RGBT-Tiny 数据集加载器
用于加载 RGB-Thermal 双模态视频序列数据
"""

import os
import torch
import numpy as np
import cv2
import tifffile
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
import json
import glob


class RGBTTinyDataset(Dataset):
    """
    RGBT-Tiny 数据集
    
    数据结构：
    dataset_root/
        sequences/
            seq_001/
                visible/
                    00001.jpg
                    00002.jpg
                    ...
                thermal/
                    00001.tiff
                    00002.tiff
                    ...
                annotations.json  # 或 labels/
            seq_002/
                ...
    
    annotations.json 格式：
    {
        "00001.jpg": [
            {"bbox": [x, y, w, h], "class": 0, "track_id": 1},
            ...
        ],
        ...
    }
    
    参数：
        root_dir (str): 数据集根目录
        split (str): 'train' 或 'val'
        num_frames (int): 每个样本的帧数 T
        img_size (int): 图像尺寸
        transform: 数据增强
        stride (int): 序列采样步长
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        num_frames: int = 5,
        img_size: int = 640,
        transform=None,
        stride: int = 1
    ):
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.num_frames = num_frames
        self.img_size = img_size
        self.transform = transform
        self.stride = stride
        
        # 加载序列列表
        self.sequences = self._load_sequences()
        
        # 构建样本列表（每个样本是连续的 T 帧）
        self.samples = self._build_samples()
        
        print(f"Loaded {len(self.samples)} samples from {len(self.sequences)} sequences ({split} split)")
    
    def _load_sequences(self) -> List[str]:
        """加载序列列表"""
        seq_dir = os.path.join(self.root_dir, 'sequences', self.split)
        
        if not os.path.exists(seq_dir):
            # 如果没有 train/val 分割，则使用所有序列
            seq_dir = os.path.join(self.root_dir, 'sequences')
        
        sequences = []
        for seq_name in sorted(os.listdir(seq_dir)):
            seq_path = os.path.join(seq_dir, seq_name)
            if os.path.isdir(seq_path):
                # 检查是否包含必需的子目录
                visible_dir = os.path.join(seq_path, 'visible')
                thermal_dir = os.path.join(seq_path, 'thermal')
                
                if os.path.exists(visible_dir) and os.path.exists(thermal_dir):
                    sequences.append(seq_path)
        
        return sequences
    
    def _build_samples(self) -> List[Dict]:
        """构建样本列表"""
        samples = []
        
        for seq_path in self.sequences:
            # 获取可见光图像列表
            visible_dir = os.path.join(seq_path, 'visible')
            image_files = sorted(glob.glob(os.path.join(visible_dir, '*.jpg')))
            
            if len(image_files) < self.num_frames:
                continue
            
            # 加载标注
            annotations = self._load_annotations(seq_path)
            
            # 滑动窗口采样
            for start_idx in range(0, len(image_files) - self.num_frames + 1, self.stride):
                end_idx = start_idx + self.num_frames
                
                sample = {
                    'seq_path': seq_path,
                    'frame_indices': list(range(start_idx, end_idx)),
                    'image_files': image_files[start_idx:end_idx],
                    'annotations': annotations
                }
                
                samples.append(sample)
        
        return samples
    
    def _load_annotations(self, seq_path: str) -> Dict:
        """
        加载序列的标注
        
        返回：
            annotations: {frame_name: [{'bbox': [x,y,w,h], 'class': 0, 'track_id': 1}, ...]}
        """
        # 尝试加载 JSON 格式标注
        json_path = os.path.join(seq_path, 'annotations.json')
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                return json.load(f)
        
        # 尝试加载 txt 格式标注（每帧一个文件）
        labels_dir = os.path.join(seq_path, 'labels')
        if os.path.exists(labels_dir):
            annotations = {}
            for label_file in glob.glob(os.path.join(labels_dir, '*.txt')):
                frame_name = os.path.basename(label_file).replace('.txt', '.jpg')
                annotations[frame_name] = self._parse_label_file(label_file)
            return annotations
        
        # 如果没有标注，返回空字典
        return {}
    
    def _parse_label_file(self, label_file: str) -> List[Dict]:
        """
        解析标注文件（YOLO 格式或自定义格式）
        
        YOLO 格式：class x_center y_center width height
        自定义格式：class x y w h track_id
        """
        objects = []
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls = int(parts[0])
                    x, y, w, h = map(float, parts[1:5])
                    track_id = int(parts[5]) if len(parts) > 5 else 0
                    
                    objects.append({
                        'bbox': [x, y, w, h],
                        'class': cls,
                        'track_id': track_id
                    })
        return objects
    
    def _load_image(self, image_path: str) -> np.ndarray:
        """加载并预处理图像"""
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        return img.astype(np.float32) / 255.0
    
    def _load_thermal(self, thermal_path: str) -> np.ndarray:
        """加载并预处理热红外图像"""
        # 尝试不同格式
        if thermal_path.endswith('.tiff') or thermal_path.endswith('.tif'):
            img = tifffile.imread(thermal_path)
        else:
            img = cv2.imread(thermal_path, cv2.IMREAD_GRAYSCALE)
        
        img = cv2.resize(img, (self.img_size, self.img_size))
        
        # 归一化到 [0, 1]
        img = img.astype(np.float32)
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        
        return img
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, List[Dict]]:
        """
        获取一个样本
        
        返回：
            rgb_frames: (T, 3, H, W)
            thermal_frames: (T, 1, H, W)
            targets: List of dict，长度为 T
        """
        sample = self.samples[idx]
        seq_path = sample['seq_path']
        image_files = sample['image_files']
        annotations = sample['annotations']
        
        # 加载 RGB 和热红外帧
        rgb_frames = []
        thermal_frames = []
        targets = []
        
        for img_file in image_files:
            # RGB
            rgb_img = self._load_image(img_file)
            rgb_frames.append(rgb_img)
            
            # Thermal
            thermal_file = img_file.replace('visible', 'thermal').replace('.jpg', '.tiff')
            if not os.path.exists(thermal_file):
                thermal_file = thermal_file.replace('.tiff', '.tif')
            thermal_img = self._load_thermal(thermal_file)
            thermal_frames.append(thermal_img)
            
            # 标注
            frame_name = os.path.basename(img_file)
            frame_annots = annotations.get(frame_name, [])
            
            # 转换标注为目标格式
            target = self._convert_annotations(frame_annots)
            targets.append(target)
        
        # 转换为 tensor
        rgb_frames = np.stack(rgb_frames, axis=0)  # (T, H, W, 3)
        rgb_frames = torch.from_numpy(rgb_frames).permute(0, 3, 1, 2)  # (T, 3, H, W)
        
        thermal_frames = np.stack(thermal_frames, axis=0)  # (T, H, W)
        thermal_frames = torch.from_numpy(thermal_frames).unsqueeze(1)  # (T, 1, H, W)
        
        # 应用数据增强
        if self.transform is not None:
            rgb_frames, thermal_frames, targets = self.transform(
                rgb_frames, thermal_frames, targets
            )
        
        return rgb_frames, thermal_frames, targets
    
    def _convert_annotations(self, frame_annots: List[Dict]) -> Dict:
        """
        将标注转换为目标格式
        
        返回：
            target: {
                'boxes': (N, 4) tensor,
                'labels': (N,) tensor,
                'track_ids': (N,) tensor
            }
        """
        if len(frame_annots) == 0:
            return {
                'boxes': torch.zeros(0, 4),
                'labels': torch.zeros(0, dtype=torch.long),
                'track_ids': torch.zeros(0, dtype=torch.long)
            }
        
        boxes = []
        labels = []
        track_ids = []
        
        for annot in frame_annots:
            bbox = annot['bbox']  # [x, y, w, h] 或 [x_center, y_center, w, h]
            
            # 转换为 [x1, y1, x2, y2] 格式
            # 假设输入是相对坐标（0-1）或绝对坐标
            x, y, w, h = bbox
            
            # 如果是相对坐标，转换为绝对坐标
            if x <= 1.0 and y <= 1.0:
                x *= self.img_size
                y *= self.img_size
                w *= self.img_size
                h *= self.img_size
            
            # 从中心坐标转换为左上角坐标
            x1 = x - w / 2
            y1 = y - h / 2
            x2 = x + w / 2
            y2 = y + h / 2
            
            boxes.append([x1, y1, x2, y2])
            labels.append(annot['class'])
            track_ids.append(annot.get('track_id', 0))
        
        target = {
            'boxes': torch.tensor(boxes, dtype=torch.float32),
            'labels': torch.tensor(labels, dtype=torch.long),
            'track_ids': torch.tensor(track_ids, dtype=torch.long)
        }
        
        return target


def collate_fn(batch: List[Tuple]) -> Tuple:
    """
    自定义 collate 函数，处理不同数量的目标
    
    参数：
        batch: List of (rgb_frames, thermal_frames, targets)
        
    返回：
        rgb_batch: (B, T, 3, H, W)
        thermal_batch: (B, T, 1, H, W)
        targets_batch: List of List of dict
    """
    rgb_batch = []
    thermal_batch = []
    targets_batch = []
    
    for rgb, thermal, targets in batch:
        rgb_batch.append(rgb)
        thermal_batch.append(thermal)
        targets_batch.append(targets)
    
    rgb_batch = torch.stack(rgb_batch, dim=0)
    thermal_batch = torch.stack(thermal_batch, dim=0)
    
    return rgb_batch, thermal_batch, targets_batch


if __name__ == "__main__":
    # 测试数据集
    print("Testing RGBTTinyDataset...")
    
    # 创建模拟数据集结构（用于测试）
    import tempfile
    import shutil
    
    temp_dir = tempfile.mkdtemp()
    print(f"创建临时数据集: {temp_dir}")
    
    try:
        # 创建目录结构
        seq_path = os.path.join(temp_dir, 'sequences', 'train', 'seq_001')
        os.makedirs(os.path.join(seq_path, 'visible'), exist_ok=True)
        os.makedirs(os.path.join(seq_path, 'thermal'), exist_ok=True)
        
        # 创建模拟图像
        for i in range(10):
            # RGB
            img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(seq_path, 'visible', f'{i:05d}.jpg'), img)
            
            # Thermal
            thermal = np.random.randint(0, 65535, (480, 640), dtype=np.uint16)
            tifffile.imwrite(os.path.join(seq_path, 'thermal', f'{i:05d}.tiff'), thermal)
        
        # 创建模拟标注
        annotations = {}
        for i in range(10):
            annotations[f'{i:05d}.jpg'] = [
                {'bbox': [0.5, 0.5, 0.1, 0.1], 'class': 0, 'track_id': 1}
            ]
        
        with open(os.path.join(seq_path, 'annotations.json'), 'w') as f:
            json.dump(annotations, f)
        
        # 创建数据集
        dataset = RGBTTinyDataset(
            root_dir=temp_dir,
            split='train',
            num_frames=5,
            img_size=640
        )
        
        print(f"数据集大小: {len(dataset)}")
        
        # 测试获取样本
        rgb, thermal, targets = dataset[0]
        print(f"\n样本 0:")
        print(f"  RGB: {rgb.shape}")
        print(f"  Thermal: {thermal.shape}")
        print(f"  Targets: {len(targets)} 帧")
        print(f"    Frame 0: {targets[0]['boxes'].shape[0]} objects")
        
        # 测试 DataLoader
        from torch.utils.data import DataLoader
        loader = DataLoader(
            dataset,
            batch_size=2,
            shuffle=True,
            collate_fn=collate_fn
        )
        
        rgb_batch, thermal_batch, targets_batch = next(iter(loader))
        print(f"\nBatch:")
        print(f"  RGB: {rgb_batch.shape}")
        print(f"  Thermal: {thermal_batch.shape}")
        print(f"  Targets: {len(targets_batch)} samples")
        
        print("\n✓ RGBTTinyDataset 测试通过！")
        
    finally:
        # 清理临时目录
        shutil.rmtree(temp_dir)
        print(f"清理临时目录")

