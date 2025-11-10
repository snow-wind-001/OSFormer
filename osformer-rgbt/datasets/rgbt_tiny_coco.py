"""
RGBT-Tiny COCO格式数据集加载器
适配实际的RGBT-Tiny数据集结构
"""

import os
import torch
import numpy as np
import cv2
import json
from torch.utils.data import Dataset
from typing import List, Dict, Tuple, Optional
import glob


class RGBTTinyCOCODataset(Dataset):
    """
    RGBT-Tiny COCO格式数据集

    实际数据结构：
    dataset_root/
        images/
            DJI_0022_1/
                00/  # RGB图像
                    00000.jpg
                    00001.jpg
                    ...
                01/  # Thermal图像
                    00000.jpg
                    00001.jpg
                    ...
            DJI_0024_2/
                ...
        annotations_coco/
            instances_00_train2017.json  # RGB标注
            instances_01_train2017.json  # Thermal标注
            instances_00_test2017.json
            instances_01_test2017.json
        data_split/
            train.txt  # 训练序列列表
            test.txt   # 测试序列列表

    类别信息 (7类):
    0: ship, 1: car, 2: cyclist, 3: pedestrian,
    4: bus, 5: drone, 6: plane
    """

    # 类别映射
    CLASS_NAMES = [
        'ship', 'car', 'cyclist', 'pedestrian',
        'bus', 'drone', 'plane'
    ]

    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        num_frames: int = 5,
        frame_interval: int = 1,  # 新增：帧采样间隔
        img_size: int = 640,
        transform=None,
        stride: int = 1,
        modality: str = 'both',  # 'rgb', 'thermal', 'both'
        tracking_config: dict = None  # 新增：tracking配置
    ):
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.num_frames = num_frames
        self.frame_interval = frame_interval
        self.img_size = img_size
        self.transform = transform
        self.stride = stride
        self.modality = modality
        self.num_classes = len(self.CLASS_NAMES)
        
        # Tracking 配置
        self.tracking_config = tracking_config or {
            'enabled': False,
            'iou_threshold': 0.3,
            'distance_threshold': 0.1,
            'iou_weight': 0.7,
            'distance_weight': 0.3
        }

        # 加载数据集
        self._load_dataset()

        print(f"RGBT-Tiny COCO Dataset loaded:")
        print(f"  - Split: {split}")
        print(f"  - Sequences: {len(self.sequences)}")
        print(f"  - Samples: {len(self.samples)}")
        print(f"  - Classes: {self.num_classes}")
        print(f"  - Modality: {modality}")

    def _load_dataset(self):
        """加载数据集"""
        # 加载序列列表
        split_file = os.path.join(self.root_dir, 'data_split', f'{self.split}.txt')
        if not os.path.exists(split_file):
            raise FileNotFoundError(f"Split file not found: {split_file}")

        with open(split_file, 'r') as f:
            sequence_lines = [line.strip() for line in f if line.strip()]

        # 解析序列信息
        self.sequences = {}
        for seq_line in sequence_lines:
            # 格式: DJI_0022_1/00/00000
            parts = seq_line.split('/')
            if len(parts) >= 2:
                seq_name = parts[0]
                modality_code = parts[1]  # 00=RGB, 01=Thermal

                if seq_name not in self.sequences:
                    self.sequences[seq_name] = {'rgb': [], 'thermal': []}

                # 获取帧号
                frame_id = parts[2] if len(parts) > 2 else '0'

                if modality_code == '00':
                    self.sequences[seq_name]['rgb'].append(frame_id)
                elif modality_code == '01':
                    self.sequences[seq_name]['thermal'].append(frame_id)

        # 加载标注
        self._load_annotations()

        # 构建样本列表
        self.samples = self._build_samples()

    def _load_annotations(self):
        """加载COCO格式标注"""
        ann_file_rgb = os.path.join(
            self.root_dir, 'annotations_coco',
            f'instances_00_{self.split}2017.json'
        )
        ann_file_thermal = os.path.join(
            self.root_dir, 'annotations_coco',
            f'instances_01_{self.split}2017.json'
        )

        self.annotations = {}

        # 加载RGB标注
        if os.path.exists(ann_file_rgb):
            with open(ann_file_rgb, 'r') as f:
                self.coco_data_rgb = json.load(f)

            # 构建图像ID到标注的映射
            for ann in self.coco_data_rgb['annotations']:
                img_id = ann['image_id']
                if img_id not in self.annotations:
                    self.annotations[img_id] = []
                self.annotations[img_id].append(ann)

        # 加载类别信息
        if hasattr(self, 'coco_data_rgb'):
            self.categories = {cat['id']: cat['name'] for cat in self.coco_data_rgb['categories']}
        else:
            # 使用默认类别
            self.categories = {i: name for i, name in enumerate(self.CLASS_NAMES)}

    def _build_samples(self) -> List[Dict]:
        """构建训练样本（连续帧序列，支持抽帧）"""
        # 🔥 关键修复方案3增强版：限制每序列samples数 + 序列级交错采样
        # 问题1：某些长序列产生大量samples，导致类别不平衡
        # 问题2：顺序遍历导致前N个samples都来自同一序列
        # 解决：
        #   1. 每个序列最多产生max_samples_per_seq个samples
        #   2. 使用"循环robin"策略，从所有序列中交错采样
        #   3. 这样确保前N个samples来自N个不同序列（如果N<=序列总数）
        import random
        
        # 每个序列最多产生的samples数（可调整）
        max_samples_per_seq = 100 if self.split == 'train' else None
        
        seq_names = list(self.sequences.keys())
        if self.split == 'train':  # 只在训练集打乱
            random.shuffle(seq_names)
        
        # 步骤1: 为每个序列生成其所有samples
        seq_samples_dict = {}
        
        for seq_name in seq_names:
            seq_data = self.sequences[seq_name]
            rgb_frames = sorted(seq_data['rgb'])
            required_span = (self.num_frames - 1) * self.frame_interval + 1
            
            if len(rgb_frames) < required_span:
                continue
            
            # 计算该序列可以产生的所有samples的起始索引
            all_start_indices = list(range(0, len(rgb_frames) - required_span + 1, self.stride))
            
            # 如果启用了限制，均匀采样
            if max_samples_per_seq is not None and len(all_start_indices) > max_samples_per_seq:
                step = len(all_start_indices) / max_samples_per_seq
                selected_indices = [all_start_indices[int(i * step)] for i in range(max_samples_per_seq)]
            else:
                selected_indices = all_start_indices
            
            # 生成该序列的所有samples
            seq_samples = []
            for i in selected_indices:
                sampled_indices = list(range(i, i + required_span, self.frame_interval))[:self.num_frames]
                sample_frames = [rgb_frames[idx] for idx in sampled_indices]
                
                sample = {
                    'sequence': seq_name,
                    'frames': sample_frames,
                    'modality': self.modality
                }
                seq_samples.append(sample)
            
            if seq_samples:
                seq_samples_dict[seq_name] = seq_samples
        
        # 步骤2: 使用循环robin策略交错采样
        # 这样确保前N个samples来自不同序列
        samples = []
        seq_names_with_samples = list(seq_samples_dict.keys())
        seq_indices = {seq: 0 for seq in seq_names_with_samples}  # 每个序列的当前索引
        
        max_rounds = max(len(seq_samples_dict[seq]) for seq in seq_names_with_samples) if seq_samples_dict else 0
        
        for round_idx in range(max_rounds):
            for seq_name in seq_names_with_samples:
                if seq_indices[seq_name] < len(seq_samples_dict[seq_name]):
                    samples.append(seq_samples_dict[seq_name][seq_indices[seq_name]])
                    seq_indices[seq_name] += 1
        
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        seq_name = sample['sequence']
        frames = sample['frames']

        # 加载图像序列
        rgb_frames = []
        thermal_frames = []

        for frame_id in frames:
            # 加载RGB图像
            rgb_path = os.path.join(
                self.root_dir, 'images', seq_name, '00', f'{frame_id}.jpg'
            )
            rgb_img = cv2.imread(rgb_path)
            if rgb_img is not None:
                rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
                rgb_img = cv2.resize(rgb_img, (self.img_size, self.img_size))
                rgb_frames.append(rgb_img)
            else:
                # 如果图像不存在，创建空白图像
                rgb_frames.append(np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8))

            # 加载Thermal图像
            thermal_path = os.path.join(
                self.root_dir, 'images', seq_name, '01', f'{frame_id}.jpg'
            )
            thermal_img = cv2.imread(thermal_path, cv2.IMREAD_GRAYSCALE)
            if thermal_img is not None:
                thermal_img = cv2.resize(thermal_img, (self.img_size, self.img_size))
                thermal_frames.append(thermal_img)
            else:
                thermal_frames.append(np.zeros((self.img_size, self.img_size), dtype=np.uint8))

        # 转换为tensor
        rgb_tensor = torch.from_numpy(np.stack(rgb_frames)).float()  # (T, H, W, 3)
        rgb_tensor = rgb_tensor.permute(0, 3, 1, 2) / 255.0  # (T, 3, H, W)

        thermal_tensor = torch.from_numpy(np.stack(thermal_frames)).float()  # (T, H, W)
        thermal_tensor = thermal_tensor.unsqueeze(1) / 255.0  # (T, 1, H, W)

        # 加载标注（使用中间帧的标注）
        target_frame = frames[len(frames) // 2]
        annotations = self._get_frame_annotations(seq_name, target_frame)

        # 构建目标
        target = {
            'boxes': torch.tensor(annotations['boxes'], dtype=torch.float32),
            'labels': torch.tensor(annotations['labels'], dtype=torch.long),
            'image_id': torch.tensor(annotations['image_id'], dtype=torch.long),
            'sequence': seq_name,
            'frame_id': target_frame
        }

        # 如果启用 tracking，生成 tracking_id 和计算 offset
        if self.tracking_config['enabled'] and self.split == 'train':
            try:
                from utils.tracking_generator import (
                    generate_tracking_ids,
                    compute_offset_from_tracking
                )
                
                # 收集所有帧的边界框和标签
                frames_boxes_list = []
                frames_labels_list = []
                
                for frame_id in frames:
                    frame_ann = self._get_frame_annotations(seq_name, frame_id)
                    frame_boxes = torch.tensor(frame_ann['boxes'], dtype=torch.float32)
                    frame_labels = torch.tensor(frame_ann['labels'], dtype=torch.long)
                    frames_boxes_list.append(frame_boxes)
                    frames_labels_list.append(frame_labels)
                
                # 生成 tracking_id
                frames_track_ids = generate_tracking_ids(
                    frames_boxes_list,
                    frames_labels_list,
                    iou_threshold=self.tracking_config['iou_threshold'],
                    distance_threshold=self.tracking_config['distance_threshold']
                )
                
                # 计算 offset
                # 🔥 修改：stride=8，feature_size = img_size // 8
                frames_offsets = compute_offset_from_tracking(
                    frames_boxes_list,
                    frames_track_ids,
                    feature_size=self.img_size // 8,  # stride=8 (640/8=80)
                    img_size=self.img_size
                )
                
                # 添加到 target
                target['frames_track_ids'] = frames_track_ids
                target['frames_offsets'] = frames_offsets
                
            except Exception as e:
                # 如果 tracking 失败，继续但不添加 tracking 信息
                print(f"Warning: Tracking failed for {seq_name}/{target_frame}: {e}")

        # 数据增强
        if self.transform:
            rgb_tensor, thermal_tensor, target = self.transform(rgb_tensor, thermal_tensor, target)

        return {
            'rgb': rgb_tensor,      # (T, 3, H, W)
            'thermal': thermal_tensor,  # (T, 1, H, W)
            'target': target
        }

    def _get_frame_annotations(self, seq_name: str, frame_id: str) -> Dict:
        """获取指定帧的标注"""
        # 构建图像ID（这里需要根据实际数据集调整）
        # 假设图像ID格式：序列名 + 帧ID
        img_id = f"{seq_name}_{frame_id}"

        # 尝试找到对应的COCO图像ID，并获取原始图像尺寸
        img_width = 640  # 默认值
        img_height = 512  # 默认值
        
        # 🔥 关键修复：必须匹配完整路径，而不是只匹配frame_id
        # 错误：img_info['file_name'].endswith(f"{frame_id}.jpg")
        #      会匹配到不同序列中相同frame_id的图像！
        # 正确：必须匹配 "{seq_name}/00/{frame_id}.jpg"
        target_file_name = f"{seq_name}/00/{frame_id}.jpg"
        
        if hasattr(self, 'coco_data_rgb'):
            for img_info in self.coco_data_rgb['images']:
                if img_info['file_name'] == target_file_name:
                    img_id = img_info['id']
                    img_width = img_info['width']
                    img_height = img_info['height']
                    break

        # 获取标注
        boxes = []
        labels = []

        if img_id in self.annotations:
            for ann in self.annotations[img_id]:
                bbox = ann['bbox']  # [x, y, w, h]
                category_id = ann['category_id']

                # 转换为 [x1, y1, x2, y2] 格式
                x1, y1, w, h = bbox
                x2 = x1 + w
                y2 = y1 + h

                # 🔥 关键修复：归一化必须基于原始图像尺寸，而非resize后的尺寸！
                # 
                # 错误理解：之前以为resize到640x640后，应该用640归一化
                # 正确理解：
                #   1. COCO标注是基于原始图像尺寸(640x512)的像素坐标
                #   2. 归一化应该基于原始尺寸：x/640, y/512
                #   3. 这样归一化坐标[0,1]表示在原始图像中的相对位置
                #   4. 训练时，无论resize到什么尺寸，归一化坐标都能正确映射
                # 
                # 例子：
                #   原始图像：640x512
                #   某物体在：y=256 (图像中间)
                #   归一化：y_norm = 256/512 = 0.5 ✅
                #   如果错误地用640：y_norm = 256/640 = 0.4 ❌ (错误！)
                #   resize到640x640后，使用y_norm=0.5 → y_pixel = 0.5*640 = 320 (仍在中间) ✅
                x1 = x1 / img_width   # 基于原始宽度
                y1 = y1 / img_height  # 基于原始高度 ⭐⭐⭐
                x2 = x2 / img_width   # 基于原始宽度
                y2 = y2 / img_height  # 基于原始高度 ⭐⭐⭐

                boxes.append([x1, y1, x2, y2])
                labels.append(category_id)

        return {
            'boxes': boxes,
            'labels': labels,
            'image_id': hash(img_id) % (2**31)  # 简化的图像ID
        }

    def get_class_names(self):
        """获取类别名称列表"""
        return self.CLASS_NAMES.copy()


def collate_fn(batch):
    """
    自定义批处理函数
    """
    rgb_tensors = []
    thermal_tensors = []
    targets = []

    for item in batch:
        rgb_tensors.append(item['rgb'])
        thermal_tensors.append(item['thermal'])
        targets.append(item['target'])

    # 堆叠图像张量
    rgb_batch = torch.stack(rgb_tensors, dim=0)  # (B, T, 3, H, W)
    thermal_batch = torch.stack(thermal_tensors, dim=0)  # (B, T, 1, H, W)

    return {
        'rgb': rgb_batch,
        'thermal': thermal_batch,
        'targets': targets
    }


# 测试代码
if __name__ == "__main__":
    # 测试数据集加载
    dataset = RGBTTinyCOCODataset(
        root_dir='/home/a7532/dataset/RGBT-Tiny',
        split='train',
        num_frames=5,
        img_size=640
    )

    print(f"Dataset size: {len(dataset)}")

    # 测试单个样本
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"RGB shape: {sample['rgb'].shape}")
        print(f"Thermal shape: {sample['thermal'].shape}")
        print(f"Target boxes: {len(sample['target']['boxes'])}")
        print(f"Target labels: {sample['target']['labels']}")