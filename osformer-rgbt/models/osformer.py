"""
OSFormer: One-Step Transformer for Infrared Video Small Object Detection
完整模型实现，集成所有模块
"""

import torch
import torch.nn as nn
from typing import List, Dict, Tuple

from .cube_encoding import CubeEncoding
from .vpa import VariedSizePatchAttention
from .doppler_filter import DopplerAdaptiveFilter
from .neck import FeatureRefinementNeck
from .seq_head import SequenceRegressionHead


class OSFormer(nn.Module):
    """
    OSFormer 主模型
    
    架构流程：
    1. Cube Encoding: 将视频序列编码为 4D cube (B, C, H, W, S)
    2. Doppler Filter: 频域自适应滤波增强运动目标
    3. VPA Encoder: 多尺度特征提取
    4. Sequence Head: 多帧检测和轨迹关联
    
    参数：
        num_frames (int): 输入视频帧数 T
        sample_frames (int): 采样帧数 S
        img_size (int): 图像尺寸
        num_classes (int): 类别数
        embed_dim (int): VPA 嵌入维度
        depths (List[int]): VPA 各阶段深度
        use_doppler (bool): 是否使用 Doppler 滤波
        anchor_free (bool): 是否使用 anchor-free 检测
    """
    
    def __init__(
        self,
        num_frames: int = 5,
        sample_frames: int = 3,
        img_size: int = 640,
        num_classes: int = 1,
        embed_dim: int = 96,
        depths: List[int] = [2, 2, 6, 2],
        use_doppler: bool = True,
        anchor_free: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_frames = num_frames
        self.sample_frames = sample_frames
        self.img_size = img_size
        self.num_classes = num_classes
        self.use_doppler = use_doppler
        
        # 1. Cube Encoding 模块
        self.cube_encoder = CubeEncoding(
            num_frames=num_frames,
            sample_frames=sample_frames,
            img_size=img_size,
            normalize=True
        )
        
        # 2. Doppler Adaptive Filter（可选）
        if use_doppler:
            self.doppler_filter = DopplerAdaptiveFilter(
                img_size=img_size,
                num_frames=sample_frames,
                learn_filter=True,
                filter_type='adaptive'
            )
        
        # 3. Varied-Size Patch Attention
        # 输入通道数 = cube 通道数 (2) * 采样帧数 (S)
        in_channels = 2 * sample_frames
        
        self.vpa_encoder = VariedSizePatchAttention(
            in_channels=in_channels,
            embed_dim=embed_dim,
            depths=depths,
            img_size=img_size,
            patch_size=4,
            drop_rate=dropout
        )
        
        # 计算多尺度特征的通道数
        # 假设 depths = [2, 2, 6, 2]，则通道数为 [96, 192, 384, 768]
        num_stages = len(depths)
        feature_dims = [embed_dim * (2 ** i) for i in range(num_stages)]
        
        # 4. Feature Refinement Neck (按论文添加)
        neck_out_channels = 256
        self.neck = FeatureRefinementNeck(
            in_channels_list=feature_dims,  # [96, 192, 384, 768]
            out_channels=neck_out_channels,
            use_background_suppression=True
        )
        
        # 5. Sequence Regression Head
        # 使用 Neck 输出的 F0 特征
        self.seq_head = SequenceRegressionHead(
            in_channels=neck_out_channels,  # 256
            num_classes=num_classes,
            num_frames=num_frames,
            anchor_free=anchor_free
        )
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        """初始化模型权重"""
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(
        self,
        rgb_frames: torch.Tensor,
        thermal_frames: torch.Tensor
    ) -> List[Dict[str, torch.Tensor]]:
        """
        前向传播（按论文流程）
        
        参数：
            rgb_frames: (B, T, 3, H, W) RGB 视频序列
            thermal_frames: (B, T, 1, H, W) 热红外视频序列
            
        返回：
            outputs: List of dict，长度为 T（帧数）
                每个 dict 包含：
                - 'cls': (B, num_classes, H', W') 分类预测
                - 'bbox': (B, 4, H', W') 边界框预测
                - 'centerness': (B, 1, H', W') 中心度（如果 anchor_free）
                - 'offset': (B, 2, H', W') 跨帧偏移（除最后一帧）
        """
        # 1. Cube Encoding
        cube = self.cube_encoder(rgb_frames, thermal_frames)  # (B, 2, H, W, S)
        
        # 2. Doppler Adaptive Filter（可选）
        if self.use_doppler:
            cube = self.doppler_filter(cube)  # (B, 2, H, W, S)
        
        # 3. VPA Encoder - 多尺度特征提取
        features = self.vpa_encoder(cube)  # List of (B, C_i, H_i, W_i): [F1, F2, F3, F4]
        
        # 4. Feature Refinement Neck - 特征精炼 + 背景抑制（按论文添加）
        F0 = self.neck(features)  # (B, 256, H/16, W/16)
        
        # 5. Sequence Regression Head - 检测头
        outputs = self.seq_head(F0)  # List of dict
        
        return outputs
    
    def get_loss(
        self,
        outputs: List[Dict[str, torch.Tensor]],
        targets: List[Dict[str, torch.Tensor]],
        loss_weights: Dict[str, float] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算损失
        
        参数：
            outputs: 模型输出
            targets: 真实标签
            loss_weights: 各损失项权重
            
        返回：
            total_loss: 总损失
            loss_dict: 各损失项字典
        """
        if loss_weights is None:
            loss_weights = {
                'cls': 1.0,
                'bbox': 5.0,
                'centerness': 1.0,
                'offset': 2.0
            }
        
        # 导入损失函数
        from ..utils.loss import compute_loss
        
        total_loss, loss_dict = compute_loss(
            outputs, targets, loss_weights
        )
        
        return total_loss, loss_dict


class OSFormerConfig:
    """OSFormer 配置类"""
    
    def __init__(self, **kwargs):
        # 模型配置
        self.num_frames = kwargs.get('num_frames', 5)
        self.sample_frames = kwargs.get('sample_frames', 3)
        self.img_size = kwargs.get('img_size', 640)
        self.num_classes = kwargs.get('num_classes', 1)
        self.embed_dim = kwargs.get('embed_dim', 96)
        self.depths = kwargs.get('depths', [2, 2, 6, 2])
        self.use_doppler = kwargs.get('use_doppler', True)
        self.anchor_free = kwargs.get('anchor_free', True)
        self.dropout = kwargs.get('dropout', 0.1)
        
        # 训练配置
        self.lr = kwargs.get('lr', 1e-3)
        self.weight_decay = kwargs.get('weight_decay', 0.05)
        self.batch_size = kwargs.get('batch_size', 8)
        self.num_epochs = kwargs.get('num_epochs', 50)
        
        # 损失权重
        self.loss_weights = kwargs.get('loss_weights', {
            'cls': 1.0,
            'bbox': 5.0,
            'centerness': 1.0,
            'offset': 2.0
        })
    
    def to_dict(self):
        """转换为字典"""
        return {
            'num_frames': self.num_frames,
            'sample_frames': self.sample_frames,
            'img_size': self.img_size,
            'num_classes': self.num_classes,
            'embed_dim': self.embed_dim,
            'depths': self.depths,
            'use_doppler': self.use_doppler,
            'anchor_free': self.anchor_free,
            'dropout': self.dropout,
            'lr': self.lr,
            'weight_decay': self.weight_decay,
            'batch_size': self.batch_size,
            'num_epochs': self.num_epochs,
            'loss_weights': self.loss_weights
        }
    
    @classmethod
    def from_dict(cls, config_dict):
        """从字典创建配置"""
        return cls(**config_dict)


def build_osformer(config: OSFormerConfig = None, **kwargs) -> OSFormer:
    """
    构建 OSFormer 模型
    
    参数：
        config: 模型配置（可选）
        **kwargs: 直接传递的配置参数（如果 config 为 None）
        
    返回：
        model: OSFormer 模型
    """
    if config is None:
        # 如果没有提供 config，从 kwargs 创建
        if kwargs:
            config = OSFormerConfig(**kwargs)
        else:
            config = OSFormerConfig()
    
    model = OSFormer(
        num_frames=config.num_frames,
        sample_frames=config.sample_frames,
        img_size=config.img_size,
        num_classes=config.num_classes,
        embed_dim=config.embed_dim,
        depths=config.depths,
        use_doppler=config.use_doppler,
        anchor_free=config.anchor_free,
        dropout=config.dropout
    )
    
    return model


if __name__ == "__main__":
    # 测试代码
    print("Testing OSFormer...")
    
    # 创建配置
    config = OSFormerConfig(
        num_frames=5,
        sample_frames=3,
        img_size=640,
        num_classes=1,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        use_doppler=True
    )
    
    # 构建模型
    model = build_osformer(config)
    
    # 模拟输入
    B, T, H, W = 2, 5, 640, 640
    rgb_frames = torch.randn(B, T, 3, H, W)
    thermal_frames = torch.randn(B, T, 1, H, W)
    
    print(f"输入:")
    print(f"  RGB: {rgb_frames.shape}")
    print(f"  Thermal: {thermal_frames.shape}")
    
    # 前向传播
    with torch.no_grad():
        outputs = model(rgb_frames, thermal_frames)
    
    print(f"\n输出（每帧预测）:")
    for t, output in enumerate(outputs):
        print(f"  Frame {t}:")
        for key, val in output.items():
            print(f"    {key}: {val.shape}")
    
    # 计算参数量
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n模型统计:")
    print(f"  总参数量: {num_params / 1e6:.2f}M")
    print(f"  可训练参数: {num_trainable / 1e6:.2f}M")
    
    print("\n✓ OSFormer 测试通过！")

