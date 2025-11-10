# OSFormer: One-Step Transformer for Infrared Video Small Object Detection

## 项目简介

本项目是对论文《OSFormer: One-Step Transformer for Infrared Video Small Object Detection》的完整 PyTorch 复现实现。

**复现作者**: 沈阳理工大学装备工程学院深度学习实验室  
**联系方式**: snowwind001@gmail.com  
**GitHub**: https://github.com/snow-wind-001/OSFormer

OSFormer 是一个专为红外视频小目标检测设计的单阶段 Transformer 模型，具有以下创新点：

1. **Cube Encoding**: 将视频序列编码为 4D cube 张量 (C, H, W, S)，同时捕获空间和时间信息
2. **Varied-Size Patch Attention (VPA)**: 可变尺寸 patch 注意力机制，适应不同尺度的小目标
3. **Doppler Adaptive Filter**: 基于 FFT 的自适应频域滤波器，增强运动目标特征
4. **Sequence Regression Head**: 序列回归头，同时输出多帧检测结果和轨迹关联

## 项目结构

```
osformer-rgbt/
├── models/                      # 模型组件
│   ├── __init__.py
│   ├── osformer.py             # 主模型
│   ├── cube_encoding.py        # Cube 编码模块
│   ├── vpa.py                  # Varied-Size Patch Attention
│   ├── doppler_filter.py       # Doppler 自适应滤波器
│   ├── seq_head.py             # 序列回归头
├── datasets/                    # 数据集加载
│   ├── __init__.py
│   ├── rgbt_tiny.py            # RGBT-Tiny 数据集
├── utils/                       # 工具函数
│   ├── __init__.py
│   ├── loss.py                 # 损失函数
│   ├── metrics.py              # 评估指标
├── configs/                     # 配置文件
│   └── default.yaml
├── train.py                     # 训练脚本
├── eval.py                      # 评估脚本
├── requirements.txt             # 依赖包
└── README.md                    # 项目说明
```

## 核心模块说明

### 1. Cube Encoding
- **输入**：视频序列 (T=5 帧)，每帧为 RGBT 图像
- **输出**：Cube 张量 (C=2, H, W, S=3)
  - C=0: RGB 灰度通道
  - C=1: 热红外通道
  - S: 采样帧数（从 T 帧中均匀采样）
- **关键操作**：RGB转灰度、时间采样、双模态融合

### 2. Varied-Size Patch Attention (VPA)
- **可变尺寸 patch 嵌入**，适应不同尺度目标
- **Token Mixer**：使用平均池化替代自注意力，降低计算复杂度
- **多阶段特征提取**：4个阶段，输出多尺度特征金字塔 F1~F4
- **特征维度**：[96, 192, 384, 768] 对应 [H/4, H/8, H/16, H/32]

### 3. Doppler Adaptive Filter
- **频域自适应滤波**，增强运动目标特征
- **FFT/IFFT 转换**：时空域 ↔ 频域转换
- **可学习滤波器**：高斯带通滤波器，参数可通过训练优化
- **自适应融合**：原始特征与滤波特征的加权融合

### 4. Feature Refinement Neck
- **FPN 风格融合**：多尺度特征上采样和融合
- **背景抑制机制**：注意力机制抑制背景响应，增强目标区域
- **特征精炼**：输出精炼的 F0 特征用于检测

### 5. Sequence Regression Head
- **多帧联合检测**和轨迹关联
- **Anchor-free 检测范式**：直接预测边界框
- **轻量卷积设计**：深度可分离卷积降低计算量
- **多任务输出**：分类、边界框、中心度、轨迹偏移

---

## 📊 网络结构详细配置

### 输入配置
- **输入帧数**: 5帧 (T=5)
- **采样帧数**: 3帧 (S=3)
- **图像尺寸**: 640×640
- **模态**: RGB + Thermal 双模态

### 特征提取网络层级配置

#### 1. Cube Encoding 模块
- **RGB转灰度**: 权重 [0.299, 0.587, 0.114]
- **归一化**: ImageNet标准化 (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
- **输出**: (B, 2, H, W, S) - 灰度通道 + 热红外通道

#### 2. Doppler Adaptive Filter (可选)
- **滤波器类型**: 自适应高斯带通滤波器
- **空间频率**: 中心频率 0.15，标准差 0.1
- **时间频率**: 标准差 0.2
- **融合权重**: 可学习 α=0.5, β=0.5
- **特征增强卷积**: Conv2d(2→32)→Conv2d(32→2) with Sigmoid

#### 3. VPA Encoder 多阶段配置

**Stage 1 (F1)**
- **输入通道**: 6 (2通道×3帧)
- **嵌入维度**: 96
- **Patch大小**: 4×4, 步长4
- **VPA Block数量**: 2
- **Token Mixer**: AvgPool1d(3×3) + Linear(96→96)
- **MLP**: Linear(96→384)→Linear(384→96)
- **输出特征图**: 160×160×96 (H/4, W/4)

**Stage 2 (F2)**
- **Patch Merging**: 2×2→1×1, 通道翻倍
- **嵌入维度**: 192
- **VPA Block数量**: 2
- **Token Mixer**: AvgPool1d(3×3) + Linear(192→192)
- **MLP**: Linear(192→768)→Linear(768→192)
- **输出特征图**: 80×80×192 (H/8, W/8)

**Stage 3 (F3)**
- **嵌入维度**: 384
- **VPA Block数量**: 6
- **Token Mixer**: AvgPool1d(3×3) + Linear(384→384)
- **MLP**: Linear(384→1536)→Linear(1536→384)
- **输出特征图**: 40×40×384 (H/16, W/16)

**Stage 4 (F4)**
- **嵌入维度**: 768
- **VPA Block数量**: 2
- **Token Mixer**: AvgPool1d(3×3) + Linear(768→768)
- **MLP**: Linear(768→3072)→Linear(3072→768)
- **输出特征图**: 20×20×768 (H/32, W/32)

#### 4. Feature Refinement Neck 模块
- **输入特征**: [F1, F2, F3, F4] = [96, 192, 384, 768]
- **背景抑制模块**:
  - 注意力分支: Conv2d(C→C/4)→Conv2d(C/4→C/4)→Conv2d(C/4→1)
  - 增强分支: Conv2d(C→C) with BatchNorm + ReLU
- **FPN融合**: 上采样 + 1×1卷积 + 3×3卷积
- **输出**: F0 = (B, 256, H/16, W/16) = (B, 256, 40, 40)

#### 5. Sequence Regression Head 检测头

**分类头**
- **轻量卷积**: LightConv(256→128)→LightConv(128→64)
- **分类预测**: Conv2d(64→num_classes) (默认7类)
- **激活**: Sigmoid

**边界框头**
- **轻量卷积**: LightConv(256→128)→LightConv(128→64)
- **边界框预测**: Conv2d(64→4) (l,t,r,b)
- **激活**: 无 (原始输出)

**中心度头**
- **轻量卷积**: LightConv(256→128)→LightConv(128→64)
- **中心度预测**: Conv2d(64→1)
- **激活**: Sigmoid

**偏移头 (Offset Head)**
- **轻量卷积**: LightConv(256→128)→LightConv(128→64)
- **偏移预测**: Conv2d(64→2) (dx, dy)
- **激活**: 无

### 总体参数量
- **基础嵌入维度**: 96
- **总VPA Blocks**: 12个 (2+2+6+2)
- **特征金字塔尺度**: 4个 (1/4, 1/8, 1/16, 1/32)
- **最终输出**: T帧检测结果，每帧包含分类、边界框、中心度、偏移预测

---

## 🔄 函数层面调用流程

### 主入口函数
**调用**: `OSFormer.forward(rgb_frames, thermal_frames)` (/models/osformer.py:126)

### 1. Cube Encoding 阶段
```
OSFormer.forward()
└── self.cube_encoder.forward()                      # /models/cube_encoding.py:66
    ├── rgb_to_gray() [T次调用]                      # /models/cube_encoding.py:52
    ├── 时间采样: self.sample_indices                # numpy.linspace 均匀采样
    └── 张量重组: torch.stack() + permute()
```
**数据流**: (B,5,3,640,640) + (B,5,1,640,640) → (B,2,640,640,3)

### 2. Doppler Adaptive Filter 阶段
```
└── self.doppler_filter.forward()                   # /models/doppler_filter.py:147
    ├── apply_fft_filter()                           # /models/doppler_filter.py:103
    │   ├── torch.fft.fft2() [空间FFT]
    │   ├── torch.fft.fft() [时间FFT]
    │   ├── 频域相乘: * self.filter_weights
    │   ├── torch.fft.ifft() + torch.fft.ifft2()
    ├── enhance_conv() [S次调用]                     # 特征增强卷积
    └── 自适应融合: α * original + β * filtered * weight_map
```

### 3. VPA Encoder 多阶段特征提取
```
└── self.vpa_encoder.forward()                      # /models/vpa.py:342
    ├── 张量重组: permute() + view()                 # (B,2,640,640,3) → (B,6,640,640)
    ├── self.patch_embed.forward()                  # /models/vpa.py:61
    │   ├── scale_pred()                             # 缩放图预测
    │   ├── proj() [Patch投影]                       # Conv2d(6→96, 4×4)
    │   └── LayerNorm(96)
    │
    └── 多阶段处理 [4个Stage]:
        ├── Stage 1 (96维, 2个VPABlocks)
        ├── PatchMerging() [下采样]
        ├── Stage 2 (192维, 2个VPABlocks)
        ├── Stage 3 (384维, 6个VPABlocks)
        └── Stage 4 (768维, 2个VPABlocks)
```
**输出特征**: [F1,F2,F3,F4] = [(B,96,160,160), (B,192,80,80), (B,384,40,40), (B,768,20,20)]

### 4. Feature Refinement Neck 阶段
```
└── self.neck.forward()                             # /models/neck.py:75
    ├── 特征金字塔处理: FPN风格上采样融合
    └── BackgroundSuppressionModule.forward()       # /models/neck.py:49
        ├── attention分支: 生成前景注意力图
        ├── enhance分支: 特征增强
        └── 残差连接: original + enhanced
```
**输出**: F0 = (B,256,40,40)

### 5. Sequence Regression Head 阶段
```
└── self.seq_head.forward()                         # /models/seq_head.py:170
    ├── 分类头: LightConv序列 + Conv2d(64→7)
    ├── 边界框头: LightConv序列 + Conv2d(128→4)
    ├── 中心度头: LightConv序列 + Conv2d(128→1)
    └── 偏移头: OffsetPredictor + Conv2d(64→2)
```
**最终输出**: List[Dict] [长度T=5]，每帧包含分类、边界框、中心度、偏移预测

这个设计采用渐进式下采样策略，通过VPA Blocks进行多层次特征提取，使用轻量级设计保持计算效率，同时通过多普勒滤波和背景抑制增强小目标检测能力。

## 数据集

支持 **RGBT-Tiny** 数据集，包含：
- 可见光图像 (.jpg)
- 热红外图像 (.tiff)
- 标注文件 (.txt): bbox + class + track_id

## 训练

```bash
# 激活环境
conda activate bottle

# 训练模型
python train.py --config configs/default.yaml

# 参数说明
# --lr: 学习率 (默认 1e-3)
# --batch_size: 批次大小 (默认 8)
# --num_epochs: 训练轮数 (默认 50)
# --img_size: 图像大小 (默认 640)
# --num_frames: 输入帧数 (默认 5)
# --sample_frames: 采样帧数 (默认 3)
```

## 评估

```bash
python eval.py --checkpoint checkpoints/best_model.pth --visualize
```

## 性能指标

- mAP50
- mAP50-95
- SAFit (Small Area Fit)

## 依赖环境

- Python >= 3.8
- PyTorch >= 1.12.0
- CUDA >= 11.3
- 详见 requirements.txt

## 引用

```bibtex
@article{osformer2024,
  title={OSFormer: One-Step Transformer for Infrared Video Small Object Detection},
  author={...},
  journal={...},
  year={2024}
}
```

## License

MIT License

python train_rgbb_tiny.py     --config ./configs/rgbt_tiny_config.yaml     --batch_size 16     --epochs 100     --lr 1e-4     --device cuda:0     --amp --resume best
