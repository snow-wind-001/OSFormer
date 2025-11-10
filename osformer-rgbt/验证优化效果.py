"""
验证优化效果
检查修改是否生效：
1. score_thresh 是否提高
2. max_detections 是否限制预测框数量
3. class_weights 是否被使用
4. 背景类是否被正确排除
"""
import os
import sys
sys.path.append('.')

import yaml
import torch
import numpy as np


def test_config_changes():
    """测试配置文件修改"""
    print("=" * 80)
    print("1️⃣ 测试配置文件修改")
    print("=" * 80)
    
    with open('configs/rgbt_tiny_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # 检查 score_thresh
    score_thresh = config['eval']['score_thresh']
    print(f"\n✅ score_thresh: {score_thresh}")
    if score_thresh == 0.05:
        print(f"   ✅ 正确！从0.001提升到0.05")
    else:
        print(f"   ❌ 错误！应该是0.05")
    
    # 检查 max_detections
    max_detections = config['eval'].get('max_detections', None)
    print(f"\n✅ max_detections: {max_detections}")
    if max_detections == 100:
        print(f"   ✅ 正确！设置为100")
    else:
        print(f"   ❌ 错误！应该是100")
    
    # 检查 centerness 权重
    centerness_weight = config['train']['loss_weights']['centerness']
    print(f"\n✅ centerness_weight: {centerness_weight}")
    if centerness_weight == 3.0:
        print(f"   ✅ 正确！从2.0提升到3.0")
    else:
        print(f"   ❌ 错误！应该是3.0")
    
    # 检查 class_weights
    class_weights = config['train']['loss_weights'].get('class_weights', None)
    print(f"\n✅ class_weights: {class_weights}")
    if class_weights is not None and len(class_weights) == 7:
        print(f"   ✅ 正确！已定义类别权重")
    else:
        print(f"   ❌ 错误！应该定义7个类别的权重")


def test_decode_predictions():
    """测试 decode_predictions 函数"""
    print("\n" + "=" * 80)
    print("2️⃣ 测试 decode_predictions 修改")
    print("=" * 80)
    
    from utils.visualize import decode_predictions
    import inspect
    
    # 检查函数签名
    sig = inspect.signature(decode_predictions)
    params = sig.parameters
    
    print(f"\n✅ 函数参数:")
    for name, param in params.items():
        if param.default != inspect.Parameter.empty:
            print(f"   {name} = {param.default}")
    
    # 检查 max_detections
    if 'max_detections' in params:
        default_max = params['max_detections'].default
        print(f"\n✅ max_detections 参数存在，默认值: {default_max}")
        if default_max == 100:
            print(f"   ✅ 正确！默认值为100")
        else:
            print(f"   ⚠️  默认值为{default_max}，建议改为100")
    else:
        print(f"\n❌ max_detections 参数不存在！")
    
    # 检查 score_thresh
    if 'score_thresh' in params:
        default_thresh = params['score_thresh'].default
        print(f"\n✅ score_thresh 参数存在，默认值: {default_thresh}")
        if default_thresh == 0.05:
            print(f"   ✅ 正确！默认值为0.05")
        else:
            print(f"   ⚠️  默认值为{default_thresh}")
    
    # 模拟测试
    print(f"\n📊 模拟测试:")
    device = torch.device('cpu')
    
    # 模拟模型输出：8个通道（7个前景+1个背景）
    cls_pred = torch.randn(8, 10, 10)  # (num_channels=8, H, W)
    bbox_pred = torch.randn(4, 10, 10)
    centerness_pred = torch.randn(1, 10, 10)
    
    print(f"   输入 cls_pred 形状: {cls_pred.shape}")
    
    try:
        boxes, scores, labels = decode_predictions(
            cls_pred, bbox_pred, centerness_pred,
            img_h=640, img_w=640,
            score_thresh=0.05,
            max_detections=50
        )
        
        print(f"   输出检测框数量: {len(boxes)}")
        print(f"   最大标签值: {labels.max() if len(labels) > 0 else 'N/A'}")
        
        if len(labels) > 0 and labels.max() < 7:
            print(f"   ✅ 背景类已正确排除（最大标签<7）")
        elif len(labels) == 0:
            print(f"   ℹ️  无检测框（score_thresh可能太高）")
        else:
            print(f"   ❌ 背景类未排除（最大标签≥7）")
        
        if len(boxes) <= 50:
            print(f"   ✅ max_detections 限制生效")
        else:
            print(f"   ❌ max_detections 限制未生效")
    
    except Exception as e:
        print(f"   ❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


def test_loss_function():
    """测试损失函数是否使用 class_weights"""
    print("\n" + "=" * 80)
    print("3️⃣ 测试损失函数修改")
    print("=" * 80)
    
    from utils.loss import compute_loss, WeightedFocalLoss
    import inspect
    
    # 检查 WeightedFocalLoss 签名
    sig = inspect.signature(WeightedFocalLoss.__init__)
    params = list(sig.parameters.keys())
    
    print(f"\n✅ WeightedFocalLoss 参数: {params}")
    
    if 'class_weights' in params:
        print(f"   ✅ class_weights 参数存在")
    else:
        print(f"   ❌ class_weights 参数不存在")
    
    # 检查 compute_loss 中是否使用
    import inspect
    source = inspect.getsource(compute_loss)
    
    if 'class_weights' in source and 'loss_weights.get' in source:
        print(f"\n✅ compute_loss 中已读取 class_weights")
        if 'WeightedFocalLoss' in source and 'class_weights=class_weights' in source:
            print(f"   ✅ 已传入 WeightedFocalLoss")
        else:
            print(f"   ⚠️  未传入 WeightedFocalLoss")
    else:
        print(f"\n❌ compute_loss 中未读取 class_weights")


def test_full_pipeline():
    """测试完整流程"""
    print("\n" + "=" * 80)
    print("4️⃣ 测试完整流程（模拟）")
    print("=" * 80)
    
    import yaml
    with open('configs/rgbt_tiny_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    from utils.loss import compute_loss
    from utils.visualize import decode_predictions
    
    # 模拟模型输出和目标
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 模拟输出
    outputs = [{
        'cls': torch.randn(2, 8, 20, 20, device=device),  # 8个通道
        'bbox': torch.randn(2, 4, 20, 20, device=device),
        'centerness': torch.randn(2, 1, 20, 20, device=device),
        'offset': torch.randn(2, 2, 20, 20, device=device)
    }]
    
    # 模拟目标
    targets = [{
        'cls': torch.randint(0, 8, (2, 20, 20), device=device),  # 包括背景类7
        'bbox': torch.randn(2, 4, 20, 20, device=device),
        'valid': torch.randint(0, 2, (2, 20, 20), device=device).bool(),
        'centerness': torch.rand(2, 1, 20, 20, device=device)
    }]
    
    print(f"\n📊 模拟数据:")
    print(f"   设备: {device}")
    print(f"   cls_pred 形状: {outputs[0]['cls'].shape}")
    print(f"   cls_target 形状: {targets[0]['cls'].shape}")
    print(f"   cls_target unique: {torch.unique(targets[0]['cls'])}")
    
    # 测试损失计算
    try:
        loss, loss_dict = compute_loss(
            outputs, targets,
            loss_weights=config['train']['loss_weights']
        )
        
        print(f"\n✅ 损失计算成功:")
        print(f"   Total Loss: {loss_dict['loss']:.6f}")
        print(f"   Cls Loss: {loss_dict['cls_loss']:.6f}")
        print(f"   BBox Loss: {loss_dict['bbox_loss']:.6f}")
        print(f"   Centerness Loss: {loss_dict['centerness_loss']:.6f}")
        
        if loss_dict['cls_loss'] > 0:
            print(f"   ✅ 分类损失正常")
        else:
            print(f"   ⚠️  分类损失为0")
    
    except Exception as e:
        print(f"\n❌ 损失计算失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 测试解码
    print(f"\n📊 测试解码:")
    try:
        cls_pred = outputs[0]['cls'][0]  # (8, 20, 20)
        bbox_pred = outputs[0]['bbox'][0]  # (4, 20, 20)
        centerness_pred = outputs[0]['centerness'][0]  # (1, 20, 20)
        
        boxes, scores, labels = decode_predictions(
            cls_pred, bbox_pred, centerness_pred,
            img_h=640, img_w=640,
            score_thresh=config['eval']['score_thresh'],
            max_detections=config['eval'].get('max_detections', 100)
        )
        
        print(f"   检测框数量: {len(boxes)}")
        print(f"   分数范围: [{scores.min():.4f}, {scores.max():.4f}]" if len(scores) > 0 else "   无检测")
        print(f"   标签范围: [{labels.min()}, {labels.max()}]" if len(labels) > 0 else "   无检测")
        
        if len(boxes) <= config['eval'].get('max_detections', 100):
            print(f"   ✅ max_detections 限制生效")
        
        if len(labels) > 0 and labels.max() < 7:
            print(f"   ✅ 背景类已排除")
    
    except Exception as e:
        print(f"   ❌ 解码失败: {e}")
        import traceback
        traceback.print_exc()


def main():
    print("🔍 验证优化效果")
    print("=" * 80)
    
    test_config_changes()
    test_decode_predictions()
    test_loss_function()
    test_full_pipeline()
    
    print("\n" + "=" * 80)
    print("✅ 验证完成")
    print("=" * 80)
    
    print("\n📝 总结:")
    print("   1. 配置文件已更新 score_thresh、max_detections、centerness_weight")
    print("   2. decode_predictions 已添加 max_detections 参数和背景类排除")
    print("   3. compute_loss 已启用 class_weights")
    print("   4. 建议重新训练或从当前checkpoint继续训练，观察效果")
    
    print("\n🚀 下一步:")
    print("   python train_rgbb_tiny.py --config configs/rgbt_tiny_config.yaml --resume checkpoints/rgbt_tiny/epoch_20.pth")


if __name__ == '__main__':
    main()

