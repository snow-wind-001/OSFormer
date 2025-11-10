"""
改进版GT框可视化
按类别和序列分组，检查不同类别、不同数据流的GT标注准确性
"""
import torch
import yaml
import numpy as np
import cv2
import os
import sys
sys.path.append('.')

from datasets.rgbt_tiny_coco import RGBTTinyCOCODataset
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


def analyze_dataset_distribution(dataset, max_samples=1000):
    """
    分析数据集的类别和序列分布
    """
    print("=" * 80)
    print("📊 分析数据集分布")
    print("=" * 80)
    
    category_sequences = defaultdict(set)  # 类别 -> 包含该类别的序列集合
    sequence_categories = defaultdict(set)  # 序列 -> 包含的类别集合
    category_counts = Counter()  # 类别 -> 样本数
    sequence_counts = Counter()  # 序列 -> 样本数
    
    print(f"\n🔍 扫描前{max_samples}个样本...")
    
    for idx in range(min(max_samples, len(dataset))):
        sample = dataset[idx]
        target = sample['target']
        
        seq_name = target['sequence']
        labels = target['labels']
        
        sequence_counts[seq_name] += 1
        
        for label in labels:
            label_id = label.item()
            category_counts[label_id] += 1
            category_sequences[label_id].add(seq_name)
            sequence_categories[seq_name].add(label_id)
    
    # 打印统计
    print(f"\n1️⃣ 类别分布:")
    print(f"   总类别数: {len(category_counts)}/{len(dataset.CLASS_NAMES)}")
    
    for label_id in sorted(category_counts.keys()):
        if label_id < len(dataset.CLASS_NAMES):
            class_name = dataset.CLASS_NAMES[label_id]
        else:
            class_name = f"Unknown({label_id})"
        
        count = category_counts[label_id]
        num_seqs = len(category_sequences[label_id])
        
        print(f"\n   {class_name} (ID={label_id}):")
        print(f"      - 目标数量: {count}")
        print(f"      - 出现在 {num_seqs} 个序列中")
        print(f"      - 序列示例: {list(category_sequences[label_id])[:5]}")
    
    print(f"\n2️⃣ 序列分布:")
    print(f"   总序列数: {len(sequence_counts)}")
    print(f"\n   Top 10序列（按样本数）:")
    
    for seq_name, count in sequence_counts.most_common(10):
        cats = sequence_categories[seq_name]
        cat_names = [dataset.CLASS_NAMES[cid] if cid < len(dataset.CLASS_NAMES) else f"Unknown({cid})" 
                     for cid in sorted(cats)]
        print(f"      {seq_name}: {count} 样本, 类别: {', '.join(cat_names)}")
    
    return category_sequences, sequence_categories


def visualize_by_category_and_sequence(dataset, category_sequences, 
                                       samples_per_category=3, 
                                       output_dir='gt_visualization_by_class'):
    """
    按类别和序列分组可视化GT框
    """
    print("\n" + "=" * 80)
    print("🖼️  按类别和序列分组可视化GT框")
    print("=" * 80)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 定义颜色（每个类别不同颜色）
    colors = {
        0: (0, 0, 255),     # ship - 红色
        1: (0, 255, 0),     # car - 绿色
        2: (255, 0, 0),     # cyclist - 蓝色
        3: (255, 255, 0),   # pedestrian - 青色
        4: (255, 0, 255),   # bus - 品红
        5: (0, 255, 255),   # drone - 黄色
        6: (128, 0, 255),   # plane - 紫色
    }
    
    # 为每个类别创建子目录
    for label_id in sorted(category_sequences.keys()):
        if label_id >= len(dataset.CLASS_NAMES):
            continue
        
        class_name = dataset.CLASS_NAMES[label_id]
        class_dir = os.path.join(output_dir, f'{label_id}_{class_name}')
        os.makedirs(class_dir, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"类别: {class_name} (ID={label_id})")
        print(f"{'='*60}")
        
        sequences_with_class = list(category_sequences[label_id])
        print(f"   包含该类别的序列数: {len(sequences_with_class)}")
        
        # 从不同序列中各选几个样本
        visualized_count = 0
        
        for seq_name in sequences_with_class:
            if visualized_count >= samples_per_category:
                break
            
            print(f"\n   📂 序列: {seq_name}")
            
            # 从该序列中找包含该类别的样本
            found_samples = []
            for idx in range(len(dataset)):
                sample = dataset[idx]
                target = sample['target']
                
                if target['sequence'] != seq_name:
                    continue
                
                # 检查是否包含目标类别
                if label_id in target['labels']:
                    found_samples.append((idx, sample, target))
                    if len(found_samples) >= 2:  # 每个序列最多取2个样本
                        break
            
            if not found_samples:
                continue
            
            # 可视化找到的样本
            for sample_idx, sample, target in found_samples:
                try:
                    # 获取RGB图像
                    rgb_tensor = sample['rgb']
                    mid_frame = len(rgb_tensor) // 2
                    img = rgb_tensor[mid_frame].permute(1, 2, 0).numpy()
                    img = (img * 255).astype(np.uint8)
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    
                    H, W = img.shape[:2]
                    
                    # 获取GT
                    boxes = target['boxes']
                    labels = target['labels']
                    frame_id = target['frame_id']
                    
                    print(f"      样本 {sample_idx}: Frame {frame_id}, {len(boxes)} 个目标")
                    
                    # 创建可视化
                    img_vis = img.copy()
                    
                    # 统计该样本中各类别的数量
                    label_counts = Counter([l.item() for l in labels])
                    
                    # 绘制所有GT框
                    for i, (box, label) in enumerate(zip(boxes, labels)):
                        label_id_curr = label.item()
                        if label_id_curr < len(dataset.CLASS_NAMES):
                            class_name_curr = dataset.CLASS_NAMES[label_id_curr]
                        else:
                            class_name_curr = f"Unknown({label_id_curr})"
                        
                        color = colors.get(label_id_curr, (128, 128, 128))
                        
                        # 转换到像素坐标
                        x1 = int(box[0] * W)
                        y1 = int(box[1] * H)
                        x2 = int(box[2] * W)
                        y2 = int(box[3] * H)
                        
                        # 如果是目标类别，使用粗线
                        thickness = 4 if label_id_curr == label_id else 2
                        
                        # 绘制矩形框
                        cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, thickness)
                        
                        # 绘制标签
                        label_text = f"{class_name_curr}"
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale = 0.6
                        text_thickness = 2
                        (text_w, text_h), _ = cv2.getTextSize(label_text, font, font_scale, text_thickness)
                        
                        # 标签背景
                        cv2.rectangle(img_vis, (x1, y1 - text_h - 10), (x1 + text_w + 10, y1), color, -1)
                        
                        # 标签文字
                        cv2.putText(img_vis, label_text, (x1 + 5, y1 - 5), 
                                   font, font_scale, (255, 255, 255), text_thickness)
                    
                    # 添加标题信息
                    title = f"Seq: {seq_name}, Frame: {frame_id}"
                    cv2.putText(img_vis, title, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                    # 添加类别统计
                    y_offset = 60
                    for lid, cnt in sorted(label_counts.items()):
                        if lid < len(dataset.CLASS_NAMES):
                            cname = dataset.CLASS_NAMES[lid]
                        else:
                            cname = f"Unknown({lid})"
                        stat_text = f"{cname}: {cnt}"
                        cv2.putText(img_vis, stat_text, (10, y_offset), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors.get(lid, (255, 255, 255)), 2)
                        y_offset += 25
                    
                    # 保存
                    output_path = os.path.join(
                        class_dir, 
                        f'{seq_name}_{frame_id}_sample{sample_idx:04d}.jpg'
                    )
                    
                    # 保存对比图（原图 | 标注图）
                    comparison = np.hstack([img, img_vis])
                    cv2.imwrite(output_path, comparison)
                    
                    print(f"         ✅ 已保存: {output_path}")
                    
                    visualized_count += 1
                    
                except Exception as e:
                    print(f"         ❌ 处理失败: {e}")
    
    print(f"\n{'='*80}")
    print(f"✅ 可视化完成！")
    print(f"📁 输出目录: {output_dir}/")
    print(f"{'='*80}")


def create_summary_report(category_sequences, sequence_categories, dataset, output_dir):
    """
    创建可视化汇总报告
    """
    report_path = os.path.join(output_dir, 'summary_report.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("GT框可视化汇总报告\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("1️⃣ 数据集信息:\n")
        f.write(f"   - 总类别数: {len(dataset.CLASS_NAMES)}\n")
        f.write(f"   - 总样本数: {len(dataset)}\n")
        f.write(f"   - 总序列数: {len(sequence_categories)}\n\n")
        
        f.write("2️⃣ 各类别统计:\n\n")
        for label_id in range(len(dataset.CLASS_NAMES)):
            class_name = dataset.CLASS_NAMES[label_id]
            num_seqs = len(category_sequences.get(label_id, []))
            
            f.write(f"   {class_name} (ID={label_id}):\n")
            f.write(f"      - 出现在 {num_seqs} 个序列中\n")
            
            if num_seqs > 0:
                seqs = list(category_sequences[label_id])[:10]
                f.write(f"      - 序列示例: {', '.join(seqs)}\n")
                f.write(f"      - 可视化目录: {output_dir}/{label_id}_{class_name}/\n")
            else:
                f.write(f"      - ⚠️  该类别未出现在前1000个样本中\n")
            f.write("\n")
        
        f.write("3️⃣ 检查要点:\n\n")
        f.write("   对于每个类别的可视化图片，请检查:\n")
        f.write("   1. GT框是否在正确的物体上\n")
        f.write("   2. 框的位置是否准确（不要太偏）\n")
        f.write("   3. 框的大小是否合理\n")
        f.write("   4. 类别标签是否正确\n\n")
        
        f.write("4️⃣ 常见问题:\n\n")
        f.write("   如果发现GT框不准确，可能的原因:\n")
        f.write("   1. COCO标注文件本身有误\n")
        f.write("   2. 坐标归一化计算错误（特别是宽高不同的图像）\n")
        f.write("   3. 坐标系统不匹配（pixel vs normalized, xywh vs xyxy）\n")
        f.write("   4. 图像resize导致的坐标偏移\n\n")
        
        f.write("=" * 80 + "\n")
    
    print(f"\n📝 已生成汇总报告: {report_path}")


def main():
    print("🚀 开始按类别和序列分组可视化GT框")
    print()
    
    # 加载配置
    with open('configs/rgbt_tiny_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # 创建数据集
    print("📦 加载数据集...")
    dataset = RGBTTinyCOCODataset(
        root_dir=config['data']['root_dir'],
        split='train',
        img_size=config['model']['img_size'],
        num_frames=config['model']['num_frames'],
        frame_interval=config['model'].get('frame_interval', 1),
        modality=config['data']['modality']
    )
    
    # 分析分布
    category_sequences, sequence_categories = analyze_dataset_distribution(dataset, max_samples=1000)
    
    # 按类别和序列可视化
    output_dir = 'gt_visualization_by_class'
    visualize_by_category_and_sequence(
        dataset, 
        category_sequences, 
        samples_per_category=10,  # 每个类别可视化10个样本
        output_dir=output_dir
    )
    
    # 生成汇总报告
    create_summary_report(category_sequences, sequence_categories, dataset, output_dir)
    
    print("\n" + "=" * 80)
    print("✅ 所有任务完成！")
    print("=" * 80)
    print("\n💡 下一步:")
    print(f"   1. 查看 {output_dir}/ 目录")
    print(f"   2. 每个类别有单独的子目录")
    print(f"   3. 检查不同类别、不同序列的GT框是否准确")
    print(f"   4. 阅读 {output_dir}/summary_report.txt 获取详细信息")
    print("=" * 80)


if __name__ == '__main__':
    main()

