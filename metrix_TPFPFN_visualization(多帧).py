import os
import pandas as pd
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import numpy as np


def calculate_iou(box1, box2):
    """
    计算两个边界框的交并比（IoU）
    :param box1: 边界框1，格式为[x_min, y_min, x_max, y_max]
    :param box2: 边界框2，格式为[x_min, y_min, x_max, y_max]
    :return: 两个边界框的IoU
    """
    # 计算交集面积
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2

    x_inter_min = max(x1_min, x2_min)
    y_inter_min = max(y1_min, y2_min)
    x_inter_max = min(x1_max, x2_max)
    y_inter_max = min(y1_max, y2_max)
    inter_area = max(0, x_inter_max - x_inter_min) * max(0, y_inter_max - y_inter_min)

    # 计算并集面积
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area

    # 计算IoU
    iou = inter_area / union_area if union_area != 0 else 0
    return iou


def load_predicted_boxes(file_path, conf_threshold=0.5):
    """
    从预测文件中加载边界框信息
    格式：target 0.8647 410 243 498 291
    """
    boxes = []
    if os.path.exists(file_path):
        with open(file_path, 'r') as file:
            for line in file:
                parts = line.strip().split()
                if len(parts) >= 6:  # 确保有足够的字段
                    confidence = float(parts[1])
                    if confidence >= conf_threshold:
                        # 转换为 [x_min, y_min, x_max, y_max] 格式
                        box = list(map(float, parts[2:6]))
                        boxes.append(box)
    return boxes


def load_ground_truth_boxes(file_path):
    """
    从真实标签文件中加载边界框信息
    格式：target 332 271 344 279
    """
    boxes = []
    if os.path.exists(file_path):
        with open(file_path, 'r') as file:
            for line in file:
                parts = line.strip().split()
                if len(parts) >= 5:  # 确保有足够的字段
                    # 转换为 [x_min, y_min, x_max, y_max] 格式
                    box = list(map(float, parts[1:5]))
                    boxes.append(box)
    return boxes


def get_image_size(image_path):
    """获取图像尺寸"""
    if os.path.exists(image_path):
        with Image.open(image_path) as img:
            return img.size  # (width, height)
    return None


def extract_sequence_name(filename):
    """从文件名中提取序列名称"""
    # 假设文件名格式为：序列名_帧号.txt 或 序列名_帧号.jpg
    base_name = os.path.splitext(filename)[0]

    # 查找最后一个下划线或连字符
    for separator in ['_', '-']:
        if separator in base_name:
            parts = base_name.rsplit(separator, 1)
            if parts[1].isdigit():  # 检查第二部分是否为数字
                return parts[0]

    # 如果没有找到分隔符，返回整个文件名（不含扩展名）
    return base_name


def evaluate_predictions(image_base_dir, gt_dir, pred_dir, output_base_dir, conf_threshold=0.5,
                         visualize_sequence=True):
    """
    评估预测结果并生成3D图
    """
    # 获取所有真实标签文件
    gt_files = [f for f in os.listdir(gt_dir) if f.endswith('.txt')]

    # 按序列分组文件
    sequences = {}
    for gt_file in gt_files:
        seq_name = extract_sequence_name(gt_file)
        if seq_name not in sequences:
            sequences[seq_name] = {'gt_files': [], 'pred_files': [], 'image_files': []}

        sequences[seq_name]['gt_files'].append(gt_file)

        # 查找对应的预测文件
        pred_file = gt_file  # 假设同名文件
        sequences[seq_name]['pred_files'].append(pred_file)

        # 查找对应的图像文件
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_file = None
        for ext in image_extensions:
            potential_file = os.path.splitext(gt_file)[0] + ext
            if os.path.exists(os.path.join(image_base_dir, potential_file)):
                image_file = potential_file
                break

        if image_file:
            sequences[seq_name]['image_files'].append(image_file)

    # 为每个序列创建结果文件夹
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)

    # 存储所有序列的结果
    all_results = []

    # 处理每个序列
    for seq_name, files in sequences.items():
        print(f"处理序列: {seq_name}")

        # 创建序列的输出目录
        seq_output_dir = os.path.join(output_base_dir, seq_name)
        if not os.path.exists(seq_output_dir):
            os.makedirs(seq_output_dir)

        # 准备3D图数据
        if visualize_sequence:
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(111, projection='3d')

            # 存储散点数据
            tp_x, tp_y, tp_z = [], [], []
            fp_x, fp_y, fp_z = [], [], []
            fn_x, fn_y, fn_z = [], [], []

        seq_results = {'TP': 0, 'FP': 0, 'FN': 0}

        # 按帧号排序（假设文件名包含帧号）
        sorted_files = sorted(zip(files['gt_files'], files['pred_files'], files['image_files']),
                              key=lambda x: int(''.join(filter(str.isdigit, x[0])) or '0'))

        # 处理每帧
        for frame_idx, (gt_file, pred_file, image_file) in enumerate(sorted_files):
            gt_path = os.path.join(gt_dir, gt_file)
            pred_path = os.path.join(pred_dir, pred_file)
            image_path = os.path.join(image_base_dir, image_file) if image_file else None

            # 加载边界框
            gt_boxes = load_ground_truth_boxes(gt_path)
            pred_boxes = load_predicted_boxes(pred_path, conf_threshold)

            # 获取图像尺寸用于坐标归一化（如果需要）
            img_size = get_image_size(image_path) if image_path else (640, 512)  # 默认尺寸

            # 匹配边界框
            matched_pred = [False] * len(pred_boxes)
            matched_gt = [False] * len(gt_boxes)

            # 遍历真实框寻找匹配
            for i, gt_box in enumerate(gt_boxes):
                best_iou = 0
                best_idx = -1

                for j, pred_box in enumerate(pred_boxes):
                    if matched_pred[j]:
                        continue

                    iou = calculate_iou(gt_box, pred_box)
                    if iou > best_iou and iou >= 0.5:
                        best_iou = iou
                        best_idx = j

                if best_idx != -1:
                    seq_results['TP'] += 1
                    matched_gt[i] = True
                    matched_pred[best_idx] = True

                    # 记录TP坐标
                    if visualize_sequence:
                        center_x = (pred_boxes[best_idx][0] + pred_boxes[best_idx][2]) / 2
                        center_y = (pred_boxes[best_idx][1] + pred_boxes[best_idx][3]) / 2
                        tp_x.append(frame_idx)
                        tp_y.append(center_x)
                        tp_z.append(center_y)

            # 统计FP和FN
            for j, is_matched in enumerate(matched_pred):
                if not is_matched:
                    seq_results['FP'] += 1
                    # 记录FP坐标
                    if visualize_sequence:
                        center_x = (pred_boxes[j][0] + pred_boxes[j][2]) / 2
                        center_y = (pred_boxes[j][1] + pred_boxes[j][3]) / 2
                        fp_x.append(frame_idx)
                        fp_y.append(center_x)
                        fp_z.append(center_y)

            for i, is_matched in enumerate(matched_gt):
                if not is_matched:
                    seq_results['FN'] += 1
                    # 记录FN坐标
                    if visualize_sequence:
                        center_x = (gt_boxes[i][0] + gt_boxes[i][2]) / 2
                        center_y = (gt_boxes[i][1] + gt_boxes[i][3]) / 2
                        fn_x.append(frame_idx)
                        fn_y.append(center_x)
                        fn_z.append(center_y)

        # 计算序列指标
        P = seq_results['TP'] / (seq_results['TP'] + seq_results['FP']) if (seq_results['TP'] + seq_results[
            'FP']) > 0 else 0
        R = seq_results['TP'] / (seq_results['TP'] + seq_results['FN']) if (seq_results['TP'] + seq_results[
            'FN']) > 0 else 0
        F1 = 2 * P * R / (P + R) if (P + R) > 0 else 0

        # 保存序列结果
        seq_result_data = {
            '序列': seq_name,
            'TP': seq_results['TP'],
            'FP': seq_results['FP'],
            'FN': seq_results['FN'],
            'Precision': P,
            'Recall': R,
            'F1': F1
        }
        all_results.append(seq_result_data)

        # 生成3D图
        if visualize_sequence:
            # 绘制散点
            if tp_x:
                ax.scatter(tp_x, tp_y, tp_z, c='green', marker='o', label='TP', alpha=0.6, s=20)
            if fp_x:
                ax.scatter(fp_x, fp_y, fp_z, c='yello', marker='^', label='FP', alpha=0.6, s=20)
            if fn_x:
                ax.scatter(fn_x, fn_y, fn_z, c='blue', marker='x', label='FN', alpha=0.6, s=20)

            # 设置坐标轴
            ax.set_xlabel('Frame Index')
            ax.set_ylabel('Image Width')
            ax.set_zlabel('Image Height')
            ax.set_title(f'Detection Results - Sequence: {seq_name}')
            ax.legend()

            # 设置坐标轴范围
            if tp_x or fp_x or fn_x:
                ax.set_xlim(0, max(len(sorted_files) - 1, 1))
                all_y = tp_y + fp_y + fn_y
                all_z = tp_z + fn_z + fn_z
                if all_y:
                    ax.set_ylim(min(all_y) - 50, max(all_y) + 50)
                if all_z:
                    ax.set_zlim(min(all_z) - 50, max(all_z) + 50)

            # 保存3D图
            plot_path = os.path.join(seq_output_dir, f'{seq_name}_3d_scatter.png')
            plt.tight_layout()
            plt.savefig(plot_path, dpi=150)
            plt.close()
            print(f"  已保存3D图: {plot_path}")

        print(f"  结果: TP={seq_results['TP']}, FP={seq_results['FP']}, FN={seq_results['FN']}")
        print(f"  Precision={P:.3f}, Recall={R:.3f}, F1={F1:.3f}")
        print("-" * 50)

    # 保存总体结果到Excel
    df = pd.DataFrame(all_results)
    excel_path = os.path.join(output_base_dir, 'evaluation_results.xlsx')
    df.to_excel(excel_path, index=False)
    print(f"\n所有序列评估完成！结果已保存到: {excel_path}")

    return df


if __name__ == '__main__':
    # 配置路径
    image_base_dir = r'F:\3_1论文\3_4\test_sequence\images'  # 图像文件夹路径
    gt_dir = r'F:\3_1论文\3_4\map_out\ground-truth'  # 真实标签文件夹
    pred_dir = r'F:\3_1论文\3_4\map_out\detection-results'  # 预测结果文件夹
    output_dir = r'F:\3_1论文\3_4\map_out\evaluation_results'  # 输出文件夹

    # 运行评估
    results_df = evaluate_predictions(
        image_base_dir=image_base_dir,
        gt_dir=gt_dir,
        pred_dir=pred_dir,
        output_base_dir=output_dir,
        conf_threshold=0.5,
        visualize_sequence=True
    )

    # 打印总体统计
    print("\n总体统计:")
    print(f"总序列数: {len(results_df)}")
    print(f"平均Precision: {results_df['Precision'].mean():.3f}")
    print(f"平均Recall: {results_df['Recall'].mean():.3f}")
    print(f"平均F1: {results_df['F1'].mean():.3f}")