import json
import os
import time
from collections import defaultdict
from PIL import Image
import torch
from torchvision import transforms
from tqdm import tqdm
from model import efficientnetv2_s as create_model
import numpy as np
import random

# 设置随机种子以确保可重复性
random.seed(42)

# 初始化设置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model_weight_path = r"D:\V2\Classification-of-flowers-Master\Efficientnet - first - 改动学习率 -lskhebifpn - 副本\weights\best_model.pth"
json_path = 'class_indices.json'
img_dir = r"D:\fanqie1\fanqie5"
original_output_file = "4.txt"  # 原始详细预测结果
probability_output_file = "3.txt"  # 概率预测结果

# 创建模型（与训练设置保持一致）
model = create_model(num_classes=5, use_lsk=True).to(device)


def load_model_weights(model, weight_path):
    """改进的权重加载函数"""
    try:
        checkpoint = torch.load(weight_path, map_location=device)

        # 处理可能的DataParallel包装
        if 'module.' in list(checkpoint.keys())[0]:
            checkpoint = {k.replace('module.', ''): v for k, v in checkpoint.items()}

        # 自动处理通道不匹配问题
        current_state = model.state_dict()
        filtered_weights = {k: v for k, v in checkpoint.items() if
                            k in current_state and v.shape == current_state[k].shape}
        current_state.update(filtered_weights)
        model.load_state_dict(current_state)

        missing = set(current_state.keys()) - set(checkpoint.keys())
        if missing:
            print(f"警告: 缺失以下参数权重: {missing}")

    except Exception as e:
        raise RuntimeError(f"权重加载失败: {str(e)}")

    return model


# 加载模型
model = load_model_weights(model, model_weight_path)
model.eval()

# 读取类别标签（确保与训练时顺序一致）
with open(json_path, "r") as f:
    class_indict = json.load(f)
idx_to_class = {int(k): v for k, v in class_indict.items()}  # 修复键类型问题

# 图像预处理（使用更小的尺寸以节省内存）
data_transform = transforms.Compose([
    transforms.Resize(256),  # 从384减小到256以节省内存
    transforms.CenterCrop(224),  # 从384减小到224以节省内存
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def get_image_paths_by_class(root_dir):
    """优化的路径获取函数"""
    img_paths = defaultdict(list)
    for class_name in os.listdir(root_dir):
        class_path = os.path.join(root_dir, class_name)
        if os.path.isdir(class_path):
            img_paths[class_name] = [
                os.path.join(class_path, f)
                for f in sorted(os.listdir(class_path))
                if f.lower().endswith(('.png', '.jpg', '.jpeg'))
            ]
    return img_paths


def batch_predict(img_paths, true_classes, batch_size=8):  # 减小批次大小以节省内存
    """批量预测函数"""
    results = []
    confusion_matrix = defaultdict(int)

    # 按真实类别分组存储结果
    grouped_results = defaultdict(list)

    # 同时打开两个输出文件
    with open(original_output_file, 'w', encoding='utf-8') as f_original, \
            open(probability_output_file, 'w', encoding='utf-8') as f_prob:

        # 写入文件头
        f_original.write("图片路径\t真实类别\t预测类别\t是否正确\t置信度\n")
        f_prob.write("真实类别\t预测类别\t预测概率\t是否正确\n")

        for i in tqdm(range(0, len(img_paths), batch_size), desc="预测进度"):
            batch = img_paths[i:i + batch_size]
            batch_images = []
            meta_info = []

            for idx, path in enumerate(batch):
                try:
                    img = Image.open(path).convert('RGB')
                    tensor_img = data_transform(img)
                    batch_images.append(tensor_img)
                    meta_info.append({
                        "path": path,
                        "true_class": true_classes[i + idx],
                        "original_index": i + idx  # 记录原始索引
                    })
                except Exception as e:
                    print(f"\n损坏图像已跳过: {path} - {str(e)}")
                    continue

            if not batch_images:
                continue

            with torch.no_grad():
                outputs = model(torch.stack(batch_images).to(device))
                probs = torch.nn.functional.softmax(outputs, dim=1)
                preds = torch.argmax(probs, dim=1)

                for j, info in enumerate(meta_info):
                    pred_idx = preds[j].item()
                    pred_class = idx_to_class[pred_idx]
                    true_class = info["true_class"]
                    confidence = probs[j][pred_idx].item()
                    is_correct = true_class == pred_class

                    result = {
                        "path": info["path"],
                        "true_class": true_class,
                        "pred_class": pred_class,
                        "confidence": confidence,
                        "correct": is_correct
                    }
                    results.append(result)

                    # 按真实类别分组存储
                    grouped_results[true_class].append({
                        "pred_class": pred_class,
                        "confidence": confidence,
                        "is_correct": is_correct,
                        "original_index": info["original_index"]
                    })

                    # 更新混淆矩阵
                    confusion_matrix[(true_class, pred_class)] += 1

                    # 写入到原始输出文件（4.txt）
                    f_original.write(f"{info['path']}\t{true_class}\t{pred_class}\t{is_correct}\t{confidence:.4f}\n")
                    f_original.flush()

            # 清理GPU缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 按真实类别分组写入3.txt
        for true_class in sorted(grouped_results.keys()):
            # 在每个类别前添加类别标题
            f_prob.write(f"\n=== {true_class} ===\n")

            # 对该类别的所有图片按原始顺序排序
            class_images = sorted(grouped_results[true_class], key=lambda x: x["original_index"])

            for img_info in class_images:
                correct_mark = "正确" if img_info["is_correct"] else "错误"
                # 只写入指定的四个字段
                f_prob.write(
                    f"{true_class}\t{img_info['pred_class']}\t{img_info['confidence']:.4f}\t{correct_mark}\n"
                )
                f_prob.flush()

    return results, confusion_matrix


def print_statistics(class_stats, confusion_matrix):
    """改进的统计输出"""
    print("\n分类统计结果:")
    for class_name in sorted(class_stats.keys(), key=lambda x: x.lower()):
        stats = class_stats[class_name]
        acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        print(f"{class_name}:")
        print(f"  正确数: {stats['correct']}/{stats['total']}")
        print(f"  准确率: {acc:.2%}")

        # 打印误判情况
        misclassified = []
        for (true, pred), count in confusion_matrix.items():
            if true == class_name and true != pred:
                misclassified.append(f"{pred}({count}次)")

        if misclassified:
            print(f"  被误判为: {', '.join(misclassified)}")
        else:
            print(f"  无错误预测")
        print("----------------------------------------")


if __name__ == '__main__':
    print(f"使用设备: {device}")
    print("正在加载数据...")

    # 获取图像路径
    imgs_by_class = get_image_paths_by_class(img_dir)
    img_paths = []
    true_classes = []

    for class_name, paths in imgs_by_class.items():
        img_paths.extend(paths)
        true_classes.extend([class_name] * len(paths))

    # 随机选择五分之一的图像进行预测
    total_images = len(img_paths)
    sample_size = max(1, total_images // 5)  # 确保至少有一张图像

    # 创建索引列表并随机打乱
    indices = list(range(total_images))
    random.shuffle(indices)

    # 选择前五分之一的索引
    selected_indices = indices[:sample_size]

    # 根据选择的索引获取对应的图像路径和真实类别
    sampled_img_paths = [img_paths[i] for i in selected_indices]
    sampled_true_classes = [true_classes[i] for i in selected_indices]

    print(f"总图像数: {total_images}")
    print(f"抽样图像数: {len(sampled_img_paths)} (约五分之一)")

    # 执行预测
    start_time = time.time()
    results, confusion_matrix = batch_predict(sampled_img_paths, sampled_true_classes, 8)  # 减小批次大小
    total_time = time.time() - start_time

    # 统计结果
    class_stats = defaultdict(lambda: {"total": 0, "correct": 0})
    for res in results:
        stats = class_stats[res["true_class"]]
        stats["total"] += 1
        if res["correct"]:
            stats["correct"] += 1

    # 打印统计信息
    print(f"\n总耗时: {total_time:.2f}秒")
    print(f"总处理图像数: {len(results)}")
    print(f"平均速度: {len(results) / total_time:.2f} 图像/秒")
    print_statistics(class_stats, confusion_matrix)

    print(f"\n原始详细预测结果已保存到: {original_output_file}")
    print(f"概率预测结果已保存到: {probability_output_file}")