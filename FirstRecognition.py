from PIL import Image, ImageOps, ImageFont, ImageDraw
Image.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

import numpy as np
import torch
from ultralytics import YOLO
import os
import shutil
import time
from torchvision.ops import nms
from pathlib import Path

class Detection:
    def __init__(self, xyxy, xyxyxyxy, label, confidence):
        self.xyxy = xyxy
        self.xyxyxyxy = xyxyxyxy
        self.label = label
        self.confidence = confidence

def slice_image(image, slice_size, overlap):
    """
    将图像切割成多个小切片。
    :param image: PIL.Image 对象
    :param slice_size: 切片大小 (width, height)
    :param overlap: 切片重叠 (width_overlap, height_overlap)
    :return: 切片列表和对应的坐标信息
    """
    width, height = image.size
    slice_width, slice_height = slice_size
    width_overlap, height_overlap = overlap

    slices = []
    coordinates = []

    for y in range(0, height - slice_height + 1, slice_height - height_overlap):
        for x in range(0, width - slice_width + 1, slice_width - width_overlap):
            slice = image.crop((x, y, x + slice_width, y + slice_height))
            slices.append(slice)
            coordinates.append((x, y, x + slice_width, y + slice_height))

    return slices, coordinates

def merge_slices(slices, coordinates, original_size, overlap):
    """
    将检测结果合并到原始图像中。
    :param slices: 检测结果列表
    :param coordinates: 坐标信息列表
    :param original_size: 原始图像大小 (width, height)
    :param overlap: 切片重叠 (width_overlap, height_overlap)
    :return: 合并后的图像
    """
    original_image = Image.new('RGB', original_size)
    for slice, (x1, y1, x2, y2) in zip(slices, coordinates):
        original_image.paste(slice, (x1, y1, x2, y2))
    return original_image

def detect_slice(model, slice, device):
    """
    使用YOLOv8模型检测单个切片。
    :param model: YOLOv8模型
    :param slice: 单个切片的PIL.Image对象
    :param device: 设备（'cpu' 或 'cuda'）
    :return: 检测结果
    """
    results = model(source=slice, save=True)
    return results

def detect_large_image(image_path, slice_size=(1024, 1024), overlap=(100, 100), model_path="best_p6.pt"):
    """
    检测大图。
    :param image_path: 大图路径
    :param slice_size: 切片大小 (width, height)
    :param overlap: 切片重叠 (width_overlap, height_overlap)
    :param model_path: YOLOv8模型路径
    :return: 检测结果
    """
    #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device('cuda')
    model = YOLO(model_path)
    model.to(device)

    # 读取图像
    original_image = Image.open(image_path)
    original_size = original_image.size

    # 切割图像
    slices, coordinates = slice_image(original_image, slice_size, overlap)

    # 检测每个切片
    detections = []


    for slice, (x1, y1, x2, y2) in zip(slices, coordinates):
        slice_np = np.array(slice)  # Convert each slice to NumPy array
        # Convert 16-bit slice to 8-bit
        if slice_np.dtype == np.uint16:
            slice_normalized = slice_np / 65535.0

            # 进行伽马压缩（使用适当的伽马值）
            gamma = 2.2  # 伽马值
            slice_gamma_corrected = np.uint8(255 * np.power(slice_normalized, 1 / gamma))

            # 可选：将 numpy 数组转换回 PIL.Image 并保存
            slice_8bit = Image.fromarray(slice_gamma_corrected)
            # slice_8bit = Image.fromarray(slice_normalized * 255)
        else:
            slice_8bit = slice  # Already 8-bit
        result = detect_slice(model, slice_8bit, device)
        for detection in result:
            # 调整检测结果的坐标
            if not detection.obb.xyxyxyxy.size(0):
                continue

            xyxyxyxy_tensor = detection.obb.xyxyxyxy.cpu()
            xyxyxyxy_np = xyxyxyxy_tensor.numpy()
            xyxy_tensor = detection.obb.xyxy.cpu()
            xyxy_np = xyxy_tensor.numpy()
            cls_np = detection.obb.cls.cpu().numpy()
            conf_np = detection.obb.conf.cpu().numpy()

            # 检查xyxy, cls, conf的维度是否一致
            assert xyxyxyxy_np.shape[0] == cls_np.shape[0] == conf_np.shape[0], "Dimensions of xyxy, cls, and conf must match"

            offset_xyxy = np.array([x1, y1, x1, y1])  # 假设x1, y1已定义
            offset_xyxyxyxyxy = np.array([[x1, y1], [x1, y1], [x1, y1], [x1, y1]])  # 假设x1, y1已定义

            for i in range(xyxyxyxy_np.shape[0]):
                new_xyxyxyxy = xyxyxyxy_np[i] + offset_xyxyxyxyxy
                new_xyxy = xyxy_np[i] + offset_xyxy
                new_detection = Detection(new_xyxy, new_xyxyxyxy, cls_np[i], conf_np[i])
                detections.append(new_detection)


    # 合并检测结果
    merged_detections = merge_detections(detections, original_size)

    return merged_detections

def merge_detections(detections, original_size):
    """
    合并多个切片的检测结果。
    :param detections: 检测结果列表
    :param original_size: 原始图像大小 (width, height)
    :return: 合并后的检测结果
    """
    merged_results = []
    for detection in detections:
        merged_results.append(detection)

    # 进行NMS处理以消除重复检测
    merged_results = non_max_suppression(merged_results)

    return merged_results

def non_max_suppression(detections, iou_threshold=0.1):
    """
    使用非极大值抑制（NMS）处理检测结果。
    :param detections: 检测结果列表
    :param iou_threshold: IOU阈值
    :return: 消除重复后的检测结果
    """
    boxes = []
    scores = []
    for detection in detections:
        # 假设 detection 包含 xyxy 和 confidence 属性
        boxes.append(detection.xyxy)  # 添加每个检测框
        scores.append(detection.confidence)  # 添加每个检测的置信度

    # 转换为 Tensor 格式
    boxes = torch.tensor(boxes, dtype=torch.float32, device='cpu')
    scores = torch.tensor(scores, dtype=torch.float32, device='cpu')

    # 使用 torchvision 的 NMS
    indices = nms(boxes, scores, iou_threshold)

    # 筛选保留的检测结果
    filtered_detections = [detections[i] for i in indices]

    return filtered_detections


def draw_rotated_detections(image, xyxyxyxy, label, confidence):
    """
    在 I;16 模式图像上绘制旋转边界框，并显示检测结果标签和置信度。

    :param image: PIL.Image 对象 (I;16 模式灰度图像)
    :param xyxyxyxy: 检测框的8点坐标 [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
    :param label: 目标标签 ("类别1"，"类别2" 或 "类别3")
    :param confidence: 置信度
    :return: 绘制后的图像 (RGB 彩色图像)
    """
    draw = ImageDraw.Draw(image)

    # 类别到颜色的映射
    label_to_color = {
        0: (255, 0, 0),  # 红色
        1: (0, 255, 0),  # 绿色
        2: (0, 0, 255),  # 蓝色
        3: (255, 0, 255),  # 紫色
    }
    label_to_name = {
        0: "bulk_carrier",
        1: "container_ship",
        2: "tanker",
        3: "others"
    }
    color = label_to_color.get(int(label), (128, 128, 128))  # 默认灰色

    # 获取旋转框的8点坐标
    points = [(x, y) for x, y in xyxyxyxy]

    # 绘制旋转框
    #draw.polygon(points, outline=color, width=3)
    draw.polygon(points, outline=color)

    # 确保文本位置在图像内部
    x1, y1 = points[0]
    text_x = max(0, x1 - 80)
    text_y = max(0, y1 - 25)  # 文本位置稍微上移

    # 加载字体
    try:
        font = ImageFont.truetype("arial.ttf", size=25)
    except IOError:
        font = ImageFont.load_default()

    # 计算文本的边框
    text = f'{label_to_name.get(int(label))} {confidence:.2f}'
    text_bbox = draw.textbbox((text_x, text_y), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]

    # 添加白色背景框
    background_rect = [
        (text_x, text_y),  # 左上角
        (text_x + text_width + 5, text_y + text_height + 5)  # 右下角，留出一点边距
    ]
    draw.rectangle(background_rect, fill=(255, 255, 255))

    # 绘制文本
    draw.text((text_x, text_y + 1), text, fill=color, font=font)

    return image


def normalize_16bit_to_8bit(image):
    """
    将 I;16 图像规范化为 8 位灰度图像。
    :param image: PIL.Image 对象 (I;16 模式灰度图像)
    :return: 8 位灰度图像
    """
    # 将 I;16 图像转换为 numpy 数组
    array = np.array(image, dtype=np.uint16)

    # 归一化到 0-255
    normalized_array = ((array / 65535) * 255).astype(np.uint8)

    # 转换为 8 位灰度图像
    return Image.fromarray(normalized_array, mode="L")


def copy_txt_file(src_dir, dst_dir):
    try:
        shutil.copy2(src_dir, dst_dir)
        print(f"已复制文件: {src_dir} 到 {dst_dir}")
    except FileNotFoundError:
        print(f"文件未找到: {src_dir}")
    except PermissionError:
        print(f"没有权限复制文件")
    except Exception as e:
        print(f"复制文件时出错: {e}")


def main():

    image_path = f'data/pics/16bit/GF3_KRN_SL_028644_E104.0_N1.3_20220117_L1A_HH_L10006230710_Amp_GEC_Geocode.tiff'
    slice_size = (1024, 1024)
    overlap = (100, 100)
    model_path = f'weight/p6_best_500.pt' #添加自己的权重文件

    begin_time = time.time()
    detections = detect_large_image(image_path, slice_size, overlap, model_path)

    # 可视化检测结果
    from ultralytics import YOLO
    base_name = image_path.split('/')[-1]
    print(base_name)
    o_txt_name = base_name.rsplit('.', 1)[0]
    txt_name = o_txt_name + '.txt'
    print(txt_name)

    txt_file_path = os.path.join("output/1st_recognition/labels", f"{txt_name}")
    class_id = None
    with open(txt_file_path, "w") as f:
        for detection in detections:
            xyxyxyxy = detection.xyxyxyxy
            label = int(detection.label)
            if label == 0:
                class_id = 0
            elif label == 1:
                class_id = 1
            elif label == 2:
                class_id = 2
            else:
                class_id = 3
            confidence = detection.confidence
            flattened_xyxyxyxy = [str(coord) for pair in xyxyxyxy for coord in pair]
            xy_str = ' '.join(flattened_xyxyxyxy)
            f.write(f"{(class_id)}  {xy_str} {confidence}\n")
            print(f"Detected {label} with confidence {confidence} at {xyxyxyxy}")
            #original_image = draw_rotated_detections(original_image, xyxyxyxy, label, confidence)
    end_time = time.time()
    pred_txt_path = os.path.join("compare/pred-txt", f"{txt_name}")
    copy_txt_file(txt_file_path, pred_txt_path)
    print("直接识别时间：%.2f", end_time-begin_time)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"发生错误: {e}")
        exit(1)