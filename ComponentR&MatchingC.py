import os
import cv2
import glob
import shutil
import time
import numpy as np
import rasterio
from rasterio.plot import reshape_as_image
from PIL import Image
from ultralytics import YOLO
from sahi.slicing import slice_image
from pathlib import Path


# 清空文件夹
def delete_folder_contents(folder_path):
    if os.path.exists(folder_path):
        for root, dirs, files in os.walk(folder_path, topdown=False):
            for file in files:
                file_path = os.path.join(root, file)
                os.remove(file_path)
            for dir in dirs:
                dir_path = os.path.join(root, dir)
                os.rmdir(dir_path)
        os.rmdir(folder_path)

## 引入yolov8近岸舰船目标识别权重，识别某文件夹下所有切片船只类别
def dataset_recognition(model_dir, images_dir, output_dir, name):
    file_list = os.path.join(output_dir, name)
    delete_folder_contents(file_list)
    model = YOLO(model_dir)  # load a custom model
    model.predict(source=images_dir, project=output_dir, name=name, device='0', save=True, save_txt=True)
    print("1st recognition DONE")

## 引入yolov8近岸舰船目标识别权重，先滑窗切片再识别大图船只类别
def Big_pic_recognition(model_dir, pic_dir, slice_dir):
    file_list = os.path.join(pic_dir, name)
    delete_folder_contents(file_list)
    model = YOLO(model_dir)  # load a custom model
    Slice_sahi(pic_dir, slice_dir)
    model.predict(source=slice_dir, device='0', save=True, save_txt=True)
    print("1st recognition DONE")

def remove_lines_by_first_digit(file_path, new_file_path):
    """
    根据txt文件中每一行第一个数字删除一整行
    :param file_path: 需要处理的txt文件路径
    """
    # 确保输出文件夹存在，若不存在则创建
    if not os.path.exists(new_file_path):
        os.makedirs(new_file_path)

    file_list = glob.glob(os.path.join(new_file_path, "*"))
    for a in file_list:
        os.remove(a)

    # 遍历A目录下的所有文件
    for root, dirs, files in os.walk(file_path):
        for file in files:
            if file.endswith('.txt'):
                file_path = os.path.join(root, file)
                new_txt_path = os.path.join(new_file_path, file)

                new_lines = []
                with open(file_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    for line in lines:
                        line = line.strip()
                        if line:
                            first_char = line[0]
                            if first_char.isdigit() and int(first_char) > 2:
                                continue
                            else:
                                new_lines.append(line + '\n')

                # 将更新后的内容写入新的txt文件
                with open(new_txt_path, 'w', encoding='utf-8') as new_f:
                    new_f.writelines(new_lines)
    print("remove DONE")

def process_txt_and_image(txt_folder_path, image_folder_path, output_folder_path, image_txt_name):
    """
    处理txt文件和对应的图像文件，根据txt文件内容提取信息，
    反推坐标在原图像位置并保存对应部分图像到输出文件夹。

    参数:
    txt_folder_path (str): 存放txt文件的文件夹路径。
    image_folder_path (str): 存放图像文件的文件夹路径。
    output_folder_path (str): 用于保存提取出的图像部分的输出文件夹路径。
    """
    # 确保输出文件夹存在，若不存在则创建
    if not os.path.exists(output_folder_path):
        os.makedirs(output_folder_path)

    file_list = glob.glob(os.path.join(output_folder_path, "*"))
    for a in file_list:
        os.remove(a)

    base_name = image_txt_name
    txt_file_path = os.path.join(txt_folder_path, base_name + '.txt')  # 假设txt文件是.txt格式，可根据实际修改
    image_file_path = os.path.join(image_folder_path, base_name + '.tiff')  # 假设图像文件是.tiff格式，可根据实际修改

    try:
        with open(txt_file_path, 'r') as txt_file:
            lines = txt_file.readlines()

        with rasterio.open(image_file_path) as src:
            img = src.read()
            img = reshape_as_image(img)
            height, width = img.shape[:2]
            count = 0

            for line in lines:
                parts = line.strip().split()
                class_id = int(parts[0])
                # 获取坐标相关部分并转换为浮点数
                coords = list(map(float, parts[1:9]))
                confidence = float(parts[-1])
                x1 = int(coords[0])
                y1 = int(coords[1])
                x2 = int(coords[2])
                y2 = int(coords[3])
                x3 = int(coords[4])
                y3 = int(coords[5])
                x4 = int(coords[6])
                y4 = int(coords[7])

                # 裁剪图像，获取对应部分
                minx = min(x1, x2, x3, x4)
                miny = min(y1, y2, y3, y4)
                maxx = max(x1, x2, x3, x4)
                maxy = max(y1, y2, y3, y4)
                minx = max(minx, 0)
                miny = max(miny, 0)
                maxx = min(maxx, width)
                maxy = min(maxy, height)

                # 检查裁剪区域是否有效
                if maxx > minx and maxy > miny:
                    cropped_img = img[miny:maxy, minx:maxx]
                    count += 1

                    # 构建保存文件名，包含类别、置信度等信息，可根据需要调整格式
                    save_file_name = f"{base_name}_{class_id}_{count}.tiff"
                    save_file_path = os.path.join(output_folder_path, save_file_name)

                    # 使用rasterio保存裁剪后的图像
                    with rasterio.open(
                            save_file_path,
                            'w',
                            driver='GTiff',
                            height=cropped_img.shape[0],
                            width=cropped_img.shape[1],
                            count=img.shape[2],
                            dtype=img.dtype
                    ) as dst:
                        dst.write(cropped_img.transpose((2, 0, 1)))
                else:
                    print(f"跳过中无效的裁剪区域: minx={minx}, miny={miny}, maxx={maxx}, maxy={maxy}")

    except Exception as e:
        print(f"处理 {txt_file_path} 和对应的图像文件时出错: {e}")

    print("cut DONE")

## 依据初步识别船只位置，
def process_txt_and_image_pillow(txt_folder_path, image_folder_path, output_folder_path):
    """
    处理txt文件和对应的图像文件，根据txt文件内容提取信息，
    反推坐标在原图像位置并保存对应部分图像到输出文件夹。

    参数:
    txt_folder_path (str): 存放txt文件的文件夹路径。
    image_folder_path (str): 存放图像文件的文件夹路径。
    output_folder_path (str): 用于保存提取出的图像部分的输出文件夹路径。
    """
    # 确保输出文件夹存在，若不存在则创建
    if not os.path.exists(output_folder_path):
        os.makedirs(output_folder_path)

    file_list = glob.glob(os.path.join(output_folder_path, "*"))
    for a in file_list:
        os.remove(a)

    for txt_file_name in os.listdir(txt_folder_path):
        if txt_file_name.endswith('.txt'):
            txt_file_path = os.path.join(txt_folder_path, txt_file_name)
            base_name = os.path.splitext(txt_file_name)[0]
            image_file_path = os.path.join(image_folder_path, base_name + '.tiff')  # 假设图像文件是.jpg格式，可根据实际修改
            try:
                with open(txt_file_path, 'r') as txt_file:
                    lines = txt_file.readlines()
                img = Image.open(image_file_path)
                width, height = img.size
                for line in lines:
                    parts = line.strip().split()
                    class_id = int(parts[0])
                    # 获取坐标相关部分并转换为浮点数
                    coords = list(map(float, parts[1:9]))
                    confidence = float(parts[-1])
                    # 还原四个角的坐标（从归一化坐标反推到原图像坐标）
                    x1 = int(coords[0] * width)
                    y1 = int(coords[1] * height)
                    x2 = int(coords[2] * width)
                    y2 = int(coords[3] * height)
                    x3 = int(coords[4] * width)
                    y3 = int(coords[5] * height)
                    x4 = int(coords[6] * width)
                    y4 = int(coords[7] * width)
                    # 裁剪图像，获取对应部分
                    minx = min(x1, x2, x3, x4)
                    miny = min(y1, y2, y3, y4)
                    maxx = max(x1, x2, x3, x4)
                    maxy = max(y1, y2, y3, y4)
                    minx = max(minx, 0)
                    miny = max(miny, 0)
                    maxx = min(maxx, width)
                    maxy = min(maxy, height)
                    cropped_img = img.crop((minx, miny, maxx, maxy))
                    # 构建保存文件名，包含类别、置信度等信息，可根据需要调整格式
                    save_file_name = f"{base_name}_{class_id}.tiff"
                    save_file_path = os.path.join(output_folder_path, save_file_name)
                    cropped_img.save(save_file_path)
            except Exception as e:
                print(f"处理 {txt_file_name} 和对应的图像文件时出错: {e}")
    print("cut DONE")

def crop_rotated_object(txt_folder_path, image_folder_path, output_folder_path):
    """
    根据四点坐标裁剪出旋转框内的目标图像

    :param image: 原始图像（numpy数组形式，比如通过cv2.imread读取得到）
    :param points: 旋转框的四点坐标，格式为[(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
    :return: 裁剪出的旋转框内目标图像
    """
    # 确保输出文件夹存在，若不存在则创建
    if not os.path.exists(output_folder_path):
        os.makedirs(output_folder_path)

    file_list = glob.glob(os.path.join(output_folder_path, "*"))
    for a in file_list:
        os.remove(a)

    for txt_file_name in os.listdir(txt_folder_path):
        if txt_file_name.endswith('.txt'):
            txt_file_path = os.path.join(txt_folder_path, txt_file_name)
            base_name = os.path.splitext(txt_file_name)[0]
            image_file_path = os.path.join(image_folder_path, base_name + '.tiff')  # 假设图像文件是.jpg格式，可根据实际修改
            try:
                with open(txt_file_path, 'r') as txt_file:
                    lines = txt_file.readlines()
                img = Image.open(image_file_path)
                array_image = np.array(img)
                width, height = img.size
                for line in lines:
                    parts = line.strip().split()
                    class_id = int(parts[0])
                    # 获取坐标相关部分并转换为浮点数
                    coords = list(map(float, parts[1:9]))
                    # 还原四个角的坐标（从归一化坐标反推到原图像坐标）
                    x1 = float(coords[0] * width)
                    y1 = float(coords[1] * height)
                    x2 = float(coords[2] * width)
                    y2 = float(coords[3] * height)
                    x3 = float(coords[4] * width)
                    y3 = float(coords[5] * height)
                    x4 = float(coords[6] * width)
                    y4 = float(coords[7] * width)
                    coords42 = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], dtype=np.float32)
                    # 获取旋转框的宽和高的最大值作为裁剪后图像的尺寸
                    width = int(max(np.linalg.norm(coords42[i][0] - coords42[(i + 1) % 4][0]) for i in range(4)))
                    height = int(max(np.linalg.norm(coords42[i][1] - coords42[(i + 1) % 4][1]) for i in range(4)))
                    # 构建目标矩形的四个顶点坐标，这里将旋转框校正为水平放置的矩形
                    target_rect = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                                           dtype=np.float32)
                    # 计算透视变换矩阵
                    M = cv2.getPerspectiveTransform(coords42, target_rect)
                    # 应用透视变换，裁剪出旋转框内的图像
                    cropped_img = cv2.warpPerspective(array_image, M, (width, height))
                    # 构建保存文件名，包含类别、置信度等信息，可根据需要调整格式
                    save_file_name = f"{base_name}_{class_id}.tiff"
                    save_file_path = os.path.join(output_folder_path, save_file_name)
                    pil_image = Image.fromarray(cropped_img)
                    pil_image.save(save_file_path, 'TIFF', compression='raw')
            except Exception as e:
                print(f"处理 {txt_file_name} 和对应的图像文件时出错: {e}")
    print("cut DONE")

## 量化，拉伸高强度区域细节,补零获取舰船目标切片，大小一致为256×256/512×512
def process_image(image, length, name, file_path):
    """
    读取图片，若小于256x256则补零，再进行量化处理
    :return: 处理后的图片数据（numpy数组形式）
    """
    # 打开图片
    height, width = image.shape[:2]
    if width <= 200 and height <= 200:
        # 计算放大后的尺寸
        l_height = height * 4
        l_width = width * 4
    elif width <= 200:
        # 计算放大后的尺寸
        l_height = height * 2
        l_width = width * 2
    elif height <= 200:
        # 计算放大后的尺寸
        l_height = height * 2
        l_width = width * 2
    else:
        # 计算放大后的尺寸
        l_height = height * 1
        l_width = width * 1
    # 放大图片
    resized_image = cv2.resize(image, (l_width, l_height), interpolation=cv2.INTER_LINEAR)

    # 判断图片尺寸是否小于1024×1024
    if l_width <= 1024 and l_height <= 1024:
        new_width = 1024
        new_height = 1024
        left = (new_width - l_width) // 2
        top = (new_height - l_height) // 2
        right = new_width - l_width - left
        bottom = new_height - l_height - top
        # 创建一个新的全零图像（256x256）
        new_image = Image.new('I;16', (new_width, new_height), 0)
        # 将原始图像转换为PIL图像对象
        if isinstance(resized_image, np.ndarray):
            t_image = Image.fromarray(resized_image)
        # 将原始图像粘贴到新图像的中心位置
        new_image.paste(t_image, (left, top))
        big_image = new_image
    elif l_width <= 1024:
        new_width = 1024
        left = (new_width - l_width) // 2
        right = new_width - l_width- left
        # 创建一个新的全零图像（256x原高度）
        new_image = Image.new('I;16', (new_width, l_height), 0)
        # 将原始图像转换为PIL图像对象
        if isinstance(resized_image, np.ndarray):
            image = Image.fromarray(resized_image)
        # 将原始图像粘贴到新_image的中心位置
        new_image.paste(image, (left, 0))
        big_image = new_image
    elif l_height <= 1024:
        new_height = 1024
        top = (new_height - l_height) // 2
        bottom = new_height - l_height - top
        # 创建一个新的全零图像（原宽度x256）
        new_image = Image.new('I;16', (l_width, new_height), 0)
        # 将原始图像转换为PIL图像对象
        if isinstance(resized_image, np.ndarray):
            image = Image.fromarray(resized_image)
        # 将原始图像粘贴到新_image的中心位置
        new_image.paste(image, (0, top))
        big_image = new_image
    else:
        big_image = Image.fromarray(resized_image)

    print("qu DONE")
    os.makedirs(file_path, exist_ok=True)

    big_image = np.array(big_image, dtype=np.uint16)

    filename = name + "_proq.tiff"
    filename = os.path.join(file_path, filename)
    success = cv2.imwrite(filename, big_image)
    if not success:
        print(f"Error saving {filename}")
    else:
        print(f"save quantization Done")

def gray_process(gray, truncated_value, max_out, min_out):
    truncated_down = np.percentile(gray, truncated_value)
    truncated_up = np.percentile(gray, 100 - truncated_value)
    gray = (gray - truncated_down) / (truncated_up - truncated_down) * (max_out - min_out) + min_out
    gray[gray < min_out] = min_out
    gray[gray > max_out] = max_out
    if (max_out <= 255):
        gray = np.uint8(gray)
    elif (max_out <= 65535):
        gray = np.uint16(gray)
    return gray

def Qualog_e(np_org):
    np_32 = np_org.astype('int32')
    np_array = np_32 + 1
    np_array_log = 10*np.log10(np_array) + 1
    datamax = np_array_log.max() + 1
    datamin = np_array_log.min() - 1
    qua_array = ((np_array_log - datamin) / (datamax - datamin)) * 65535
    return qua_array

def gray_equilization_quantization(image, num_levels=8):
    image = image.astype(np.uint8)

    # 灰度图像直方图均衡化
    equalized_image = cv2.equalizeHist(image)

    # 量化
    quantized_image = np.floor(equalized_image * (num_levels - 1) / 255).astype(np.uint8)
    quantized_image = quantized_image * (255 // (num_levels - 1))

    return quantized_image


## 引入yolov8部件识别权重，识别量化后切片部件结构
def component_recognition(component_model_dir, images_dir, output_dir, name):
    file_list = os.path.join(output_dir, name)
    delete_folder_contents(file_list)
    print(f"Checking directory: {file_dir}")
    print("Files found:", os.listdir(file_dir))
    model = YOLO(component_model_dir)  # load a custom model
    model.predict(source=images_dir, project=output_dir, name=name, device='0', save=True, save_txt=True)

## 将部件结构排序，和类别比照，按照逻辑，矫正判别类别结果
def read_txt_files(file_path, threshold, name):
    """
    读取文件夹下所有txt文件的内容并进行处理
    """
    all_data = []

    try:
        import chardet
        with open(file_path, 'rb') as f:
            raw_data = f.read(1024)
            encoding = chardet.detect(raw_data)['encoding'] or 'utf-8'

        with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
            lines = f.readlines()
            flag = 0
            for line in lines:
                parts = line.strip().split()
                if len(parts) != 10:
                    print(f"Invalid line format: {line}")
                    continue
                try:
                    component_type = int(parts[0])
                    positions = list(map(float, parts[1:9]))
                    confidence = float(parts[-1])
                    class_id = str(name)
                except (ValueError, IndexError) as e:
                    print(f"Error processing line: {line}, error: {e}")
                    continue

                if confidence > threshold:
                    flag = 1
                    # 这里将每一行数据处理成一个字典，方便后续使用，你可以根据需求调整数据结构
                    data_dict = {
                        "component_type": component_type,
                        "positions": positions,
                        "confidence": confidence,
                        "class_id": class_id
                    }
                    all_data.append(data_dict)
            if flag == 0:
                data_dict = {
                    "component_type": 10,
                    "positions": [0,0,0,0,0,0,0,0],
                    "confidence": 0,
                    "class_id": class_id
                }
            all_data.append(data_dict)
    except FileNotFoundError:
        print(f"File {file_path} not found.")
        return []

    print("dict DONE")

    return all_data

# 排序，得到部件架构向量
def get_order(all_data):

    if not all_data:
        raise ValueError("No data to process")

    all_x2 = []
    all_x4 = []
    all_y1 = []
    all_y3 = []
    for data in all_data:
        pos = data["positions"]
        if len(pos) < 8:
            continue
        all_x2.append(pos[2])
        all_x4.append(pos[6])
        all_y1.append(pos[1])
        all_y3.append(pos[5])

    # 排列方向
    max_x2 = max(all_x2)
    min_x4 = min(all_x4)
    max_y1 = max(all_y1)
    min_y3 = min(all_y3)
    if max_x2 - min_x4 >= max_y1 - min_y3:
        direction = "x"
    else:
        direction = "y"
    print("order DONE")
    return direction

from copy import deepcopy
# 校正框架
def correct_recognition(direction, all_data, dis_threshold):

    correct_type = []
    correct_type = deepcopy(all_data)
    all_type = []
    components_data = []
    zero_data = []
    max_dict = None
    max_conf = float('-inf')
    judge = 10000

    for data in all_data:
        if data["confidence"] != "0":
            all_type.append(data["component_type"])
            if data["component_type"] != 0:
                components_data.append(data)
            else:
                zero_data.append(data)
        else:
            #correct_type[0]["class_id"] = data["class_id"]
            correct_type[0]["class_id"] = "3"
            print("correct DONE:", correct_type[0]["class_id"], "\n")
            return correct_type

    count = all_type.count(0)
    print(count)
    if count == 0:
        correct_type[0]["class_id"] = "3" #背景
        print("correct DONE:", correct_type[0]["class_id"], "\n")
        return correct_type
    else:
        unique_non_zero_digits = set([digit for digit in all_type if digit != 0])
        types = len(unique_non_zero_digits)
        if types == 0:
            correct_type[0]["class_id"] = "3"  # 背景
            print("correct DONE:", correct_type[0]["class_id"], "\n")
            return correct_type
        else:
            for d in components_data:
                if d["confidence"] > max_conf:
                    max_conf = d["confidence"]
                    max_dict = d
            # 使用 max() 函数和 key 参数
            #max_dict = max((d for d in components_data if "confidence" in d), key=lambda d: d["confidence], default=None)
            if (max_dict["component_type"] == 1) and (int(max_dict["class_id"]) == 0):
                correct_type[0]["class_id"] = max_dict["class_id"]
                print("correct DONE:", correct_type[0]["class_id"], "\n")
                return correct_type
            elif (max_dict["component_type"] == 2) and (int(max_dict["class_id"]) == 1):
                correct_type[0]["class_id"] = max_dict["class_id"]
                print("correct DONE:", correct_type[0]["class_id"], "\n")
                return correct_type
            elif (max_dict["component_type"] == 3) and (int(max_dict["class_id"]) == 2):
                correct_type[0]["class_id"] = max_dict["class_id"]
                print("correct DONE:", correct_type[0]["class_id"], "\n")
                return correct_type
            else:
                print(max_dict["component_type"])
                print(max_dict["class_id"])
                bridge = 0
                for item in zero_data:
                    if isinstance(item, dict):
                        bridge += 1
                if bridge == 1:
                    v, sorted_data = get_vector(direction, all_data)
                    dis = similar_distance(v, sorted_data, dis_threshold)
                    judge = dis["class_id"]
                else:
                    distance = []
                    for i in range(bridge):
                        temp_dict = components_data.copy()
                        temp_dict.append(zero_data[i])
                        v, sorted_data = get_vector(direction, temp_dict)
                        if v != []:
                            temp_dis = similar_distance(v, sorted_data, dis_threshold)
                            distance.append(temp_dis)
                            min_threshold = 10
                            min_dict = None
                            trig = False
                            for a in distance:
                                if a["distance"] < min_threshold:
                                    min_threshold = a["distance"]
                                    min_dict = a
                                    trig = True
                            if trig:
                                judge = min_dict["class_id"]
                            else:
                                judge = 10
                        else:
                            judge = 10
                if judge == 10:
                    correct_type[0]["class_id"] = 3  # 背景
                    print("correct DONE:", correct_type[0]["class_id"], "\n")
                    return correct_type
                elif judge == 0:
                    correct_type[0]["class_id"] = 0  # 散装货船
                    print("correct DONE:", correct_type[0]["class_id"], "\n")
                    return correct_type
                elif judge == 1:
                    correct_type[0]["class_id"] = 1  # 集装箱船
                    print("correct DONE:", correct_type[0]["class_id"], "\n")
                    return correct_type
                elif judge == 2:
                    correct_type[0]["class_id"] = 2  # 油轮
                    print("correct DONE:", correct_type[0]["class_id"], "\n")
                    return correct_type
                else:
                    correct_type[0]["class_id"] = 3  # 背景
                    print("correct DONE:", correct_type[0]["class_id"], "\n")
                    return correct_type

# 部件架构向量
def get_vector(direction, all_data):
    vector = []
    sorted_data = []
    try:
        valid_data = [d for d in all_data if d.get('positions') and len(d['positions']) == 8]
        if direction == "x":
            # 过滤掉 'positions' 为 None 或长度不足 7 的字典
            # valid_data = [d for d in all_data if d.get('positions') and len(d['positions']) == 8]
            sorted_data = sorted(valid_data, key=lambda d: d['positions'][6])
            for data in sorted_data:
                vector.append(data["component_type"])
        else:
            # 过滤掉 'positions' 为 None 或长度不足 7 的字典
            # valid_data = [d for d in all_data if d.get('positions') and len(d['positions']) == 8]
            sorted_data = sorted(valid_data, key=lambda d: d['positions'][5])
            for data in sorted_data:
                vector.append(data["component_type"])
        print(vector)
        try:
            zero_index = vector.index(0)
            if zero_index >= len(vector) / 2:
                return vector[::-1], sorted_data[::-1]
        except ValueError:
            print("在 vector 中未找到 0 值，可能需要检查数据处理逻辑")
            return [], []
        print("vector DONE")
        return vector, sorted_data
    except:
        print("Unvalid dictionary")
        return [], []


# 三类目标相似距离计算
def similar_distance(component_vector, sorted_data, dis_threshold):
    scores = [0, 0, 0]
    # 统计 0 的数量
    zero_count = component_vector.count(0)
    # 统计 1 的数量
    one_count = component_vector.count(1)
    # 统计非零数值的数量
    non_zero_count = len([i for i in component_vector if i != 0])
    if one_count == 0:
        one_count = non_zero_count

    for t in range(1, 4, 1):
        zero_index = component_vector.index(0)

        total_weight = 0
        for index, num in enumerate(component_vector):
            if num != 0:
                component_distance = abs(index - zero_index)
                component_confidence = sorted_data[index]["confidence"]
                if component_confidence == 0:  # 避免除以 0
                    continue
                score1 = 0.5 ** component_distance / component_confidence
                score2 = (num - t) / t
                print(score1, score2)
                scores[t - 1] += score1 * score2
            else:
                if sorted_data[index]["confidence"] != 0:  # 避免除以 0
                    total_weight += 1 / sorted_data[index]["confidence"]
        scores[t - 1] = abs(scores[t - 1])  # 取绝对值
        scores[t - 1] *= total_weight

    scores[0] *= one_count
    scores[0] /= non_zero_count
    #scores[1] *= 3 / 4
    scores[1] *= 3
    scores[1] /= non_zero_count
    scores[2] /= non_zero_count
    print("三类相似距离为", scores)

    distance_judge = all(num > dis_threshold for num in scores)
    if distance_judge:
        class_id = 3
        distance = 0
    else:
        min_value = min(scores)
        print("最小相似距离为", min_value)
        min_index = scores.index(min_value)
        print("最小相似距离索引为", min_index)
        class_id = min_index
        distance = min_value

    distance_dict = {
        "class_id": class_id,
        "distance": distance
    }
    print("distance DONE:", distance_dict["class_id"])
    return distance_dict

def delete_and_create_folder(folder_path):
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    os.makedirs(folder_path)

if __name__ == '__main__':

    image_path = f"data/pics/16bit" # 识别一张大图的文件夹路径
    image_txt_name = "GF3_KRN_SL_028644_E104.0_N1.3_20220117_L1A_HH_L10006230710_Amp_GEC_Geocode"

    folder_path = f"ship_slices"  # 切割图像保存的地址，上面的output_folder_path
    file_dir = f"quantization"  # 量化后存储路径
    delete_and_create_folder(file_dir)
    delete_folder_contents(folder_path)
    ship_recognition_weight_path = f"weight/best_205.pt" # 第一个YOLOv8舰船目标识别网络的权重文件路径
    component_recognition_weight_path = f"weight/best_p2_0421.pt" # 第二个YOLOv8部件识别网络的权重文件路径
    begin_time = time.time()
    remove_lines_by_first_digit(file_path=f"output/1st_recognition/labels", new_file_path=f"output/1st_recognition/deleted_labels") # 只保留三类舰船目标，将原txt写为新txt
    process_txt_and_image(txt_folder_path=f"output/1st_recognition/labels", image_folder_path=image_path, output_folder_path=folder_path, image_txt_name=image_txt_name) # 根据新txt从原图路径找图像并切割正框
    #crop_rotated_object(txt_folder_path=f"output/1st_recognition/deleted_labels", image_folder_path=slices_path,
                          #output_folder_path=folder_path)  # 根据新txt从原图路径找图像并切割旋转框

    # 量化
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        with rasterio.open(file_path) as dataset:
            image = dataset.read(1)  # 读取第一个波段
        name = file.rsplit('.', 1)[0]
        process_image(image, 1024, name, file_dir) # 补全

    nd_time = time.time()
    component_recognition(component_recognition_weight_path, file_dir, output_dir=f"output", name=f"2nd_recognition") # 量化后目标部件识别

    rd_time = time.time()
    component_txt_file = f"output/2nd_recognition/labels" # 部件识别输出txt结果路径
    with open('correct_output.txt', 'w', encoding='utf-8') as correct_file: # 输出校正后目标识别结果
        content = ""
        for file in os.listdir(component_txt_file):
            file_path_com = os.path.join(component_txt_file, file)
            base_name = file.rsplit('.', 1)[0]
            #new_name = base_name.split('_')[-2] # 原识别结果
            new_name = base_name.split('_')[-3]  # 原识别结果
            component_data = read_txt_files(file_path_com, threshold=0.5, name=new_name) # 读取部件，多字典列表
            direction = get_order(component_data) # 部件排列方向x或y
            correct_dict = correct_recognition(direction, component_data, dis_threshold=2) # 校正，输出识别结果校正后的多字典列表
            correct_class = correct_dict[0]["class_id"]
            content += f"{base_name}:{correct_class}\n"
        correct_file.write(content)
    end_time = time.time()
    process = [nd_time-begin_time, rd_time-begin_time, end_time-begin_time]
    print("切割拼图时间：%.2f", process[0])
    print("部件识别时间：%.2f", process[1]-process[0])
    print("识别校正时间：%.2f", process[2]-process[1])
    print("总时间：%.2f", process[2])
