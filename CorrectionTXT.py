# 根据txt索引，输出校正后的txt结果
import os


def replace_first_value(input_file, origin_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        lines_in = f.readlines()
    replace_info = {}
    for line in lines_in:
        parts1 = line.strip().split(':')
        if len(parts1) == 2:
            replace_factor = int(parts1[-1])
            # 解析行号，提取行号作为键
            replace_count = int(parts1[0].split('_')[-2])  # 根据实际格式调整索引
            replace_info[replace_count] = replace_factor

    new_lines = []
    with open(origin_file, 'r', encoding='utf-8') as f:
        lines_origin = f.readlines()

    for i, line in enumerate(lines_origin):
        values = line.strip().split()
        replacement = replace_info.get(i+1, 3)  # 默认替换为3

        if values:  # 确保至少有一个元素可替换
            values[0] = str(replacement)
            new_line = ' '.join(values) + '\n'
        else:
            new_line = line  # 处理空行或无效行

        new_lines.append(new_line)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)


if __name__ == '__main__':

    txt_name = 'GF3_KAS_SL_026551_E104.0_N1.3_20210825_L1A_HH_L10005841482_Amp_GEC_Geocode.txt'
    correct_recognition_dir = os.path.join("compare/correct-txt", txt_name)  # 校正txt路径
    origin_recognition_dir = os.path.join("compare/pred-txt", txt_name)  # 原始txt路径
    input_txt_dir = f"correct_output.txt"  # 输入txt路径
    # 根据原始txt命名
    replace_first_value(input_txt_dir, origin_recognition_dir, correct_recognition_dir)
