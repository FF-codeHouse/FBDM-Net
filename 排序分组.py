import os
from collections import defaultdict


def simple_organize(input_file="VOCdevkit/VOC2007/ImageSets/Main/test.txt", output_dir="prefix_files"):
    """最简单的版本：按前缀分组并保存"""
    os.makedirs(output_dir, exist_ok=True)

    with open(input_file, 'r') as f:
        groups = defaultdict(list)
        for line in (l.strip() for l in f if l.strip()):
            if '_' in line:
                prefix = line.split('_')[0]  # 获取前缀
                groups[prefix].append(line)
            else:
                groups['no_prefix'].append(line)

    # 按前缀排序并保存
    for prefix, lines in sorted(groups.items()):
        filename = f"{prefix}.txt" if prefix != 'no_prefix' else "no_prefix.txt"
        filepath = os.path.join(output_dir, filename)

        # 每组内排序
        sorted_lines = sorted(lines,
                              key=lambda x: int(x.split('_')[1]) if '_' in x and x.split('_')[1].isdigit() else x)

        with open(filepath, 'w') as f:
            f.write('\n'.join(sorted_lines))

        print(f"创建: {filename} ({len(sorted_lines)} 行)")

    print(f"\n完成！文件保存在 '{output_dir}' 文件夹")


# 直接运行
simple_organize()