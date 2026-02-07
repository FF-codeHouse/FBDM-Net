import os
import re

def custom_sort_key(filename):
    """
    自定义排序键，正确处理带下划线的文件名（如1_2, 1_10, 1_100）
    """
    # 移除扩展名
    name_without_ext = os.path.splitext(filename)[0]
    
    # 尝试匹配 pattern: number_number
    match = re.match(r'(\d+)_(\d+)', name_without_ext)
    
    if match:
        # 如果是 videoId_frameId 格式
        video_id = int(match.group(1))
        frame_id = int(match.group(2))
        return (video_id, frame_id)
    else:
        # 其他格式按字符串排序
        return (0, filename)

def sort_and_save_file_list(folder_path, output_file=None):
    """
    对文件夹中的文件进行重新排序并保存结果
    
    Args:
        folder_path: 文件夹路径
        output_file: 输出文件路径，如果为None则打印到控制台
    """
    if not os.path.exists(folder_path):
        print(f"错误: 文件夹不存在: {folder_path}")
        return []
    
    # 获取所有文件
    files = [f for f in os.listdir(folder_path)]
    
    if not files:
        print(f"文件夹为空: {folder_path}")
        return []
    
    # 使用自定义排序
    sorted_files = sorted(files, key=custom_sort_key)
    
    # 输出结果
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"文件夹: {folder_path}\n")
            f.write(f"文件总数: {len(sorted_files)}\n")
            f.write("=" * 60 + "\n")
            for i, filename in enumerate(sorted_files):
                f.write(f"{i:4d}. {filename}\n")
        print(f"排序结果已保存到: {output_file}")
    else:
        print(f"\n文件夹: {folder_path}")
        print(f"文件总数: {len(sorted_files)}")
        print("=" * 60)
        for i, filename in enumerate(sorted_files[:50]):  # 只显示前50个
            print(f"{i:4d}. {filename}")
        if len(sorted_files) > 50:
            print(f"... 还有 {len(sorted_files) - 50} 个文件")
    
    return sorted_files

def check_sorting_sequence(folder_path):
    """
    检查排序序列是否正确
    """
    if not os.path.exists(folder_path):
        return
    
    files = [f for f in os.listdir(folder_path)]
    sorted_files = sorted(files, key=custom_sort_key)
    
    print(f"\n检查 {folder_path} 中的排序:")
    
    # 查找关键文件
    key_files = []
    for i, filename in enumerate(sorted_files):
        # 查找包含特定数字的文件
        if any(str(num) in filename for num in [59, 60, 6]):
            key_files.append((i, filename))
    
    for idx, filename in key_files:
        print(f"\n位置 {idx}: {filename}")
        
        # 显示前后5个文件
        start = max(0, idx - 3)
        end = min(len(sorted_files), idx + 4)
        
        for i in range(start, end):
            marker = " -> " if i == idx else "    "
            print(f"{marker}{i:4d}. {sorted_files[i]}")

def main():
    """主函数"""
    # 设置你的文件夹路径
    images_folder = "SYS100/val_total/images/"
    labels_folder = "SYS100/val_total/labels/"
    
    print("=" * 70)
    print("文件重新排序工具")
    print("=" * 70)
    
    # 检查文件夹是否存在
    folders = [images_folder, labels_folder]
    folder_names = ["图像文件夹", "标签文件夹"]
    
    for folder, name in zip(folders, folder_names):
        if os.path.exists(folder):
            print(f"\n✓ {name}: {folder}")
            file_count = len([f for f in os.listdir(folder)])
            print(f"  文件数量: {file_count}")
        else:
            print(f"\n✗ {name}不存在: {folder}")
    
    print("\n" + "=" * 70)
    
    # 对每个文件夹进行排序
    for folder in folders:
        if os.path.exists(folder):
            print(f"\n处理文件夹: {folder}")
            
            # 排序并显示结果
            sorted_files = sort_and_save_file_list(folder)
            
            # 检查关键序列
            check_sorting_sequence(folder)
            
            # 创建排序后的文件列表txt
            output_file = f"{folder}_sorted_list.txt"
            sort_and_save_file_list(folder, output_file)
    
    print("\n" + "=" * 70)
    print("排序完成！")
    print("=" * 70)
    
    # 显示生成的排序文件
    print("\n生成的排序列表文件:")
    for folder in folders:
        if os.path.exists(folder):
            output_file = f"{folder}_sorted_list.txt"
            if os.path.exists(output_file):
                print(f"  {output_file}")

if __name__ == "__main__":
    main()