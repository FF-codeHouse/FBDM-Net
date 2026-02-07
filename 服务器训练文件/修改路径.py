# def replace_paths_in_txt(file_path, output_path=None):
#     """
#     读取txt文件，将每行的E:/project_/datasets/替换为F:/tmp/

#     Args:
#         file_path: 输入txt文件路径
#         output_path: 输出文件路径（如果为None，则覆盖原文件）
#     """
#     # 如果未指定输出路径，则覆盖原文件
#     if output_path is None:
#         output_path = file_path

#     try:
#         with open(file_path, 'r', encoding='utf-8') as f:
#             lines = f.readlines()

#         # 替换每行的路径前缀
#         modified_lines = []
#         for line in lines:
#             # 去除行尾换行符，进行替换，再加回换行符
#             line = line.rstrip('\n')
#             modified_line = line.replace('/root/3_9\VOCdevkit/VOC2007/JPEGImages\\', '/root/3_9/VOCdevkit/VOC2007/JPEGImages/')
#             modified_lines.append(modified_line)

#         # 写入新文件
#         with open(output_path, 'w', encoding='utf-8') as f:
#             for line in modified_lines:
#                 f.write(line + '\n')

#         print(f"处理完成！共处理 {len(modified_lines)} 行")
#         print(f"结果已保存到：{output_path}")

#     except FileNotFoundError:
#         print(f"错误：找不到文件 {file_path}")
#     except Exception as e:
#         print(f"处理过程中发生错误：{e}")


# # 使用方法示例
# if __name__ == "__main__":
#     # 示例1：直接覆盖原文件
#     # replace_paths_in_txt('input.txt')tmp/TMP/train2.txt

#     # 示例2：保存为新文件
#     # replace_paths_in_txt('TMP/train.txt', 'TMP/train2.txt')
#     replace_paths_in_txt('2007_val.txt', '2007_val.txt')
#     # replace_paths_in_txt('2007_train.txt', '2007_train.txt')
    

    
    
    
    
    
    
    
    
    
##############上面替换，下面修复  
    
import os
import re

def fix_mixed_paths_in_file(file_path):
    """
    修复文件中的混合路径分隔符问题
    
    将类似这样的路径：
    /root/3_9/VOCdevkit/VOC2007/JPEGImages\12_0.jpg
    
    修复为：
    /root/3_9/VOCdevkit/VOC2007/JPEGImages/12_0.jpg
    """
    
    print(f"开始处理文件: {file_path}")
    
    if not os.path.exists(file_path):
        print(f"错误：文件不存在 {file_path}")
        return
    
    # 读取文件
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    fixed_count = 0
    fixed_lines = []
    
    for i, line in enumerate(lines):
        original_line = line.rstrip('\n')
        
        # 检查是否有混合路径分隔符
        if '\\' in original_line and '/' in original_line:
            # 使用正则表达式修复 JPEGImages\12_0.jpg 这种模式
            fixed_line = re.sub(
                r'(JPEGImages)\\',  # 匹配 JPEGImages\ 后面跟着反斜杠
                r'\1/',            # 替换为 JPEGImages/
                original_line
            )
            
            # 额外修复：将所有反斜杠替换为正斜杠
            fixed_line = fixed_line.replace('\\', '/')
            
            fixed_count += 1
            
            if fixed_line != original_line:
                print(f"  第{i+1}行已修复:")
                print(f"    原: {original_line[:80]}...")
                print(f"    新: {fixed_line[:80]}...")
        else:
            fixed_line = original_line
        
        fixed_lines.append(fixed_line)
    
    # 写回文件
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(fixed_lines))
    
    print(f"处理完成！")
    print(f"总行数: {len(fixed_lines)}")
    print(f"修复行数: {fixed_count}")

def fix_all_annotation_files():
    """批量修复所有标注文件"""
    annotation_files = ['2007_val.txt']
    
    for file_name in annotation_files:
        if os.path.exists(file_name):
            print("\n" + "="*60)
            fix_mixed_paths_in_file(file_name)
        else:
            print(f"\n文件不存在: {file_name}")

def check_fixed_result(file_path, sample_count=5):
    """检查修复结果"""
    print(f"\n检查修复结果: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"前{sample_count}行示例:")
    for i, line in enumerate(lines[:sample_count]):
        line = line.strip()
        # 高亮显示可能的问题
        if '\\' in line:
            status = "❌ 仍有反斜杠"
        elif not line.startswith('/root/3_9/VOCdevkit/VOC2007/JPEGImages/'):
            status = "⚠️  路径格式异常"
        else:
            status = "✅ 正常"
        
        print(f"  {i+1}: {line[:70]}... {status}")

if __name__ == "__main__":
    # 方法1：修复单个文件
    # fix_mixed_paths_in_file('2007_val.txt')
    
    # 方法2：批量修复所有文件
    fix_all_annotation_files()
    
    # 检查修复结果
    check_fixed_result('2007_val.txt')