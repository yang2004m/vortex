import os
import shutil
import random


def sample_images_per_class(source_root, target_root, sample_num=20):
    """
    从源文件夹的每一类中选取指定数量的图片，保持文件夹结构复制到目标文件夹
    :param source_root: 源test文件夹路径（包含各类别子文件夹）
    :param target_root: 目标文件夹路径（将生成与源一致的类别子文件夹）
    :param sample_num: 每类选取的图片数量，默认20
    """
    # 定义常见图片后缀（可根据实际情况扩展）
    image_extensions = ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp')

    # 遍历test下的所有类别文件夹
    for class_name in os.listdir(source_root):
        # 源类别文件夹的完整路径
        source_class_dir = os.path.join(source_root, class_name)
        # 跳过非文件夹（若test下有非类别文件）
        if not os.path.isdir(source_class_dir):
            continue

        # 步骤1：获取该类别下的所有图片文件
        image_files = []
        for file_name in os.listdir(source_class_dir):
            # 过滤：仅保留图片文件（不区分大小写）
            if file_name.lower().endswith(image_extensions):
                image_files.append(file_name)

        # 检查该类别是否有图片
        if len(image_files) == 0:
            print(f"⚠️ 类别 {class_name} 中未找到任何图片，跳过该类别")
            continue

        # 步骤2：随机选取最多sample_num张图片（不足则全选）
        actual_sample = min(sample_num, len(image_files))
        selected_files = random.sample(image_files, actual_sample)
        print(f"🔍 类别 {class_name}：找到 {len(image_files)} 张图，选取 {actual_sample} 张")

        # 步骤3：创建目标文件夹对应的类别子文件夹
        target_class_dir = os.path.join(target_root, class_name)
        os.makedirs(target_class_dir, exist_ok=True)

        # 步骤4：复制选中的图片到目标类别文件夹
        for idx, file_name in enumerate(selected_files, 1):
            source_file_path = os.path.join(source_class_dir, file_name)
            target_file_path = os.path.join(target_class_dir, file_name)
            # 复制文件（保留元数据）
            shutil.copy2(source_file_path, target_file_path)
            # 打印进度（可选）
            # print(f"  复制 {class_name}/{file_name} ({idx}/{actual_sample})")

    print(f"\n✅ 操作完成！已在目标文件夹生成与源一致的结构，每类选取了最多{sample_num}张图")
    print(f"   目标文件夹路径：{os.path.abspath(target_root)}")


if __name__ == '__main__':
    # ************************* 需用户自行替换的路径 *************************
    # 源test文件夹路径（请替换为你的test文件夹实际路径）
    source_test_dir = r"D:\Study\classification\data\cat_dog\test"
    # 目标文件夹路径（请替换为你要生成的新文件夹路径）
    target_dir = r"D:\Study\classification\data\cat_dog\test_50"
    # ***********************************************************************

    # 调用函数，每类选取20张图
    sample_images_per_class(source_test_dir, target_dir, sample_num=50)