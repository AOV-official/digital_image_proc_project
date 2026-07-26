import cv2
import os
import shutil
import random
from tqdm import tqdm


def add_mosaic_to_center(img_path, output_path, mosaic_size=10, mosaic_ratio=0.3):
    """
    在图像中央区域添加马赛克
    """

    img = cv2.imread(img_path)

    if img is None:
        print(f"无法读取图片: {img_path}")
        return False

    h, w = img.shape[:2]

    # 中心坐标
    center_h, center_w = h // 2, w // 2

    half_size_h = int(h * mosaic_ratio / 2)
    half_size_w = int(w * mosaic_ratio / 2)

    y1 = max(0, center_h - half_size_h)
    y2 = min(h, center_h + half_size_h)

    x1 = max(0, center_w - half_size_w)
    x2 = min(w, center_w + half_size_w)

    # 中心区域
    roi = img[y1:y2, x1:x2].copy()

    # 马赛克
    small_h = max(1, roi.shape[0] // mosaic_size)
    small_w = max(1, roi.shape[1] // mosaic_size)

    small_roi = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)

    mosaic_roi = cv2.resize(
        small_roi, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST
    )

    img[y1:y2, x1:x2] = mosaic_roi

    cv2.imwrite(output_path, img)

    return True


def create_dataset(
    image_dir,
    output_dir,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    mosaic_size=10,
    mosaic_ratio=0.3,
):
    """
    创建mosaic人脸恢复数据集

    image_dir:
        CelebA原始图片目录

    output_dir:
        输出dataset目录
    """

    # 获取所有图片

    images = [
        f
        for f in os.listdir(image_dir)
        if f.lower().endswith((".jpg", ".png", ".jpeg"))
    ]

    print(f"发现图片数量: {len(images)}")

    # 随机打乱

    random.shuffle(images)

    total = len(images)

    train_num = int(total * train_ratio)
    val_num = int(total * val_ratio)

    splits = {
        "train": images[:train_num],
        "validate": images[train_num : train_num + val_num],
        "test": images[train_num + val_num :],
    }

    # 创建目录

    for split in splits:

        os.makedirs(os.path.join(output_dir, split, "mosaiced"), exist_ok=True)

        os.makedirs(os.path.join(output_dir, split, "unmosaiced"), exist_ok=True)

    # 开始处理

    for split, file_list in splits.items():

        print(f"\n处理 {split}: {len(file_list)} 张")

        for filename in tqdm(file_list):

            src_path = os.path.join(image_dir, filename)

            # 保存原图

            dst_clean = os.path.join(output_dir, split, "unmosaiced", filename)

            shutil.copy(src_path, dst_clean)

            # 生成马赛克图

            dst_mosaic = os.path.join(output_dir, split, "mosaiced", filename)

            add_mosaic_to_center(src_path, dst_mosaic, mosaic_size, mosaic_ratio)

    print("\n数据集创建完成!")
    print(output_dir)


if __name__ == "__main__":

    # CelebA原始图片路径

    celeba_path = r"./data_set/img_align_celeba"

    # 输出路径

    save_path = r"./data_set/CelebA_Mosaic_Dataset"

    create_dataset(
        image_dir=celeba_path,
        output_dir=save_path,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        mosaic_size=10,
        mosaic_ratio=0.3,
    )
