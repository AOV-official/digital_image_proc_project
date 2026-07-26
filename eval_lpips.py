import os
import argparse
import torch
import lpips

from PIL import Image
from torchvision import transforms
from tqdm import tqdm


# ===============================
# 图片读取
# ===============================
def load_image(path, size=None):
    """
    LPIPS 输入:
    [-1,1], RGB, BCHW
    """

    img = Image.open(path).convert("RGB")

    if size is not None:
        img = img.resize(
            size,
            Image.BICUBIC
        )

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    img = transform(img)

    return img.unsqueeze(0)


# ===============================
# 获取图片列表
# ===============================
def get_images(folder):

    exts = [".jpg", ".jpeg", ".png", ".bmp"]

    files = []

    for f in os.listdir(folder):

        if os.path.splitext(f)[1].lower() in exts:
            files.append(f)

    return sorted(files)


# ===============================
# LPIPS评估
# ===============================
def evaluate(gt_dir, mosaic_dir, restored_dir, device):

    print("=" * 70)
    print("LPIPS Evaluation")
    print("=" * 70)

    print("Ground Truth folder:")
    print(gt_dir)

    print("\nMosaic folder:")
    print(mosaic_dir)

    print("\nRestored folder:")
    print(restored_dir)

    print("=" * 70)

    loss_fn = lpips.LPIPS(net="alex").to(device)

    loss_fn.eval()

    gt_files = get_images(gt_dir)

    if len(gt_files) == 0:
        raise RuntimeError("No images found!")

    total_mosaic = 0
    total_restore = 0

    count = 0

    print("\nStart evaluating...\n")

    with torch.no_grad():

        for name in tqdm(gt_files):

            gt_path = os.path.join(gt_dir, name)

            mosaic_path = os.path.join(mosaic_dir, name)

            restore_path = os.path.join(restored_dir, name)

            # 检查文件
            if not os.path.exists(mosaic_path):
                print("Missing mosaic:", name)
                continue

            if not os.path.exists(restore_path):
                print("Missing restored:", name)
                continue

            gt_img = Image.open(gt_path)

            w,h = gt_img.size

            gt = load_image(gt_path).to(device)

            mosaic = load_image(mosaic_path, size=(w, h)).to(device)

            restored = load_image(restore_path, size=(w, h)).to(device)

            # mosaic 和 gt距离
            lpips_mosaic = loss_fn(mosaic, gt)

            # 恢复结果和gt距离
            lpips_restore = loss_fn(restored, gt)

            total_mosaic += lpips_mosaic.item()

            total_restore += lpips_restore.item()

            count += 1

    avg_mosaic = total_mosaic / count
    avg_restore = total_restore / count

    print("\n")
    print("=" * 70)

    print("Images evaluated:", count)

    print()

    print("Average LPIPS (Mosaic -> GT): %.6f" % avg_mosaic)

    print("Average LPIPS (Restored -> GT): %.6f" % avg_restore)

    improvement = avg_mosaic - avg_restore

    print()

    print("LPIPS improvement:" "%.6f" % improvement)

    print("=" * 70)


# ===============================
# main
# ===============================
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate image mosaic restoration using LPIPS"
    )

    parser.add_argument("--gt", required=True, help="Ground truth folder")

    parser.add_argument("--mosaic", required=True, help="Mosaic image folder")

    parser.add_argument("--restored", required=True, help="Restored image folder")

    parser.add_argument("--gpu", default="0")

    args = parser.parse_args()

    device = torch.device("cuda:" + args.gpu if torch.cuda.is_available() else "cpu")

    evaluate(args.gt, args.mosaic, args.restored, device)
