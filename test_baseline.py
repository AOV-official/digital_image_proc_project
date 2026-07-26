import os
import time

import torch
import torch.nn.functional as F

from PIL import Image

from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio

from tqdm import tqdm

# =====================================================
# 导入你的UNet
# =====================================================

from train_baseline import UNet

# =====================================================
# Dataset
# =====================================================


class TestDataset(Dataset):

    def __init__(self, root):

        self.mosaic_dir = os.path.join(root, "mosaiced")

        self.clean_dir = os.path.join(root, "unmosaiced")

        self.images = sorted(os.listdir(self.mosaic_dir))

        self.transform = transforms.Compose(
            [transforms.Resize((256, 256)), transforms.ToTensor()]
        )

    def __len__(self):

        return len(self.images)

    def __getitem__(self, idx):

        name = self.images[idx]

        mosaic = Image.open(os.path.join(self.mosaic_dir, name)).convert("RGB")

        clean = Image.open(os.path.join(self.clean_dir, name)).convert("RGB")

        mosaic = self.transform(mosaic)

        clean = self.transform(clean)

        return mosaic, clean, name


# =====================================================
# Test
# =====================================================


def test():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------------------------
    # model
    # ---------------------------

    model = UNet().to(device)

    checkpoint = "baseline_unet_best.pth"

    state = torch.load(checkpoint, map_location=device, weights_only=True)

    model.load_state_dict(state)

    model.eval()

    print("Baseline UNet loaded")

    # ---------------------------
    # dataset
    # ---------------------------

    dataset = TestDataset("./data_set/CelebA_Mosaic_Dataset/test")

    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True
    )

    # ---------------------------
    # result
    # ---------------------------

    os.makedirs("./baseline_test_results", exist_ok=True)

    psnr_total = 0

    ssim_total = 0

    l1_total = 0

    total_time = 0

    count = 0

    # ---------------------------
    # warmup
    # ---------------------------

    dummy = torch.randn(1, 3, 256, 256).to(device)

    with torch.no_grad():

        for _ in range(10):

            _ = model(dummy)

    if device == "cuda":

        torch.cuda.synchronize()

    # ---------------------------
    # inference
    # ---------------------------

    with torch.no_grad():

        for mosaic, clean, name in tqdm(loader):

            mosaic = mosaic.to(device, non_blocking=True)

            clean = clean.to(device, non_blocking=True)

            if device == "cuda":

                torch.cuda.synchronize()

            start = time.time()

            pred = model(mosaic)

            if device == "cuda":

                torch.cuda.synchronize()

            end = time.time()

            total_time += end - start

            pred = pred.clamp(0, 1)

            # ----------------------
            # metrics
            # ----------------------

            pred_np = pred[0].cpu().permute(1, 2, 0).numpy()

            clean_np = clean[0].cpu().permute(1, 2, 0).numpy()

            psnr = peak_signal_noise_ratio(clean_np, pred_np, data_range=1)

            ssim = structural_similarity(
                clean_np, pred_np, channel_axis=2, data_range=1
            )

            l1 = F.l1_loss(pred, clean).item()

            psnr_total += psnr

            ssim_total += ssim

            l1_total += l1

            # ----------------------
            # save result
            # ----------------------

            save_img = pred[0].cpu().permute(1, 2, 0).numpy() * 255

            save_img = save_img.astype("uint8")

            Image.fromarray(save_img).save("./baseline_test_results/" + name[0])

            count += 1

    # =====================================================
    # final result
    # =====================================================

    print("\n==============================")

    print("Baseline UNet Test")

    print("Test Images:", count)

    print(f"PSNR: {psnr_total/count:.4f}")

    print(f"SSIM: {ssim_total/count:.4f}")

    print(f"L1: {l1_total/count:.6f}")

    ms = total_time / count * 1000

    fps = 1 / (total_time / count)

    print(f"Inference Time: {ms:.3f} ms/image")

    print(f"FPS: {fps:.2f}")

    print("==============================")


if __name__ == "__main__":

    test()
