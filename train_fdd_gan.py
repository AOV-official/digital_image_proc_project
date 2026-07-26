import os
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from torch.amp import autocast, GradScaler

from PIL import Image

from tqdm import tqdm
from transfer import transfer_weights

from train_baseline import ConvBlock

# =====================================================
# Dataset
# =====================================================


class MosaicDataset(Dataset):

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

        return (self.transform(mosaic), self.transform(clean))


# =====================================================
# Residual Block
# =====================================================


class ResBlock(nn.Module):

    def __init__(self, c):

        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.BatchNorm2d(c),
        )

    def forward(self, x):

        return x + self.net(x)


# =====================================================
# Spatial Encoder
# =====================================================


class SpatialEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.e1 = ConvBlock(3, 64)

        self.e2 = ConvBlock(64, 128)

        self.e3 = ConvBlock(128, 256)

        self.pool = nn.MaxPool2d(2)

    def forward(self, x):

        e1 = self.e1(x)

        e2 = self.e2(self.pool(e1))

        e3 = self.e3(self.pool(e2))

        # 增加bottleneck尺寸
        e3_down = self.pool(e3)

        return e1, e2, e3, e3_down


# =====================================================
# Frequency Encoder FFT
# =====================================================


class FrequencyEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU(),
            # 增加一次downsample
            nn.Conv2d(256, 256, 4, 2, 1),
            nn.ReLU(),
        )

    def forward(self, x):

        # FFT

        freq = torch.fft.fft2(x)

        freq = torch.abs(freq)

        return self.net(freq)


# =====================================================
# Fusion
# =====================================================


class Fusion(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

    def forward(self, s, f):

        x = torch.cat([s, f], dim=1)

        return self.conv(x)


# =====================================================
# Generator Decoder
# =====================================================


class Decoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)

        self.d3 = ConvBlock(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)

        self.d2 = ConvBlock(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)

        self.d1 = ConvBlock(128, 64)

        self.out = nn.Conv2d(64, 3, 1)

    def forward(self, x, e1, e2, e3):

        x = self.up3(x)

        x = torch.cat([x, e3], dim=1)

        x = self.d3(x)

        x = self.up2(x)

        x = torch.cat([x, e2], dim=1)

        x = self.d2(x)

        x = self.up1(x)

        x = torch.cat([x, e1], dim=1)

        x = self.d1(x)

        return torch.sigmoid(self.out(x))


# =====================================================
# FDD Generator
# =====================================================


class FDDGenerator(nn.Module):

    def __init__(self):

        super().__init__()

        self.spatial = SpatialEncoder()

        self.frequency = FrequencyEncoder()

        self.fusion = Fusion()

        self.mid = Bottleneck()

        self.decoder = Decoder()

    def forward(self, x):

        e1, e2, e3, e3_down = self.spatial(x)

        f = self.frequency(x)

        z = self.fusion(e3_down, f)

        z = self.mid(z)

        out = self.decoder(z, e1, e2, e3)

        return out


# =====================================================
# PatchGAN Discriminator
# =====================================================


class Discriminator(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 1, 4),
        )

    def forward(self, x):

        return self.net(x)


# =====================================================
# Bottleneck
# =====================================================


class Bottleneck(nn.Module):

    def __init__(self):

        super().__init__()

        self.mid = ConvBlock(512, 512)

    def forward(self, x):

        return self.mid(x)


# =====================================================
# Frequency Loss
# =====================================================


def frequency_loss(fake, real):

    fake_fft = torch.abs(torch.fft.fft2(fake))

    real_fft = torch.abs(torch.fft.fft2(real))

    return nn.functional.l1_loss(fake_fft, real_fft)


# =====================================================
# Train
# =====================================================


def train():

    device = "cuda"

    train_set = MosaicDataset("./data_set/CelebA_Mosaic_Dataset/train")

    val_set = MosaicDataset("./data_set/CelebA_Mosaic_Dataset/validate")

    train_loader = DataLoader(
        train_set, batch_size=16, shuffle=True, num_workers=16, pin_memory=True
    )

    val_loader = DataLoader(val_set, batch_size=16, shuffle=False, num_workers=16)

    G = FDDGenerator().to(device)

    G = transfer_weights("baseline_unet_best.pth", G)

    D = Discriminator().to(device)

    l1 = nn.L1Loss()

    bce = nn.BCEWithLogitsLoss()

    opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))

    opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

    scaler = GradScaler()

    epochs = 1

    best = 999

    for epoch in range(epochs):

        G.train()

        D.train()

        g_loss_sum = 0

        loop = tqdm(train_loader)

        for mosaic, real in loop:

            mosaic = mosaic.to(device, non_blocking=True)

            real = real.to(device, non_blocking=True)

            # =====================
            # Train D
            # =====================

            with torch.no_grad():

                fake = G(mosaic)

            pred_real = D(real)

            pred_fake = D(fake.detach())

            loss_D = (
                bce(pred_real, torch.ones_like(pred_real))
                + bce(pred_fake, torch.zeros_like(pred_fake))
            ) / 2

            opt_D.zero_grad()

            scaler.scale(loss_D).backward()

            scaler.step(opt_D)

            # =====================
            # Train G
            # =====================

            fake = G(mosaic)

            adv = bce(D(fake), torch.ones_like(D(fake)))

            rec = l1(fake, real)

            freq = frequency_loss(fake, real)

            loss_G = 100 * rec + adv + 10 * freq

            opt_G.zero_grad()

            scaler.scale(loss_G).backward()

            scaler.step(opt_G)

            scaler.update()

            g_loss_sum += loss_G.item()

            loop.set_description(f"Epoch {epoch+1}")

        avg = g_loss_sum / len(train_loader)

        print("G Loss:", avg)

        if avg < best:

            best = avg

            torch.save(G.state_dict(), "FDD_GAN_G_best.pth")

            torch.save(D.state_dict(), "FDD_GAN_D_best.pth")

            print("模型保存")


if __name__ == "__main__":

    train()
