import os
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from torchvision import transforms

from torch.amp import autocast, GradScaler

from PIL import Image

from tqdm import tqdm

# ============================
# Dataset
# ============================


class MosaicDataset(Dataset):

    def __init__(self, root):

        self.mosaic_dir = os.path.join(root, "mosaiced")

        self.clean_dir = os.path.join(root, "unmosaiced")

        self.images = sorted(os.listdir(self.mosaic_dir))

        self.transform = transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):

        return len(self.images)

    def __getitem__(self, idx):

        name = self.images[idx]

        mosaic_path = os.path.join(self.mosaic_dir, name)

        clean_path = os.path.join(self.clean_dir, name)

        mosaic = Image.open(mosaic_path).convert("RGB")

        clean = Image.open(clean_path).convert("RGB")

        mosaic = self.transform(mosaic)

        clean = self.transform(clean)

        return mosaic, clean


# ============================
# UNet Baseline
# ============================


class ConvBlock(nn.Module):

    def __init__(self, in_c, out_c):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):

        return self.block(x)


class UNet(nn.Module):

    def __init__(self):

        super().__init__()

        # Encoder

        self.e1 = ConvBlock(3, 64)

        self.e2 = ConvBlock(64, 128)

        self.e3 = ConvBlock(128, 256)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck

        self.mid = ConvBlock(256, 512)

        # Decoder

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)

        self.d3 = ConvBlock(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)

        self.d2 = ConvBlock(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)

        self.d1 = ConvBlock(128, 64)

        self.out = nn.Conv2d(64, 3, 1)

    def forward(self, x):

        e1 = self.e1(x)

        e2 = self.e2(self.pool(e1))

        e3 = self.e3(self.pool(e2))

        mid = self.mid(self.pool(e3))

        d3 = self.up3(mid)

        d3 = torch.cat([d3, e3], dim=1)

        d3 = self.d3(d3)

        d2 = self.up2(d3)

        d2 = torch.cat([d2, e2], dim=1)

        d2 = self.d2(d2)

        d1 = self.up1(d2)

        d1 = torch.cat([d1, e1], dim=1)

        d1 = self.d1(d1)

        out = torch.sigmoid(self.out(d1))

        return out


# ============================
# Train
# ============================


def train():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_set = MosaicDataset("./data_set/CelebA_Mosaic_Dataset/train")

    val_set = MosaicDataset("./data_set/CelebA_Mosaic_Dataset/validate")

    train_loader = DataLoader(train_set, batch_size=27, shuffle=True, num_workers=16)

    val_loader = DataLoader(val_set, batch_size=27, shuffle=False, num_workers=16)

    model = UNet().to(device)

    criterion = nn.L1Loss()

    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)

    scaler = GradScaler()

    epochs = 1

    best_loss = 999

    for epoch in range(epochs):

        # train

        model.train()

        train_loss = 0

        loop = tqdm(train_loader)

        for x, y in loop:

            x = x.to(device, non_blocking=True)

            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()

            with autocast(device_type=device):
                pred = model(x)
                loss = criterion(pred, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

            loop.set_description(f"Epoch {epoch+1}")

        train_loss /= len(train_loader)

        # validation

        model.eval()

        val_loss = 0

        with torch.no_grad():

            for x, y in val_loader:

                x = x.to(device, non_blocking=True)

                y = y.to(device, non_blocking=True)

                with autocast(device_type=device):
                    pred = model(x)
                    loss = criterion(pred, y)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(f"""
Epoch {epoch+1}

Train Loss:{train_loss:.5f}

Val Loss:{val_loss:.5f}

""")

        if val_loss < best_loss:

            best_loss = val_loss

            torch.save(model.state_dict(), "baseline_unet_best.pth")

            print("模型保存")


if __name__ == "__main__":

    train()
