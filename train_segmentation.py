import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch import nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import os
from tqdm import tqdm

# ==============================
# CONFIG
# ==============================

H, W = 224, 224
BATCH_SIZE = 2
LR = 1e-4
EPOCHS = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==============================
# MASK MAPPING
# ==============================

value_map = {
    0: 0, 100: 1, 200: 2, 300: 3, 500: 4,
    550: 5, 700: 6, 800: 7, 7100: 8, 10000: 9
}

NUM_CLASSES = len(value_map)

def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw, new in value_map.items():
        new_arr[arr == raw] = new
    return new_arr

# ==============================
# DATASET
# ==============================

class MaskDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.img_dir = os.path.join(data_dir, "Color_Images")
        self.mask_dir = os.path.join(data_dir, "Segmentation")
        self.transform = transform
        self.files = os.listdir(self.img_dir)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]

        img_path = os.path.join(self.img_dir, name)
        mask_path = os.path.join(self.mask_dir, name)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        mask = convert_mask(mask)

        if self.transform:
            image = self.transform(image)

        mask = Image.fromarray(mask)
        mask = mask.resize((W, H), resample=Image.NEAREST)
        mask = torch.tensor(np.array(mask)).long()

        return image, mask

# ==============================
# MODEL HEAD
# ==============================

class SegHead(nn.Module):
    def __init__(self, in_ch, out_ch, H, W):
        super().__init__()
        self.H = H
        self.W = W

        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, out_ch, 1)
        )

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        return self.net(x)

# ==============================
# LOSS (CE + DICE)
# ==============================

ce_loss = nn.CrossEntropyLoss()

def loss_fn(pred, target):
    ce = ce_loss(pred, target)

    probs = torch.softmax(pred, dim=1)
    target_onehot = F.one_hot(target, NUM_CLASSES).permute(0,3,1,2).float()

    intersection = (probs * target_onehot).sum(dim=(2,3))
    union = probs.sum(dim=(2,3)) + target_onehot.sum(dim=(2,3))

    dice = 1 - (2 * intersection / (union + 1e-6))
    dice = dice.mean()

    return ce + dice

# ==============================
# IOU
# ==============================

def compute_iou(pred, target):
    pred = torch.argmax(pred, dim=1)

    ious = []
    for cls in range(NUM_CLASSES):
        p = (pred == cls)
        t = (target == cls)

        inter = (p & t).sum().float()
        union = (p | t).sum().float()

        if union == 0:
            continue

        ious.append((inter / union).item())

    return np.mean(ious) if ious else 0

# ==============================
# MAIN
# ==============================

def main():

    transform = transforms.Compose([
        transforms.Resize((H, W)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dir = "Offroad_Segmentation_Training_Dataset/train"
    val_dir = "Offroad_Segmentation_Training_Dataset/val"

    train_ds = MaskDataset(train_dir, transform)
    val_ds = MaskDataset(val_dir, transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    print("Train size:", len(train_ds))
    print("Val size:", len(val_ds))

    # ==============================
    # DINOv2 BACKBONE
    # ==============================

    print("Loading DINOv2...")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    backbone.eval().to(device)

    imgs, _ = next(iter(train_loader))
    imgs = imgs.to(device)

    with torch.no_grad():
        feats = backbone.forward_features(imgs)["x_norm_patchtokens"]

    emb_dim = feats.shape[2]

    model = SegHead(emb_dim, NUM_CLASSES, H//14, W//14).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    best_iou = 0

    # ==============================
    # TRAIN LOOP
    # ==============================

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for imgs, masks in tqdm(train_loader, leave=False):
            imgs, masks = imgs.to(device), masks.to(device)

            with torch.no_grad():
                feats = backbone.forward_features(imgs)["x_norm_patchtokens"]

            preds = model(feats)
            preds = F.interpolate(preds, size=(H, W), mode="bilinear")

            loss = loss_fn(preds, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"\nEpoch {epoch+1} Avg Loss: {avg_loss:.4f}")

        # ==========================
        # VALIDATION
        # ==========================

        model.eval()
        ious = []

        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)

                feats = backbone.forward_features(imgs)["x_norm_patchtokens"]
                preds = model(feats)
                preds = F.interpolate(preds, size=(H, W), mode="bilinear")

                iou = compute_iou(preds, masks)
                ious.append(iou)

        val_iou = np.mean(ious)
        print(f"Val IoU: {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), "best_model.pth")
            print("🔥 Best model saved!")

        scheduler.step()

    print(f"\n🏆 Best IoU achieved: {best_iou:.4f}")

# ==============================

if __name__ == "__main__":
    main()