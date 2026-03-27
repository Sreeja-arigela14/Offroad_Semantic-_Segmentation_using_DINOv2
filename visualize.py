import torch
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from train_segmentation import MaskDataset, SegHead, value_map
import numpy as np

# ==============================
# CONFIG
# ==============================

H, W = 224, 224
NUM_CLASSES = len(value_map)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================
# TRANSFORM
# ==============================

transform = transforms.Compose([
    transforms.Resize((H, W)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==============================
# DATASET
# ==============================

val_dir = "Offroad_Segmentation_Training_Dataset/val"
val_ds = MaskDataset(val_dir, transform)
val_loader = DataLoader(val_ds, batch_size=2)

# ==============================
# LOAD BACKBONE
# ==============================

print("Loading DINOv2...")
backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
backbone.eval().to(device)

# get embedding dim
imgs, _ = next(iter(val_loader))
imgs = imgs.to(device)

with torch.no_grad():
    feats = backbone.forward_features(imgs)["x_norm_patchtokens"]

emb_dim = feats.shape[2]

# ==============================
# LOAD MODEL
# ==============================

model = SegHead(emb_dim, NUM_CLASSES, H//14, W//14)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.to(device)
model.eval()

print("Model loaded!")

# ==============================
# VISUALIZATION
# ==============================

imgs, masks = next(iter(val_loader))
imgs = imgs.to(device)

with torch.no_grad():
    feats = backbone.forward_features(imgs)["x_norm_patchtokens"]
    preds = model(feats)
    preds = torch.argmax(preds, dim=1).cpu()

imgs = imgs.cpu()

for i in range(min(3, imgs.shape[0])):
    plt.figure(figsize=(10,3))

    plt.subplot(1,3,1)
    plt.imshow(imgs[i].permute(1,2,0))
    plt.title("Input")

    plt.subplot(1,3,2)
    plt.imshow(masks[i])
    plt.title("Ground Truth")

    plt.subplot(1,3,3)
    plt.imshow(preds[i])
    plt.title("Prediction")

    plt.show()