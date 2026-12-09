
import argparse, glob, os, json
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import segmentation_models_pytorch as smp

SIZE = 192
SEED = 0


def list_pairs(img_dir, mask_dir):
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    pairs = []
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        m = os.path.join(mask_dir, stem + "_segmentation.png")
        if os.path.exists(m):
            pairs.append((p, m))
    return pairs


def make_split(pairs, out="split.json"):
    """50% train / 50% pool. The pool is later split many times into calibration/test."""
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(pairs))
    half = len(pairs) // 2
    split = {"train": [pairs[i] for i in idx[:half]], "pool": [pairs[i] for i in idx[half:]]}
    json.dump(split, open(out, "w"))
    return split


class ISIC(Dataset):
    def __init__(self, pairs, aug=False):
        self.pairs, self.aug = pairs, aug

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        x = np.asarray(Image.open(ip).convert("RGB").resize((SIZE, SIZE)), np.float32) / 255.0
        y = (np.asarray(Image.open(mp).convert("L").resize((SIZE, SIZE), Image.NEAREST)) > 127).astype(np.float32)
        if self.aug:
            if np.random.rand() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if np.random.rand() < 0.5:
                x, y = x[::-1], y[::-1]
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        return torch.tensor(x.transpose(2, 0, 1).copy(), dtype=torch.float32), torch.tensor(y.copy())[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--mask_dir", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    split = make_split(list_pairs(a.img_dir, a.mask_dir))
    print(f"train={len(split['train'])}  pool={len(split['pool'])}")
    dl = DataLoader(ISIC(split["train"], aug=True), batch_size=16, shuffle=True, num_workers=2)

    model = smp.Unet("resnet34", encoder_weights="imagenet", classes=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 3e-4)
    dice = smp.losses.DiceLoss("binary")
    bce = nn.BCEWithLogitsLoss()
    for ep in range(a.epochs):
        model.train(); tot = 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            loss = bce(out, y) + dice(out, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x)
        print(f"epoch {ep+1}/{a.epochs}  loss={tot/len(dl.dataset):.4f}")
    torch.save(model.state_dict(), "unet_isic.pt")
    print("saved unet_isic.pt")


if __name__ == "__main__":
    main()
