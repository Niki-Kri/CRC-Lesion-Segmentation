"""Step 2 (Niki): run the trained network once on the calibration/test pool and
compress every probability map into per-image histograms.

Why histograms: the mask C_lambda(x) = {u : p_u(x) >= 1 - lambda} only depends on
how many lesion pixels / all pixels lie above each threshold. Storing a
1000-bin histogram per image lets us evaluate ANY lambda for ANY of the 1000
random calibration/test splits in milliseconds, without re-running the CNN.

Output: pool_stats.npz with
    fg_hist   [N, B]  counts of TRUE-lesion pixels per probability bin
    all_hist  [N, B]  counts of ALL pixels per probability bin
    true_area [N]     |Y| in pixels
    feats     [N, F]  cheap image features for the domain classifier (shift study)
"""
import json
import numpy as np
import torch
import segmentation_models_pytorch as smp
from train import ISIC, SIZE

B = 1000


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pool = json.load(open("split.json"))["pool"]
    model = smp.Unet("resnet34", encoder_weights=None, classes=1).to(dev)
    model.load_state_dict(torch.load("unet_isic.pt", map_location=dev))
    model.eval()
    ds = ISIC(pool, aug=False)
    fg_hist, all_hist, true_area, feats = [], [], [], []
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    with torch.no_grad():
        for i in range(len(ds)):
            x, y = ds[i]
            p = torch.sigmoid(model(x[None].to(dev)))[0, 0].cpu().numpy().ravel()
            y = y.numpy().ravel() > 0.5
            bins = np.minimum((p * B).astype(int), B - 1)
            fg_hist.append(np.bincount(bins[y], minlength=B))
            all_hist.append(np.bincount(bins, minlength=B))
            true_area.append(y.sum())
            img = x.numpy().transpose(1, 2, 0) * std + mean
            pred_frac = (p >= 0.5).mean()
            feats.append(np.concatenate([img.mean((0, 1)), img.std((0, 1)),
                                         [np.log(pred_frac + 1e-4), p.max(), p[p >= 0.5].mean() if pred_frac > 0 else 0]]))
            if i % 200 == 0:
                print(f"{i}/{len(ds)}")
    np.savez_compressed("pool_stats.npz", fg_hist=np.array(fg_hist), all_hist=np.array(all_hist),
                        true_area=np.array(true_area), feats=np.array(feats), size=SIZE)
    print("saved pool_stats.npz")


if __name__ == "__main__":
    main()
