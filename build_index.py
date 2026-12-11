"""Build the visual-similarity index from the training split saved by the notebook.

Usage:
  python build_index.py --ckpt best_model_grouped.pth --split train_split_grouped.csv \
      [--old-root /kaggle/input/datasets/lukaanicin/book-covers-dataset/book-covers --new-root D:/book-covers]
Writes index.npz (embeddings, paths, groups).
"""
import argparse
import numpy as np
import pandas as pd
import torch
from PIL import Image
from model_utils import load_checkpoint, embed_fn

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="best_model_grouped.pth")
ap.add_argument("--split", default="train_split_grouped.csv")
ap.add_argument("--old-root", default=None, help="path prefix stored in the CSV (Kaggle)")
ap.add_argument("--new-root", default=None, help="where the images live on this machine")
ap.add_argument("--max-per-group", type=int, default=300, help="limit images per group to keep it fast")
ap.add_argument("--out", default="index.npz")
a = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model, backbone, idx_to_class, tfm = load_checkpoint(a.ckpt, device)
embed = embed_fn(model, backbone)

df = pd.read_csv(a.split)
df = df.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), a.max_per_group), random_state=42))
paths = df["filepath"].tolist()
if a.old_root and a.new_root:
    paths = [p.replace(a.old_root, a.new_root) for p in paths]

vecs, keep_paths, groups = [], [], []
with torch.no_grad():
    for p, g in zip(paths, df["label"].tolist()):
        try:
            x = tfm(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
        except Exception:
            continue
        v = embed(x).cpu().numpy()[0]
        vecs.append(v / (np.linalg.norm(v) + 1e-9))
        keep_paths.append(p)
        groups.append(g)

np.savez(a.out, emb=np.stack(vecs).astype("float32"), paths=np.array(keep_paths), groups=np.array(groups))
print(f"Indexed {len(vecs)} covers -> {a.out}")
