"""Build a stratified 70/15/15 split of TrashNet at 96x96, saved as .npz.

Run: python prep_data.py  (expects ./dataset-resized/<class>/*.jpg)
"""
import os, json, numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = "dataset-resized"
SIZE = 96
CLASSES = sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)))
rng = 42

X, y = [], []
for ci, c in enumerate(CLASSES):
    for f in sorted(os.listdir(os.path.join(ROOT, c))):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        im = Image.open(os.path.join(ROOT, c, f)).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        X.append(np.asarray(im, dtype=np.uint8))
        y.append(ci)
X = np.stack(X); y = np.array(y, dtype=np.int64)
print("images", X.shape, "classes", CLASSES)

idx = np.arange(len(y))
tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=rng)
va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=rng)
for name, sel in (("train", tr), ("val", va), ("test", te)):
    np.savez_compressed(f"{name}.npz", x=X[sel], y=y[sel])
    print(name, len(sel), np.bincount(y[sel]).tolist())
json.dump({"classes": CLASSES, "size": SIZE, "seed": rng,
           "counts": {"train": len(tr), "val": len(va), "test": len(te)}},
          open("split.json", "w"), indent=2)
