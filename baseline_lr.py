"""Baseline: logistic regression on downsampled pixels + colour histograms.

This is the "no deep learning" reference the CNN has to beat.
Run: python baseline_lr.py
"""
import json, numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

def feats(x):
    small = np.stack([np.asarray(Image.fromarray(im).resize((32, 32), Image.BILINEAR),
                                dtype=np.float32).ravel() / 255.0 for im in x])
    hists = []
    for im in x:
        a = im.reshape(-1, 3)
        h = np.concatenate([np.histogram(a[:, c], bins=16, range=(0, 256))[0] / a.shape[0]
                            for c in range(3)])
        hists.append(h)
    return np.hstack([small, np.asarray(hists, dtype=np.float32)])

d = {k: np.load(f"{k}.npz") for k in ("train", "val", "test")}
classes = json.load(open("split.json"))["classes"]
Xtr, ytr = feats(d["train"]["x"]), d["train"]["y"]
Xte, yte = feats(d["test"]["x"]), d["test"]["y"]
clf = LogisticRegression(max_iter=3000, C=1.0, n_jobs=1)
clf.fit(Xtr, ytr)
pred = clf.predict(Xte)
out = {
    "model": "logistic regression on 32x32 pixels + 16-bin colour histograms",
    "n_features": int(Xtr.shape[1]),
    "accuracy": float(accuracy_score(yte, pred)),
    "macro_f1": float(f1_score(yte, pred, average="macro")),
    "confusion_matrix": confusion_matrix(yte, pred).tolist(),
    "per_class": classification_report(yte, pred, target_names=classes, output_dict=True, zero_division=0),
}
json.dump(out, open("baseline_metrics.json", "w"), indent=2)
print(json.dumps({k: out[k] for k in ("accuracy", "macro_f1")}, indent=0))
print(classification_report(yte, pred, target_names=classes, zero_division=0))
