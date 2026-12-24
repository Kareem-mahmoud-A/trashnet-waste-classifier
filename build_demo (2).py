"""Build index.html for the TrashNet page.

    python build_demo.py

Reads the evaluation files that train_cnn.py and baseline_lr.py wrote and inlines
them into the template. Nothing is recomputed and nothing is invented: the page
shows the confusion matrix, the per-class scores, the confidence bands and the
training curve exactly as they were recorded, and the build fails if any pinned
figure moves.
"""

import json
from pathlib import Path

cnn = json.loads(Path("cnn_metrics.json").read_text())
base = json.loads(Path("baseline_metrics.json").read_text())
preds = json.loads(Path("predictions.json").read_text())
hist = json.loads(Path("cnn_history.json").read_text())

# Figures published on the page. A retrain that moves one of these stops the build.
assert round(cnn["accuracy"], 4) == 0.6842, cnn["accuracy"]
assert round(cnn["macro_f1"], 4) == 0.6718, cnn["macro_f1"]
assert round(cnn["top3_accuracy"], 4) == 0.9342, cnn["top3_accuracy"]
assert cnn["params"] == 288678, cnn["params"]
assert cnn["test_n"] == 380, cnn["test_n"]
assert cnn["epochs"] == 30, cnn["epochs"]
assert round(base["accuracy"], 4) == 0.4789, base["accuracy"]
assert round(base["macro_f1"], 4) == 0.4552, base["macro_f1"]
assert base["n_features"] == 3120, base["n_features"]

classes = cnn["classes"]
cm = cnn["confusion_matrix"]
assert len(classes) == 6 and len(cm) == 6
assert sum(sum(row) for row in cm) == cnn["test_n"], sum(sum(row) for row in cm)
assert all(len(row) == 6 for row in cm)
assert len(preds["items"]) == cnn["test_n"], len(preds["items"])
assert preds["classes"] == classes
assert len(hist) == cnn["epochs"], len(hist)
assert round(cnn["per_class"]["trash"]["precision"], 4) == 0.3750, cnn["per_class"]["trash"]["precision"]

payload = {
    "cnn": {
        "classes": classes,
        "accuracy": cnn["accuracy"],
        "macro_f1": cnn["macro_f1"],
        "top3_accuracy": cnn["top3_accuracy"],
        "params": cnn["params"],
        "epochs": cnn["epochs"],
        "test_n": cnn["test_n"],
        "confusion_matrix": cm,
        "per_class": cnn["per_class"],
    },
    "base": {
        "accuracy": base["accuracy"],
        "macro_f1": base["macro_f1"],
        "n_features": base["n_features"],
        "per_class": base["per_class"],
    },
    "preds": {"classes": preds["classes"], "items": preds["items"]},
    "hist": [{"epoch": e["epoch"], "train_loss": e["train_loss"], "val_macro_f1": e["val_macro_f1"], "val_acc": e["val_acc"]} for e in hist],
}

template = Path("demo_template.html").read_text()
assert "__DATA__" in template, "template lost its payload placeholder"
html = template.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
Path("index.html").write_text(html)
print(f"wrote index.html {len(html):,} bytes · {cnn['test_n']} test photos · {len(hist)} epochs")
