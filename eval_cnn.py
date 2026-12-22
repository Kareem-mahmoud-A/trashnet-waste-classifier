"""Evaluate the trained CNN on the held-out test split and dump predictions."""
import json, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from train_cnn import Net, SIZE

d = np.load("test.npz")
classes = json.load(open("split.json"))["classes"]
x = np.stack([np.asarray(Image.fromarray(im).resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) for im in d["x"]]) / 255.0
xt = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(); y = d["y"]
model = Net(); model.load_state_dict(torch.load("cnn_best.pt")); model.eval()
with torch.no_grad():
    logits = model(xt); prob = F.softmax(logits, 1)
pred = prob.argmax(1).numpy()
top3 = prob.topk(3, 1).indices.numpy()
acc, mf1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
cm = confusion_matrix(y, pred, labels=range(6))
out = {"model": "CNN from scratch (4 conv blocks, 64x64 input, class-weighted CE, flip+shift augmentation)",
       "epochs": 30, "params": sum(p.numel() for p in model.parameters()),
       "test_n": int(len(y)), "accuracy": float(acc), "macro_f1": float(mf1),
       "top3_accuracy": float(np.mean([y[i] in top3[i] for i in range(len(y))])),
       "confusion_matrix": cm.tolist(), "classes": classes,
       "per_class": classification_report(y, pred, target_names=classes, output_dict=True, zero_division=0)}
json.dump(out, open("cnn_metrics.json", "w"), indent=2)
preds = [{"i": int(i), "true": classes[int(y[i])], "pred": classes[int(pred[i])],
          "conf": float(prob[i, pred[i]]), "top3": [classes[int(t)] for t in top3[i]]} for i in range(len(y))]
json.dump({"classes": classes, "items": preds}, open("predictions.json", "w"), indent=0)
print(json.dumps({k: out[k] for k in ("accuracy", "macro_f1", "top3_accuracy", "params", "test_n")}, indent=0))
print(classification_report(y, pred, target_names=classes, zero_division=0))
print("confusion matrix rows=true, cols=pred:", classes)
print(cm)
