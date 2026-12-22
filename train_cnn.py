"""Small CNN from scratch on TrashNet, 64x64 input, CPU.

Checkpoints every epoch so the run can be split across several calls:
  python train_cnn.py --epochs 30 --max-seconds 100
Resumes from cnn_state.pt automatically; keeps the best-val-macro-F1 weights in cnn_best.pt.
"""
import argparse, json, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score, accuracy_score

torch.set_num_threads(1)
SIZE = 64

def load(split):
    d = np.load(f"{split}.npz")
    x = np.stack([np.asarray(Image.fromarray(im).resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32)
                  for im in d["x"]]) / 255.0
    x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(d["y"])
    return x, y

class Net(nn.Module):
    def __init__(self, ncls=6):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, ncls))
    def forward(self, x):
        return self.head(self.features(x))

def augment(xb):
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[3])
    # random shift up to 6 px
    sh = int(torch.randint(-6, 7, (1,)).item()); sw = int(torch.randint(-6, 7, (1,)).item())
    xb = torch.roll(xb, shifts=(sh, sw), dims=(2, 3))
    return xb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-seconds", type=float, default=100)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    xtr, ytr = load("train"); xva, yva = load("val")
    counts = np.bincount(ytr.numpy(), minlength=6)
    w = torch.tensor((counts.sum() / (6 * counts)).astype(np.float32))
    model = Net(); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    start, best, hist = 0, -1.0, []
    if os.path.exists("cnn_state.pt"):
        st = torch.load("cnn_state.pt")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, best, hist = st["epoch"] + 1, st["best"], st["hist"]
    if os.path.exists("cnn_history.json"):
        hist = json.load(open("cnn_history.json"))

    t0 = time.time()
    for ep in range(start, a.epochs):
        model.train(); perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            xb, yb = augment(xtr[idx]), ytr[idx]
            opt.zero_grad(); loss = F.cross_entropy(model(xb), yb, weight=w); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(xva).argmax(1).numpy()
        vf1 = f1_score(yva.numpy(), pv, average="macro")
        va = accuracy_score(yva.numpy(), pv)
        hist.append({"epoch": ep, "train_loss": tot / len(perm), "val_macro_f1": float(vf1), "val_acc": float(va)})
        json.dump(hist, open("cnn_history.json", "w"), indent=1)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "hist": hist}, "cnn_state.pt")
        if vf1 > best:
            best = vf1
            torch.save(model.state_dict(), "cnn_best.pt")
        print(f"epoch {ep:2d} loss {tot/len(perm):.4f} val_acc {va:.4f} val_macroF1 {vf1:.4f} best {best:.4f} t {time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > a.max_seconds:
            print("paused after epoch", ep); break
    print("best val macro-F1", best)

if __name__ == "__main__":
    main()
