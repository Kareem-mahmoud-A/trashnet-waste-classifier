# Waste classification on TrashNet

Six kinds of household waste, 2,527 photos, one small CNN trained from scratch on a CPU. The model gets **68.4% of held-out photos right (macro-F1 0.672, top-3 93.4%)**, against **47.9% (macro-F1 0.455)** for a pixel-and-colour baseline.

![The demo page: held-out waste photos with the true class, the predicted class and the confidence.](https://kareem-mahmoud-a.github.io/shot-trashnet.png)

*The demo page, showing held-out photos and what the CNN confuses.*

**Live demo:** https://kareem-mahmoud-a.github.io/trashnet-waste-classifier/ - the held-out photos the model got wrong, filterable by true class and predicted class.

## The question

Put a used object in front of a camera. Can a model tell you which bin it belongs in - cardboard, glass, metal, paper, plastic, or general trash? The interesting part is not the average accuracy: it is which classes the model confuses, and whether the rare "trash" class is learnable at all.

## The data

| | |
| --- | --- |
| Source | [TrashNet](https://github.com/garythung/trashnet), collected by Gary Thung and Mindy Yang for Stanford CS 229 (2016) |
| Photos | 2,527, resized to 512x384 |
| Classes | cardboard 403, glass 501, metal 410, paper 594, plastic 482, trash 137 |
| Licence | MIT (Copyright (c) 2017 Gary Thung). The repository asks that you cite it if you use the data |
| Split | stratified 70/15/15 - 1,768 train / 379 validation / 380 test, seed 42 |
| Paper | [Classification of Trash for Recyclability Status](https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf) |

Every photo is one object on a white posterboard under sunlight or room light, shot on a phone. That matters for reading the results: this is a clean, single-object, studio-ish setting, not a bin with mixed, crumpled, wet waste in it.

The images are not committed here. `prep_data.py` expects the class folders in `./dataset-resized/` - unzip [`data/dataset-resized.zip`](https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip) there (or the [Hugging Face mirror](https://huggingface.co/datasets/garythung/trashnet)).

## What was compared

**Baseline - logistic regression on raw pixels.** Each photo is shrunk to 32x32, flattened (3,072 numbers), and joined with 16-bin colour histograms per channel (48 more). No spatial structure beyond the shrink, no learned features. This is the "just look at the colours" reference.

**Model - small CNN from scratch.** Four blocks of conv3x3 + batch-norm + ReLU (32, 64, 128 channels, max-pool after each), global average pool, dropout 0.3, linear layer to 6 classes. 288,678 parameters, 64x64 input. Training: class-weighted cross-entropy (the trash class is 5% of the data), random horizontal flip and random shift up to 6 px, AdamW at 2e-3 with cosine decay, batch 32, 30 epochs, one CPU. Model selection on validation macro-F1; the best epoch was 21 (0.714).

No pretrained weights. That is deliberate and it is also the main limit: with ImageNet weights, published TrashNet results reach roughly 90%+. This project answers "what does a small network learn from 1,768 photos on a CPU", not "what is the state of the art".

## Results

Held-out test set, 380 photos, never seen in training or model selection.

| Model | Accuracy | Macro-F1 | Top-3 accuracy |
| --- | --- | --- | --- |
| Logistic regression on pixels + colour | 47.9% | 0.455 | - |
| CNN from scratch (64x64, 30 epochs) | **68.4%** | **0.672** | **93.4%** |

The CNN adds 20 points of accuracy over the baseline, and the gap is not carried by one class: it wins on all six, with the smallest gain on plastic (F1 0.52 to 0.66) and the largest on cardboard (0.52 to 0.82).

### Per class (CNN, test set)

| Class | Precision | Recall | F1 | Test photos |
| --- | --- | --- | --- | --- |
| cardboard | 0.88 | 0.77 | 0.82 | 60 |
| glass | 0.65 | 0.64 | 0.65 | 76 |
| metal | 0.63 | 0.58 | 0.61 | 62 |
| paper | 0.84 | 0.71 | 0.77 | 89 |
| plastic | 0.66 | 0.66 | 0.66 | 73 |
| trash | 0.38 | 0.90 | 0.53 | 20 |

### Confusion matrix (rows = true, columns = predicted)

| true \ predicted | cardboard | glass | metal | paper | plastic | trash |
| --- | --- | --- | --- | --- | --- | --- |
| cardboard | 46 | 4 | 4 | 1 | 1 | 4 |
| glass | 2 | 49 | 5 | 4 | 14 | 2 |
| metal | 1 | 13 | 36 | 2 | 2 | 8 |
| paper | 2 | 0 | 4 | 63 | 8 | 12 |
| plastic | 1 | 9 | 7 | 4 | 48 | 4 |
| trash | 0 | 0 | 1 | 1 | 0 | 18 |

## What it gets wrong

**Trash is a sponge.** The model catches 18 of 20 trash photos (recall 0.90) but is right only 38% of the time when it says "trash": it also labels 4 cardboard, 8 metal and 12 paper photos as trash. That is the class weighting doing what it was told - the class has 96 training photos, so each mistake on it costs more - and the result is a detector that over-flags. If the cost of a wrong "trash" label mattered, the weight would need tuning down; as a triage flag ("look at this one"), 0.90 recall is the useful number.

**Glass and plastic are the same object to this network.** 14 glass photos were called plastic and 9 plastic were called glass. Both are transparent or translucent, both are photographed on white, and at 64x64 with no pretrained features the network has little to separate them.

**Metal leaks into glass** (13 photos), and paper leaks into trash (12). Cardboard is the cleanest class (F1 0.82): it is matte, brown, and large in frame.

**Confident mistakes exist but are rare.** Top-3 accuracy of 93.4% means that when the model is wrong, the right answer is usually its second or third guess - the demo page shows this per photo.

## Limits

- 2,527 photos is small. One class (trash) has 137 photos total, 20 in the test set, so its per-class numbers move by several points per photo.
- Studio conditions: single object, white background, good light. Real bins are cluttered, and a model trained here would need re-testing before any claim about a real sorting line.
- No pretrained backbone, 64x64 input, 30 epochs, one CPU. The training curve had not fully flattened at epoch 30; more epochs would probably add a point or two.
- The split is random over photos, not over objects: the same physical object photographed twice would land on both sides. TrashNet does not ship object IDs, so this cannot be ruled out.
- Macro-F1 is the headline metric because the classes are imbalanced; accuracy alone would let a model ignore the trash class.

## Files

| File | What it does |
| --- | --- |
| `prep_data.py` | Reads `dataset-resized/`, builds the stratified 70/15/15 split, saves `train.npz` / `val.npz` / `test.npz` at 96x96 |
| `baseline_lr.py` | Logistic regression on 32x32 pixels plus colour histograms; writes `baseline_metrics.json` |
| `train_cnn.py` | The CNN. Checkpoints every epoch, keeps the best-validation weights, so it can be paused and resumed |
| `eval_cnn.py` | Scores the best weights on the test split; writes `cnn_metrics.json` and `predictions.json` |
| `build_demo.py` | Builds the self-contained demo page from `predictions.json` |
| `cnn_metrics.json`, `baseline_metrics.json` | Every number above, machine-readable |
| `predictions.json` | Per-photo true class, predicted class, confidence, top 3 |
| `cnn_history.json` | Training loss and validation macro-F1 for all 30 epochs |

## Reproduce

```bash
python -m pip install -r requirements.txt
# put the unzipped TrashNet class folders in ./dataset-resized/
python prep_data.py
python baseline_lr.py
python train_cnn.py --epochs 30      # ~14 s per epoch on one CPU core
python eval_cnn.py
python build_demo.py                 # writes index.html
```
