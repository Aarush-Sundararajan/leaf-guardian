"""
Evaluate a trained health model on the held-out test split.

Reports overall accuracy, precision/recall/F1, ROC-AUC, a confusion matrix, and
accuracy broken down by source dataset (so a weak spot in one dataset isn't hidden
by the average).

Run from the repo root:
    .venv/Scripts/python ml/evaluate.py --run health_v1
"""

import argparse
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets

from health_model import load_model, eval_transform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='health_v2')
    a = ap.parse_args()
    run_dir = os.path.join('ml', 'runs', a.run)

    model, meta = load_model(os.path.join(run_dir, 'best.pt'))
    classes = meta['classes']
    ds = datasets.ImageFolder('ml/data/processed/test', eval_transform(meta['img']))
    assert ds.classes == classes, (ds.classes, classes)
    dl = DataLoader(ds, batch_size=128, num_workers=8)

    probs = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for x, _ in dl:
            probs.append(torch.softmax(model(x.cuda()), 1).float().cpu())
    probs = torch.cat(probs).numpy()
    y = np.array(ds.targets)
    pred = probs.argmax(1)
    hi = classes.index('healthy')

    report = classification_report(y, pred, target_names=classes, output_dict=True, digits=4)
    auc = roc_auc_score(y == hi, probs[:, hi])
    cm = confusion_matrix(y, pred)

    per_source = defaultdict(lambda: [0, 0])
    for (path, t), p in zip(ds.samples, pred):
        src = os.path.basename(path).split('__')[0]
        per_source[src][0] += int(t == p)
        per_source[src][1] += 1

    print(f"Test accuracy {report['accuracy']:.4f}   ROC-AUC {auc:.4f}   n={len(y)}")
    for c in classes:
        r = report[c]
        print(f"  {c:9s} precision {r['precision']:.3f}  recall {r['recall']:.3f}  f1 {r['f1-score']:.3f}  n={int(r['support'])}")
    print('Per-source accuracy:')
    for s, (ok, n) in sorted(per_source.items(), key=lambda kv: kv[1][0] / kv[1][1]):
        print(f'  {s:50s} {ok/n:.3f}  ({n})')

    json.dump({'accuracy': report['accuracy'], 'roc_auc': auc, 'report': report,
               'confusion_matrix': cm.tolist(), 'classes': classes,
               'per_source': {s: {'accuracy': ok / n, 'n': n} for s, (ok, n) in per_source.items()}},
              open(os.path.join(run_dir, 'test_metrics.json'), 'w'), indent=2)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap='Greens')
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=13)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f"Test set: {report['accuracy']*100:.1f}% accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, 'confusion_matrix.png'), dpi=150)
    print('saved', os.path.join(run_dir, 'test_metrics.json'))


if __name__ == '__main__':
    main()
