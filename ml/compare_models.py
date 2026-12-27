"""
Compare trained models on the same held-out test set, overall and by group of sources.

Run from the repo root:
    .venv/Scripts/python ml/compare_models.py health_v2 health_v3
Writes ml/runs/model_comparison.json.
"""

import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets

from health_model import eval_transform, load_model

CA = 'inat_ca_natives'
LARCH = 'larch_casebearer'
SOY_UAV = 'MH_SoyaHealthVision_disease_classification_uav'
V3_LEAF = ['date_palm_leaf_disease_classification', 'grape_leaf_disease_classification',
           'MangoLeafBD_disease_classification', 'fig_leaf_ficus_worm_classification',
           'bay_leaf_disease_classification', 'lemon_leaf_disease_classification']


def main():
    runs = sys.argv[1:] or ['health_v2', 'health_v3']
    ds = datasets.ImageFolder('ml/data/processed/test')
    src = np.array([os.path.basename(s).split('__')[0] for s, _ in ds.samples])
    y = np.array(ds.targets)
    groups = {
        'all': np.ones(len(y), bool),
        'california_natives': src == CA,
        'overhead_tree_crowns': src == LARCH,
        'overhead_soybean': src == SOY_UAV,
        'v3_leaf_sets': np.isin(src, V3_LEAF),
        'original_11': ~np.isin(src, V3_LEAF + [CA, LARCH]),
    }
    out = {}
    for run in runs:
        model, meta = load_model(os.path.join('ml', 'runs', run, 'best.pt'))
        ds.transform = eval_transform(meta['img'])
        probs = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for x, _ in DataLoader(ds, batch_size=128, num_workers=8):
                probs.append(torch.softmax(model(x.cuda()).float(), 1).cpu())
        probs = torch.cat(probs).numpy()
        pred = probs.argmax(1)
        hi = meta['classes'].index('healthy')
        r = {k: {'accuracy': float((pred[g] == y[g]).mean()), 'n': int(g.sum())} for k, g in groups.items()}
        r['auc'] = float(roc_auc_score(y == hi, probs[:, hi]))
        r['per_source'] = {s: {'accuracy': float((pred[src == s] == y[src == s]).mean()), 'n': int((src == s).sum())}
                           for s in sorted(set(src))}
        out[run] = r
        print(run, f"AUC {r['auc']:.4f}", {k: f"{v['accuracy']:.3f} (n={v['n']})" for k, v in r.items() if k in groups})
    json.dump(out, open(os.path.join('ml', 'runs', 'model_comparison.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
