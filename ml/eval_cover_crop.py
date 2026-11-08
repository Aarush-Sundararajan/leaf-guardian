"""
Check cover crop mode's stage indicators on real photos labeled by iNaturalist volunteers.

  Brassicas (black mustard, wild radish): "Flowers" vs "No Flowers or Fruits" annotation
      -> does the flowering detector fire on flowering plants and stay quiet otherwise?
  Cereal (wild oats, Avena): "Green Leaves" vs "No Live Leaves" annotation
      -> does the straw/drying share separate dried-down plants from green ones?

iNaturalist photos are taken from the ground, not overhead, so this tests the color detectors,
not plot-scale behavior. Downloads ~40 CC-licensed photos per group (about 1 request/second).

Run from the repo root:
    .venv/Scripts/python ml/eval_cover_crop.py
"""

import os
import sys
import time

import numpy as np
import requests
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from cover_crop import FLOWER_START, MATURE_START, load, measure   # noqa: E402

API = 'https://api.inaturalist.org/v1'
HEADERS = {'User-Agent': 'LEAF-Guardian student research project'}
OUT = os.path.join('ml', 'data', 'raw', 'covercrop_test')
BASE = dict(quality_grade='research', photo_license='cc0,cc-by,cc-by-nc', per_page=40, place_id=14)
GROUPS = {
    # black mustard (Mutarda/Brassica nigra), shortpod mustard, wild radish
    'brassica_flowering': {'taxon_id': '1555489,53097,995125', 'term_id': 12, 'term_value_id': 13},
    'brassica_not_flowering': {'taxon_id': '1555489,53097,995125', 'term_id': 12, 'term_value_id': 21},
    # wild oat, slender oat, cultivated oat
    'oats_green': {'taxon_id': '52698,52696,57156', 'term_id': 36, 'term_value_id': 38},
    'oats_dry': {'taxon_id': '52698,52696,57156', 'term_id': 36, 'term_value_id': 40, 'place_id': None},
}


def fetch(group, params):
    d = os.path.join(OUT, group)
    os.makedirs(d, exist_ok=True)
    if len(os.listdir(d)) >= 30:
        return
    q = {k: v for k, v in {**BASE, **params}.items() if v is not None}   # place_id=None -> anywhere
    r = requests.get(f'{API}/observations', params=q, headers=HEADERS, timeout=30)
    r.raise_for_status()
    time.sleep(1)
    for o in r.json()['results']:
        ph = next((p for p in o.get('photos', []) if p.get('license_code')), None)
        if not ph:
            continue
        path = os.path.join(d, f"inat_{ph['id']}.jpg")
        if not os.path.exists(path):
            img = requests.get(ph['url'].replace('square.', 'medium.'), headers=HEADERS, timeout=30)
            if img.ok:
                open(path, 'wb').write(img.content)


def metrics(group):
    d = os.path.join(OUT, group)
    return [measure(load(os.path.join(d, f))[0])[0] for f in sorted(os.listdir(d))]


def main():
    for g, p in GROUPS.items():
        fetch(g, p)
    fl, nf = metrics('brassica_flowering'), metrics('brassica_not_flowering')
    green, dry = metrics('oats_green'), metrics('oats_dry')

    a = np.array([m['flowering'] for m in fl])
    b = np.array([m['flowering'] for m in nf])
    print(f'Brassica flowering detector (fires at >= {FLOWER_START:.0%} flower pixels)')
    print(f'  flowering photos:     {np.mean(a >= FLOWER_START):.0%} detected   (n={len(a)}, median {np.median(a):.1%})')
    print(f'  not-flowering photos: {np.mean(b >= FLOWER_START):.0%} false alarms (n={len(b)}, median {np.median(b):.1%})')
    print(f'  AUC {roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]):.3f}')

    c = np.array([m['mature'] for m in dry])
    e = np.array([m['mature'] for m in green])
    print(f'Cereal drying indicator (fires at >= {MATURE_START:.0%} straw-colored vegetation)')
    print(f'  dried oats: {np.mean(c >= MATURE_START):.0%} flagged (n={len(c)}, median {np.median(c):.0%})')
    print(f'  green oats: {np.mean(e >= MATURE_START):.0%} flagged (n={len(e)}, median {np.median(e):.0%})')
    print(f'  AUC {roc_auc_score(np.r_[np.ones(len(c)), np.zeros(len(e))], np.r_[c, e]):.3f}')
    g1 = np.array([m['greenness'] for m in green])
    g2 = np.array([m['greenness'] for m in dry])
    print(f'  greenness (VARI): green oats median {np.median(g1):.2f} vs dried {np.median(g2):.2f}')


if __name__ == '__main__':
    main()
