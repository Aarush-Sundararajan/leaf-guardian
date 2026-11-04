"""
Set aside test images you can inspect by hand.

All images come from the held-out TEST split (never used in training).

  ml/test_samples/individual/   ~2 healthy + 2 stressed photos per source dataset.
                                Filenames start with the true label, e.g.
                                stressed__soybean_leaf_wilt__1.jpg
  ml/test_samples/sites/        Mock "stitched sites": 4x4 mosaics of test images with
                                stressed patches in known places, plus the answer key
                                (<site>_answer_key.png / .json).

Run from the repo root:
    .venv/Scripts/python ml/make_test_samples.py
Then check the model on them:
    .venv/Scripts/python ml/analyze_site.py ml/test_samples/sites/site_A_cluster.jpg --grid 4
"""

import glob
import json
import os
import random
from collections import defaultdict

from PIL import Image, ImageDraw

TEST = 'ml/data/processed/test'
OUT = 'ml/test_samples'
TILE = 320
SEED = 7

SHORT = {
    'soybean_leaf_wilt_classification_2': 'soybean_wilt',
    'maize_nitrogen_deficiency_classification': 'maize_nitrogen',
    'CoLeaf_nutritional_deficiency_classification': 'coffee_nutrients',
    'banana_leaf_nutrient_classification': 'banana_nutrients',
    'MH_SoyaHealthVision_disease_classification_uav': 'soybean_UAV',
    'MH_SoyaHealthVision_disease_classification_leaf': 'soybean_leaf',
    'SoyNet_leaf_health_classification': 'soynet',
    'grapevine_leaf_disease_portugal': 'grapevine',
    'bean_disease_uganda': 'bean',
    'three_plant_leaf_disease_classification': 'three_plant',
    'PlantDoc': 'plantdoc',
}

# Site layouts: 1 = stressed tile, 0 = healthy tile (row by row, 4x4)
SITES = {
    'site_A_cluster': [[1, 1, 0, 0],
                       [1, 1, 0, 0],
                       [0, 0, 0, 0],
                       [0, 0, 0, 1]],
    'site_B_all_healthy': [[0] * 4 for _ in range(4)],
    'site_C_band': [[0, 0, 0, 1],
                    [0, 0, 1, 1],
                    [0, 1, 1, 0],
                    [1, 1, 0, 0]],
}
# Field / canopy-style sources look most like a real survey; use them for the mosaics
SITE_SOURCES = ['MH_SoyaHealthVision_disease_classification_uav', 'soybean_leaf_wilt_classification_2',
                'grapevine_leaf_disease_portugal', 'SoyNet_leaf_health_classification', 'bean_disease_uganda']


def by_source():
    d = defaultdict(list)
    for path in glob.glob(os.path.join(TEST, '*', '*.jpg')):
        label = os.path.basename(os.path.dirname(path))
        source = os.path.basename(path).split('__')[0]
        d[(source, label)].append(path)
    for v in d.values():
        v.sort()
    return d


def square(path):
    im = Image.open(path).convert('RGB')
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((TILE, TILE))


def main():
    random.seed(SEED)
    pools = by_source()
    used = set()

    ind = os.path.join(OUT, 'individual')
    os.makedirs(ind, exist_ok=True)
    n = 0
    for source, short in SHORT.items():
        for label in ('healthy', 'stressed'):
            for k, p in enumerate(random.sample(pools[(source, label)], min(2, len(pools[(source, label)]))), 1):
                Image.open(p).convert('RGB').save(os.path.join(ind, f'{label}__{short}__{k}.jpg'), quality=90)
                used.add(p)
                n += 1
    print(f'{n} individual test photos -> {ind}')

    sites = os.path.join(OUT, 'sites')
    os.makedirs(sites, exist_ok=True)
    for name, layout in SITES.items():
        source = random.choice(SITE_SOURCES)   # one source per site so it looks like one field
        avail = {lab: [p for p in pools[(source, lab)] if p not in used] for lab in ('healthy', 'stressed')}
        mosaic = Image.new('RGB', (TILE * 4, TILE * 4))
        key = Image.new('RGB', (TILE * 4, TILE * 4), 'white')
        draw = ImageDraw.Draw(key)
        tiles = []
        for r in range(4):
            for c in range(4):
                lab = 'stressed' if layout[r][c] else 'healthy'
                p = avail[lab].pop(random.randrange(len(avail[lab])))
                used.add(p)
                mosaic.paste(square(p), (c * TILE, r * TILE))
                color = (220, 60, 50) if layout[r][c] else (46, 160, 67)
                draw.rectangle([c * TILE + 6, r * TILE + 6, (c + 1) * TILE - 6, (r + 1) * TILE - 6], fill=color)
                draw.text((c * TILE + 20, r * TILE + 20), lab.upper(), fill='white')
                tiles.append({'row': r + 1, 'col': c + 1, 'label': lab, 'file': os.path.basename(p)})
        mosaic.save(os.path.join(sites, f'{name}.jpg'), quality=92)
        key.save(os.path.join(sites, f'{name}_answer_key.png'))
        json.dump({'source': source, 'grid': [4, 4], 'tiles': tiles},
                  open(os.path.join(sites, f'{name}_answer_key.json'), 'w'), indent=2)
        print(f'{name}: built from {SHORT[source]} test images')

    # California natives (iNaturalist), with species names in the filename
    ca = os.path.join(OUT, 'individual_ca_natives')
    os.makedirs(ca, exist_ok=True)
    meta = {}
    attr = os.path.join('ml', 'data', 'raw', 'inat_ca_natives', 'attribution.csv')
    if os.path.exists(attr):
        import csv
        with open(attr, encoding='utf-8') as f:
            meta = {f"inat_{r['photo_id']}.jpg": r for r in csv.DictReader(f)}
    rng, credits = random.Random(11), []
    for label in ('healthy', 'stressed'):
        pool = pools.get(('inat_ca_natives', label), [])
        for k, p in enumerate(rng.sample(pool, min(12, len(pool))), 1):
            m = meta.get(os.path.basename(p).split('__', 1)[1], {})
            common = (m.get('common_name') or m.get('species') or 'unknown').replace(' ', '-').replace("'", '')
            name = f'{label}__{common}__{k}.jpg'
            Image.open(p).convert('RGB').save(os.path.join(ca, name), quality=90)
            credits.append(f"{name}: {m.get('attribution', '')} (iNaturalist observation {m.get('observation_id', '?')})")
    if credits:
        with open(os.path.join(ca, 'CREDITS.txt'), 'w', encoding='utf-8') as f:
            f.write('Photos from iNaturalist (CC0 / CC BY / CC BY-NC):\n' + '\n'.join(credits) + '\n')
        print(f'{len(credits)} California native test photos -> {ca}')


if __name__ == '__main__':
    main()
