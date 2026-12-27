"""
Build the healthy-vs-stressed training set from the downloaded source datasets.

Reads the raw downloads in ml/data/raw/ (AgML parquet files + PlantDoc folders),
maps every source class to `healthy` or `stressed` (or drops it), resizes images,
and writes them to ml/data/processed/<split>/<label>/<source>__<n>.jpg.

Splits are stratified per source and per label (80/10/10), so every source shows
up in validation and test.

Run from the repo root:
    .venv/Scripts/python ml/prepare_data.py
"""

import glob
import io
import os
import random
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from PIL import Image, ImageOps

RAW = 'ml/data/raw'
OUT = 'ml/data/processed'
SHORT_SIDE = 320
SEED = 42

H, S, DROP = 'healthy', 'stressed', None

# Class names in label-index order (from each dataset card), mapped to our labels.
AGML = {
    'soybean_leaf_wilt_classification_2': {   # wilt severity 0-5
        '0': H, '1': DROP, '2': S, '3': S, '4': S, '5': S},
    'maize_nitrogen_deficiency_classification': {   # kg N / ha applied
        '0': S, '75': DROP, '136': H},
    'CoLeaf_nutritional_deficiency_classification': {
        'boron-B': S, 'calcium-Ca': S, 'healthy': H, 'iron-Fe': S, 'magnesium-Mg': S,
        'manganese-Mn': S, 'nitrogen-N': S, 'phosphorus-P': S, 'potasium-K': S},
    'banana_leaf_nutrient_classification': {
        'Boron': S, 'Calcium': S, 'Healthy': H, 'Iron': S, 'Magnesium': S,
        'Manganese': S, 'Potassium': S, 'Sulphur': S, 'Zinc': S},
    'MH_SoyaHealthVision_disease_classification_uav': {
        'Healthy': H, 'Mosaic': S, 'Rust': S, 'Semilooper_Pest': S},
    'MH_SoyaHealthVision_disease_classification_leaf': {
        'Caterpillar_Semilooper_Pest': S, 'Frog_Leaf_Eye': S, 'Healthy': H,
        'Mosaic': S, 'Rust': S, 'Spectoria_Brown_Spot': S},
    'SoyNet_leaf_health_classification': {'Disease': S, 'Healthy': H},
    'grapevine_leaf_disease_portugal': {
        'Downy Mildew': S, 'Erineum Mite': S, 'Esca Complex': S, 'Healthy': H,
        'Powdery Mildew': S},
    'bean_disease_uganda': {'angular_leaf_spot': S, 'bean_rust': S, 'healthy': H},
    'three_plant_leaf_disease_classification': {
        'Anthracnose': S, 'Caterpillars_Infestation': S, 'Cercospora_Leaf': S,
        'Citrus': DROP, 'Healthy': H, 'Healthy_Leaf': H, 'Leaf_Curl': S,
        'Leaf_Spot': S, 'Sooty_Mold': S, 'Heathy_Leaf': H},
    # --- added for v3: tree and shrub leaves, with dieback / dry-leaf / deficiency classes ---
    'apple_leaf_disease_classification': {'Alternaria': S, 'Apple_Mosaic': S, 'Healthy': H},
    'date_palm_leaf_disease_classification': {
        'Black Scorch': S, 'Fusarium Wilt': S, 'Healthy sample': H, 'Leaf Spots': S, 'Magnesium Deficiency': S,
        'Manganese Deficiency': S, 'Parlatoria Blanchardi': S, 'Potassium Deficiency': S, 'Rachis Blight': S},
    'grape_leaf_disease_classification': {
        'Bacterial Leaf Spot': S, 'Downy Mildew': S, 'Healthy Leaves': H, 'Powdery Mildew': S},
    'MangoLeafBD_disease_classification': {
        'Anthracnose': S, 'Bacterial Canker': S, 'Cutting Weevil': S, 'Die Back': S, 'Gall Midge': S,
        'Healthy': H, 'Powdery Mildew': S, 'Sooty Mould': S},
    'fig_leaf_ficus_worm_classification': {'healthy': H, 'infected': S},
    'bay_leaf_disease_classification': {'Disease': S, 'Dry Leaf': S, 'Healthy': H},
    'lemon_leaf_disease_classification': {
        'Anthracnose': S, 'Bacterial Blight': S, 'Citrus Canker': S, 'Curl Virus': S, 'Deficiency Leaf': S,
        'Dry Leaf': S, 'Healthy Leaf': H, 'Sooty Mould': S, 'Spider Mites': S},
}


def plantdoc_label(folder):
    """PlantDoc healthy classes are named '<Plant> leaf'; everything else is a disease."""
    f = folder.strip().lower()
    return H if f.endswith(' leaf') and not any(
        w in f for w in ('spot', 'rust', 'blight', 'mold', 'scab', 'virus', 'mildew', 'rot', 'bacterial', 'mites')
    ) else S


def save(img, path):
    img = ImageOps.exif_transpose(img).convert('RGB')
    w, h = img.size
    scale = SHORT_SIDE / min(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    img.save(path, quality=90)


def iter_agml(name):
    """Yield (PIL image, class name) from a downloaded AgML parquet dataset."""
    for f in sorted(glob.glob(os.path.join(RAW, name, '*.parquet'))):
        yield from iter_parquet(f)


def iter_parquet(f):
    pf = pq.ParquetFile(f)
    names = _class_names(pf.schema_arrow.metadata or {})
    for batch in pf.iter_batches(batch_size=64, columns=['image', 'label']):
        for img, lab in zip(batch.column('image').to_pylist(), batch.column('label').to_pylist()):
            yield Image.open(io.BytesIO(img['bytes'])), names[lab] if names else str(lab)


def _class_names(meta):
    import json
    hf = meta.get(b'huggingface')
    if not hf:
        return None
    feats = json.loads(hf)['info']['features']
    return feats['label'].get('names')


def process_parquet(job):
    """Worker: convert one parquet shard. Returns ([(source, label, path)], unknown classes)."""
    name, f, tmp = job
    mapping, out, unknown = AGML[name], [], Counter()
    shard = os.path.splitext(os.path.basename(f))[0]   # unique per file, e.g. data_train-00000-of-00001
    for n, (img, cls) in enumerate(iter_parquet(f)):
        if cls not in mapping:
            unknown[(name, cls)] += 1
            continue
        label = mapping[cls]
        if label is None:
            continue
        path = os.path.join(tmp, f'{name}__{shard}_{n}.jpg')
        try:
            save(img, path)
        except Exception as e:   # corrupt image in source data
            print('  skip', name, n, e)
            continue
        out.append((name, label, path))
    return out, unknown


def process_plantdoc(job):
    folder, split_dir, tmp = job
    label, out = plantdoc_label(os.path.basename(folder)), []
    for i, f in enumerate(sorted(glob.glob(os.path.join(folder, '*')))):
        path = os.path.join(tmp, f'PlantDoc__{split_dir}_{os.path.basename(folder)}_{i}.jpg'.replace(' ', '_'))
        try:
            save(Image.open(f), path)
        except Exception as e:
            print('  skip', f, e)
            continue
        out.append(('PlantDoc', label, path))
    return out, Counter()


INAT = 'inat_ca_natives'


def process_inat(job):
    """California native plants from iNaturalist (see fetch_inaturalist.py); folders are the labels."""
    folder, tmp = job
    label, out = os.path.basename(folder), []
    for f in sorted(glob.glob(os.path.join(folder, '*.jpg'))):
        path = os.path.join(tmp, f'{INAT}__{os.path.basename(f)}')
        try:
            save(Image.open(f), path)
        except Exception as e:
            print('  skip', f, e)
            continue
        out.append((INAT, label, path))
    return out, Counter()


LARCH = 'larch_casebearer'


def process_larch(job):
    """Overhead drone crops of individual tree crowns (Forest Damages - Larch Casebearer, via AgML).
    healthy_larch -> healthy, high_damage -> stressed; light damage, other species and tiny boxes are dropped.
    Crops keep the dataset's own train / val / test split, so crowns from one drone image never straddle splits."""
    f, tmp = job
    keep, out = {0: H, 2: S}, []
    shard = os.path.splitext(os.path.basename(f))[0]
    n = 0
    for batch in pq.ParquetFile(f).iter_batches(batch_size=8):
        for row in batch.to_pylist():
            img = Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB')
            for (x, y, w, h), c in zip(row['objects']['bbox'], row['objects']['categories']):
                if c not in keep or min(w, h) < 48:
                    continue
                m = 0.1 * max(w, h)
                crop = img.crop((max(0, x - m), max(0, y - m), min(img.width, x + w + m), min(img.height, y + h + m)))
                path = os.path.join(tmp, f'{LARCH}__{shard}_{n}.jpg')
                crop.save(path, quality=90)
                out.append((LARCH, keep[c], path, row['split']))
                n += 1
    return out, Counter()


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument('--add', nargs='+', default=None,
                    help='only process these sources and ADD them to the existing splits (keeps the current '
                         'train/val/test images where they are, so older models can be compared fairly)')
    only = ap.parse_args().add
    use = lambda name: only is None or name in only   # noqa: E731
    random.seed(SEED)
    items = defaultdict(list)          # (source, label) -> [image paths]
    tmp = os.path.join(OUT, '_all')
    os.makedirs(tmp, exist_ok=True)
    unknown = Counter()
    fixed = {}                         # image path -> split, for sources that bring their own split

    pq_jobs = [(name, f, tmp) for name in AGML if use(name)
               for f in sorted(glob.glob(os.path.join(RAW, name, '*.parquet')))]
    pd_jobs = [(folder, s, tmp) for s in ('train', 'test')
               for folder in sorted(glob.glob(os.path.join(RAW, 'PlantDoc', s, '*')))] if use('PlantDoc') else []
    inat_jobs = [(os.path.join(RAW, INAT, lab), tmp) for lab in (H, S)
                 if use(INAT) and os.path.isdir(os.path.join(RAW, INAT, lab))]
    larch_jobs = [(f, tmp) for f in sorted(glob.glob(os.path.join(RAW, LARCH, '*.parquet')))] if use(LARCH) else []
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count())) as ex:
        results = (list(ex.map(process_parquet, pq_jobs)) + list(ex.map(process_plantdoc, pd_jobs))
                   + list(ex.map(process_inat, inat_jobs)) + list(ex.map(process_larch, larch_jobs)))
    for out, unk in results:
        unknown.update(unk)
        for source, label, path, *split in out:
            items[(source, label)].append(path)
            if split:
                fixed[path] = split[0]
    for source in [x for x in list(AGML) + ['PlantDoc', INAT, LARCH] if use(x)]:
        print(f'{source}: {sum(len(v) for k, v in items.items() if k[0] == source)} images')

    if unknown:
        print('Unmapped classes (ignored):', dict(unknown))

    counts = Counter()
    for (source, label), paths in items.items():
        if only is None:
            random.shuffle(paths)
        else:                          # added sources get their own seed, independent of what else is processed
            paths.sort()
            random.Random(f'{SEED}-{source}-{label}').shuffle(paths)
        if paths and paths[0] in fixed:
            splits = {sp: [p for p in paths if fixed[p] == sp] for sp in ('test', 'val', 'train')}
        else:
            n = len(paths)
            n_val, n_test = max(1, n // 10), max(1, n // 10)
            splits = {'test': paths[:n_test], 'val': paths[n_test:n_test + n_val], 'train': paths[n_test + n_val:]}
        for split, ps in splits.items():
            d = os.path.join(OUT, split, label)
            os.makedirs(d, exist_ok=True)
            for p in ps:
                os.replace(p, os.path.join(d, os.path.basename(p)))
            counts[(split, label)] += len(ps)
    os.rmdir(tmp)

    print('\nAdded this run:' if only else '\nFinal split sizes:')
    for split in ('train', 'val', 'test'):
        print(f'  {split:5s}  healthy={counts[(split, H)]:6d}  stressed={counts[(split, S)]:6d}')
    if only:
        print('Totals now:')
        for split in ('train', 'val', 'test'):
            print(f'  {split:5s}  ' + '  '.join(f'{lab}={len(os.listdir(os.path.join(OUT, split, lab))):6d}' for lab in (H, S)))


if __name__ == '__main__':
    main()
