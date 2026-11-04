"""
Download California native plant photos from iNaturalist with health-related labels.

iNaturalist volunteers annotate plant observations with a "Leaves" state. We use:
    Green Leaves   -> healthy
    No Live Leaves -> stressed (dead, or dormant / leafless, e.g. summer drought dormancy)
"Colored Leaves" is skipped because autumn color is not stress.

Filters: observed in California, taxon native to California, research grade, photo licensed
CC0 / CC BY / CC BY-NC. One photo per observation. Attribution for every photo is saved to
ml/data/raw/inat_ca_natives/attribution.csv.

The API is queried at about 1 request per second, per iNaturalist's guidelines.

Run from the repo root:
    .venv/Scripts/python ml/fetch_inaturalist.py
"""

import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor

import requests

API = 'https://api.inaturalist.org/v1'
OUT = os.path.join('ml', 'data', 'raw', 'inat_ca_natives')
HEADERS = {'User-Agent': 'LEAF-Guardian student research project (github.com/Aarush-Sundararajan/leaf-guardian)'}
BASE = dict(place_id=14, native='true', quality_grade='research', photo_license='cc0,cc-by,cc-by-nc',
            term_id=36, per_page=200, order_by='id', order='asc')
GREEN, NO_LEAVES = 38, 40
MAX_STRESSED = 5000
GREEN_PER_STRESSED_SPECIES = 6     # green photos of the same species, so species alone doesn't give it away
GREEN_PER_RESTORATION_SPECIES = 60

# Plants commonly used in Bay Area / coastal California restoration plantings
RESTORATION_SPECIES = [
    'Baccharis pilularis', 'Artemisia californica', 'Heteromeles arbutifolia', 'Frangula californica',
    'Eriogonum fasciculatum', 'Diplacus aurantiacus', 'Salvia mellifera', 'Salvia apiana',
    'Stipa pulchra', 'Muhlenbergia rigens', 'Rosa californica', 'Achillea millefolium',
    'Eschscholzia californica', 'Artemisia douglasiana', 'Rubus ursinus', 'Quercus agrifolia',
    'Sambucus cerulea', 'Ceanothus thyrsiflorus', 'Arctostaphylos manzanita', 'Elymus glaucus',
    'Festuca californica', 'Juncus patens', 'Lupinus albifrons', 'Encelia californica',
    'Eriophyllum lanatum', 'Grindelia camporum', 'Symphoricarpos albus', 'Ribes sanguineum',
    'Morella californica', 'Toxicodendron diversilobum', 'Salix lasiolepis', 'Platanus racemosa',
    'Epilobium canum', 'Sisyrinchium bellum', 'Clarkia amoena', 'Phacelia californica',
    'Calystegia purpurata', 'Scrophularia californica', 'Iris douglasiana', 'Malosma laurina',
]


def get(path, **params):
    for attempt in range(5):
        try:
            r = requests.get(f'{API}/{path}', params=params, headers=HEADERS, timeout=30)
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            time.sleep(1.0)
            return r.json()
        except requests.RequestException as e:
            print('  retry', path, e)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'failed: {path} {params}')


def observations(limit, **params):
    """Page through observations with id_above (works past the 10k-result cap)."""
    out, id_above = [], 0
    while len(out) < limit:
        res = get('observations', **BASE, **params, id_above=id_above)['results']
        if not res:
            break
        out.extend(res)
        id_above = res[-1]['id']
    return out[:limit]


def record(obs, label):
    photo = next((p for p in obs.get('photos', []) if p.get('license_code')), None)
    if not photo:
        return None
    t = obs.get('taxon') or {}
    return {
        'label': label,
        'observation_id': obs['id'],
        'photo_id': photo['id'],
        'url': photo['url'].replace('square.', 'medium.'),
        'license': photo['license_code'],
        'attribution': photo.get('attribution', ''),
        'taxon_id': t.get('id'),
        'species': t.get('name'),
        'common_name': t.get('preferred_common_name', ''),
        'observed_on': obs.get('observed_on'),
    }


def download(row):
    path = os.path.join(OUT, row['label'], f"inat_{row['photo_id']}.jpg")
    if os.path.exists(path):
        return path
    for attempt in range(3):
        try:
            r = requests.get(row['url'], headers=HEADERS, timeout=30)
            r.raise_for_status()
            with open(path, 'wb') as f:
                f.write(r.content)
            return path
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return None


def main():
    for d in ('healthy', 'stressed'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    rows, seen = [], set()

    def add(obs_list, label):
        n = 0
        for o in obs_list:
            rec = record(o, label)
            if rec and rec['observation_id'] not in seen:
                seen.add(rec['observation_id'])
                rows.append(rec)
                n += 1
        return n

    print('Fetching "No Live Leaves" observations (all CA native plants)...')
    stressed = observations(MAX_STRESSED, taxon_id=47126, term_value_id=NO_LEAVES)
    print('  stressed:', add(stressed, 'stressed'))

    species = {}
    for r in rows:
        species[r['taxon_id']] = species.get(r['taxon_id'], 0) + 1
    print(f'Fetching "Green Leaves" photos of the same {len(species)} species...')
    n = 0
    for taxon_id, count in sorted(species.items(), key=lambda kv: -kv[1]):
        k = min(GREEN_PER_STRESSED_SPECIES * max(1, count // 10), 60)
        n += add(get('observations', **{**BASE, 'per_page': k}, taxon_id=taxon_id,
                     term_value_id=GREEN)['results'], 'healthy')
    print('  healthy (matched species):', n)

    print('Fetching "Green Leaves" photos of common restoration species...')
    n = 0
    for name in RESTORATION_SPECIES:
        res = get('taxa', q=name, rank='species', per_page=1)['results']
        if not res:
            print('  not found:', name)
            continue
        n += add(get('observations', **{**BASE, 'per_page': GREEN_PER_RESTORATION_SPECIES},
                     taxon_id=res[0]['id'], term_value_id=GREEN)['results'], 'healthy')
    print('  healthy (restoration species):', n)

    print(f'Downloading {len(rows)} photos...')
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(download, rows))
    ok = [r for r, p in zip(rows, paths) if p]
    with open(os.path.join(OUT, 'attribution.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(ok[0].keys()))
        w.writeheader()
        w.writerows(ok)
    by = {}
    for r in ok:
        by[r['label']] = by.get(r['label'], 0) + 1
    print('Done:', by, '->', OUT)


if __name__ == '__main__':
    main()
