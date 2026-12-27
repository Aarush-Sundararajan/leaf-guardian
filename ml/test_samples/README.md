# Test samples

Images for checking the model by hand. Everything here comes from the held-out test split, so the model never trained on it. `make_test_samples.py` and `make_mock_orchard.py` rebuild the set.

## individual/

43 single photos, about two healthy and two stressed from each of the original 11 sources. The true label is the start of the file name (`healthy__...` or `stressed__...`). To see what the model says:

```bash
.venv/Scripts/python ml/predict.py ml/test_samples/individual
```

It prints a prediction for each photo and saves a gallery marked right or wrong.

## individual_ca_natives/

24 iNaturalist photos of California native plants. The file name has the label and the species. Photographer credits are in `CREDITS.txt`.

```bash
.venv/Scripts/python ml/predict.py ml/test_samples/individual_ca_natives
```

## sites/

Three mock sites. Each is a 4 by 4 mosaic of test photos from one source, with stressed tiles in a known pattern.

| Site | Pattern |
|:--|:--|
| `site_A_cluster.jpg` | A 2 by 2 stressed block at upper left and one stressed tile at lower right |
| `site_B_all_healthy.jpg` | All healthy, to check for false alarms |
| `site_C_band.jpg` | A diagonal band of stressed tiles |

The answer keys are `<site>_answer_key.png` (green healthy, red stressed) and `.json`.

```bash
.venv/Scripts/python ml/analyze_areas.py ml/test_samples/sites/site_A_cluster.jpg
.venv/Scripts/python ml/analyze_site.py ml/test_samples/sites/site_A_cluster.jpg --grid 4
```

Results go in `sites/nn_results/`. Problem area 1 on site A should be the upper left block.

## orchard/

`mock_orchard.jpg` has 16 round crowns on dry soil: 8 healthy, 4 with one dead limb, 2 with scattered stress, 2 mostly dead. The answer key is next to it. `larch_drone_sample.jpg` is a real drone image of larch forest with moth damage.

```bash
.venv/Scripts/python ml/analyze_orchard.py ml/test_samples/orchard/mock_orchard.jpg
```

## cover_crop/

`mustard_flowering.jpg` is a flowering mustard photo for the cover crop check.

```bash
.venv/Scripts/python ml/cover_crop.py ml/test_samples/cover_crop/mustard_flowering.jpg --crop brassica
```

## Sources

The photos are resized copies from public datasets, mostly CC BY 4.0, via [AgML](https://project-agml.github.io/) and [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset). The full list with links is in [DATASETS.md](../DATASETS.md). Credits for individual iNaturalist photos and the larch image are in the `CREDITS.txt` files.
