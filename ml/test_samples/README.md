# Test samples for checking the model by hand

Every image here comes from the **held-out test split**, so the model never saw it during training. Regenerate with `ml/make_test_samples.py`.

## `individual/`: 43 single photos

About two healthy and two stressed photos from each of the 11 training sources. **The true answer is the start of the filename** (`healthy__…` or `stressed__…`). Cover it up, make your own guess, then run the model:

```bash
.venv/Scripts/python ml/predict.py ml/test_samples/individual
```

This prints the model's prediction and confidence for every photo and saves a labeled gallery, `ml/test_samples/individual_predictions.png`.

## `individual_ca_natives/`: 24 California native plants

Held-out iNaturalist photos of California native species. The filename gives the true label and the species (`stressed__California-buckeye__12.jpg`). Photographer credits are in `CREDITS.txt`.

```bash
.venv/Scripts/python ml/predict.py ml/test_samples/individual_ca_natives
```

## `sites/`: mock stitched sites

Each site is a 4 × 4 mosaic of test images from **one** source, so it looks like a single field. A few tiles are stressed in a known pattern:

| Site | Pattern | Source |
|:--|:--|:--|
| `site_A_cluster.jpg` | 2 × 2 stressed block upper-left + 1 stressed tile lower-right | soybean wilt (canopy, subtle) |
| `site_B_all_healthy.jpg` | All healthy (checks for false alarms) | SoyNet |
| `site_C_band.jpg` | Diagonal band of stressed tiles | SoyNet |

The answer keys are `<site>_answer_key.png` (green = healthy, red = stressed) and `.json`. Try area mode (`ml/analyze_areas.py <site>.jpg`), or run grid mode with a 4 × 4 grid so the zones line up with the tiles:

```bash
.venv/Scripts/python ml/analyze_site.py ml/test_samples/sites/site_A_cluster.jpg --grid 4
```

Then compare `sites/nn_results/nn_health_map_site_A_cluster.png` with the answer key. **Focus area #1 should be the upper-left block.**

## Image sources and licenses

Images are resized copies from these public datasets (all CC BY 4.0 unless noted), via [AgML](https://project-agml.github.io/) on Hugging Face and [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset): Soybean leaf wilt (Banerjee et al. 2025), Maize nitrogen deficiency (Salaić et al. 2023), CoLeaf-DB, Banana leaf nutrients (Sunitha et al. 2023), MH-SoyaHealthVision (Shinde & Attar 2025), SoyNet, Grapevine leaf disease (Portugal), Bean disease Uganda, Three-plant leaf disease (Huq et al. 2025), PlantDoc (CC BY 4.0). See [`../DATASETS.md`](../DATASETS.md) for links.
