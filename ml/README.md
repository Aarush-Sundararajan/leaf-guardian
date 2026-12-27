# Machine learning notes

This folder has the neural network that scores plant health, the tools that apply it to site images, and the tests. The goal is simple to state: take one stitched image of a site, score each part of it, and say where to look first.

## Results

I have trained three versions. Each one is ConvNeXt-Tiny, pretrained on ImageNet and fine-tuned to label a photo healthy or stressed.

| | v1 | v2 | v3 (current) |
|:--|:--|:--|:--|
| Training images | 30,521 | 41,029 | 71,611 |
| Sources | 11 crop datasets | + California natives | + overhead tree crowns, 6 tree and shrub leaf sets |
| California natives (1,050 test photos) | 61.3% | 90.0% | 90.0% |
| Overhead tree crowns (2,255) | not tested | 38.6% | 99.7% |
| New tree and shrub leaf sets (1,916) | not tested | 73.5% | 98.8% |
| Original 11 datasets (3,044) | 96.8% | 96.6% | 95.5% |
| Overhead soybean drone images (284) | 99.6% | 100% | 100% |
| All 8,265 test photos | not tested | 74.6% | 96.7% |

All numbers are on test photos held out from training. v2 and v3 were scored on the same test set with `compare_models.py`.

What changed between versions:

- v1 was close to guessing on native plants, since it had only seen crops. Adding 10,508 iNaturalist photos fixed that in v2.
- v2 was worse than a coin flip on overhead tree crowns. My first field flight made it obvious the model needed overhead data, so v3 added 11,396 crowns cropped from drone images.
- v3 gave up about one point on the original datasets. I think that is a fair trade.

One note on v3: the first run was cut off after 6 of 10 epochs because my laptop went to sleep, twice, and the results here come from that checkpoint. I later ran the full schedule to check. It scored 97.0% on the test photos against 96.7%, with natives at 89.2% against 90.0%, which is inside the noise, so I kept the original checkpoint rather than redo every figure for no real gain.

<p align="center">
  <img src="figures/training_curve.png" width="56%" alt="Validation accuracy by epoch for v1, v2 and v3">
  <img src="figures/confusion_matrix.png" width="34%" alt="v3 confusion matrix">
</p>

### Checks beyond test accuracy

Test accuracy on single photos is not the real task, so I also check the model on whole images.

**Mock sites with a known answer.** I built three 4 by 4 mosaics from test photos with stressed tiles in known places. v3 gets 43 of 48 zones right, and on the site below its top two problem areas are exactly the two stressed patches. It still raises false alarms on the all-healthy site.

<p align="center">
  <img src="figures/mock_site_A_answer_key.jpg" width="30%" alt="Answer key">
  <img src="figures/mock_site_A_area_map.jpg" width="30%" alt="Model output">
  <br><sub>Answer key (red is wilting soybean) and the model's output</sub>
</p>

**California natives by hand.** On 24 held-out iNaturalist photos v3 gets 22 right. The misses in this set are mostly label noise: iNaturalist's "no live leaves" tag includes plants that are just dormant.

<p align="center"><img src="figures/ca_natives_predictions.jpg" width="85%" alt="Predictions on California native photos"></p>

**My own overhead photos.** No labels for these, so it is a visual check. The model ignores concrete and shadows, which the old color rules rated Critical, and flags the corner with reddish, yellowing leaves. That corner may just be new rose growth, which is naturally red.

<p align="center">
  <img src="figures/area_map_real_photos.jpg" width="38%" alt="Plants outlined by tier">
  <img src="figures/area_heatmap_real_photos.jpg" width="38%" alt="Health heatmap">
</p>

**The field flight.** Results from the two zones I flew on 28 Nov 2026 are in the [main README](../README.md#where-it-stands). The model was working outside what it was trained on there (patches a few meters wide, seen from 8 m up), so I read those maps as "greener versus thinner", not as a diagnosis.

## How it works

### Training data

Nineteen public sources, each mapped to healthy or stressed. Classes that were ambiguous (mild wilt, a medium fertilizer rate, light tree damage) are dropped instead of guessed. The full list with label mappings is in [DATASETS.md](DATASETS.md).

| Group | Images | Why |
|:--|--:|:--|
| Field and leaf photos of crops (11 sources) | 30,521 | Disease, nutrient deficiency and wilting in real field conditions |
| California natives from iNaturalist | 10,508 | 798 native species; "green leaves" versus "no live leaves" |
| Overhead tree crowns from drone images | 11,396 | Larch trees labeled healthy or heavily damaged, seen from above |
| Tree and shrub leaves (6 sources) | 19,186 | Mango, date palm, grape, fig, bay, lemon; includes dieback, dry leaf and deficiency |

Each source is split 80/10/10 into train, validation and test, so every source shows up in testing. The tree crowns keep the dataset's own split so crowns from one drone image never land on both sides. When I add sources, the existing split stays untouched (`prepare_data.py --add`), which is what makes old and new models comparable.

### Model and training

- ConvNeXt-Tiny pretrained on ImageNet-22k, with a new two-class output layer.
- Two epochs training only the new layer, then eight fine-tuning the whole network with a one-cycle learning rate. About 5 minutes an epoch on a laptop RTX 4060.
- Augmentation aimed at drone photos: random 90 degree rotations and flips (an overhead photo has no "up"), crops covering 25 to 100% of the image, and brightness, contrast and color shifts.
- Stressed photos outnumber healthy ones about 2.6 to 1, so the loss is weighted by class.

### From one photo to a whole site

`analyze_areas.py` is the main tool.

1. It slides the network over the image in overlapping windows at two sizes. Each pixel's score is the weighted average of every window that covers it, which gives a smooth heatmap.
2. It finds vegetation by color and splits it into separate plants or patches with a watershed.
3. It outlines connected regions scoring under 0.40 as problem areas and ranks them by how bad and how big they are. Each gets a location ("upper left"), a size (percent of the site, or square meters if you give the drone's cm per pixel) and a suggested action.

Window size matters. A photo filled by one plant needs big windows (`--closeup`), or the network sees scraps of leaf: the same healthy photo scored 0.39 with site-sized windows and 0.86 with close-up ones. Large mosaics need a higher working resolution and smaller windows (`--work-size 4000 --windows 0.083 0.042`), and `--sparse` for seedlings and grass that do not form solid blobs.

`analyze_site.py` is the older version that scores a fixed grid. I kept it because the grid lines up with the mock-site answer keys.

## Tools built for CA LEAF

CA LEAF asked for two things in November 2026.

### Tree dieback screening (`analyze_orchard.py`)

They have Eutypa dieback in about 40 apricot trees. Eutypa kills one limb at a time, and the dead leaves stay on the branch for months ([UC IPM](https://ipm.ucanr.edu/PMG/GARDEN/FRUIT/DISEASE/eutypadieback.html)). From above that should look like a dead wedge in a green crown.

The tool finds each crown, measures how much of it is dead or stressed, and looks at where the damage sits. Damage concentrated on one side is flagged as limb dieback, with the side to check. Damage spread evenly is flagged as whole-canopy stress, and a crown that is mostly dead as severe decline. It learns each image's soil color from open ground so tan soil is not counted as dead leaves.

This is a screening idea, not a diagnosis. There are no public labeled Eutypa images to train on, and Botryosphaeria causes the same symptoms.

| Test | Result |
|:--|:--|
| Mock orchard: 16 crowns on dry soil with known conditions (`make_mock_orchard.py`) | 16 of 16 right, and the damaged side right on all 4 limb-dieback trees. Two crowns were split in half. |
| Real drone images of larch forest, 2,959 labeled trees (`eval_larch.py`, run with v2) | Damaged share of crown measured at 6% for healthy trees, 21% for light damage, 54% for heavy. Healthy versus heavy AUC 0.97. Only 49% of trees were found automatically in dense forest. |
| First real flight, 28 Nov 2026 | Failed. The trees were dropping leaves, shadows were long, and bare soil was read as dead canopy. |

<p align="center">
  <img src="figures/mock_orchard_input.jpg" width="36%" alt="Mock orchard">
  <img src="figures/mock_orchard_map.jpg" width="36%" alt="Orchard tool output">
  <br><sub>The mock orchard and the tool's output. It has only worked on this kind of clean test so far.</sub>
</p>

It needs a flight over trees in leaf before I can say whether it works.

### Cover crop timing (`cover_crop.py`)

Cover crops are cut down ("terminated") at a certain growth stage: cereals around heading, brassicas when they start to flower. From each overhead photo the tool measures green cover, greenness (VARI), flower pixels and straw-colored pixels. With several dated flights of the same plot it tracks the trend and says keep growing, plan to terminate in a week or two, or terminate now.

| Test | Result |
|:--|:--|
| Flowering detector on labeled mustard and radish photos (40 flowering, 40 not) | Caught 62%, 10% false alarms, AUC 0.86 |
| Drying detector on labeled oat photos (22 dry, 14 green) | Caught 73%, 43% false alarms, AUC 0.73 |
| Real field, 28 Nov 2026 | Green cover 7%, no flowering, stage "establishing". At first it read bare tan soil as straw; fixed by ignoring straw until green cover passes 30%. |

<p align="center"><img src="../docs/images/field/grid2_green_cover.png" width="70%" alt="Green cover per photo on the cover crop field"></p>

It cannot measure height from a single overhead photo. That needs a 3D model from overlapping photos or a marked pole in the plot.

## Site Analyzer app

`app.py` is a local web page for trying all of this on any image. Pick what you are checking (site survey, close-up, orchard trees or cover crop), drop in a photo, and it returns the maps, the list of areas to check and a downloadable report in a few seconds. Cover crop mode takes several photos from different dates.

```bash
.venv/Scripts/python ml/app.py
```

Then open http://127.0.0.1:7860.

## Setup

Run these from the repo root. Training needs an NVIDIA GPU.

```bash
py -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python -m pip install timm pillow numpy matplotlib scikit-learn opencv-python pyarrow requests flask
```

```bash
# build the training set (downloads go in ml/data/raw, see DATASETS.md)
.venv/Scripts/python ml/fetch_inaturalist.py
.venv/Scripts/python ml/prepare_data.py

# train, evaluate, compare versions
.venv/Scripts/python ml/train.py --batch 48 --epochs 8 --run health_v3
.venv/Scripts/python ml/evaluate.py --run health_v3
.venv/Scripts/python ml/compare_models.py health_v2 health_v3

# analyze images
.venv/Scripts/python ml/analyze_areas.py data/drone_imagery/grid_test
.venv/Scripts/python ml/analyze_areas.py mosaic.jpg --gsd 1 --work-size 4000 --windows 0.083 0.042 --sparse
.venv/Scripts/python ml/analyze_orchard.py orchard.jpg --gsd 2 --crown-m 4
.venv/Scripts/python ml/cover_crop.py plot_photos/ --crop mix

# label your own photos (H healthy, S stressed, D dead, N no plants)
.venv/Scripts/python ml/label_tool.py data/drone_imagery/grid_test --grid 4
```

The datasets (about 30 GB) and model weights (about 110 MB per version) stay on my machine. They are too big for git.

| File | What it does |
|:--|:--|
| `prepare_data.py`, `fetch_inaturalist.py` | Build the healthy / stressed training set |
| `train.py`, `evaluate.py`, `compare_models.py` | Train and test a model |
| `health_model.py` | Load a model and score crops |
| `analyze_areas.py`, `analyze_site.py` | Whole-site analysis, by area or by grid |
| `analyze_orchard.py`, `cover_crop.py` | The two CA LEAF tools |
| `app.py` | Web app |
| `label_tool.py` | Label grid cells from my own photos |
| `predict.py`, `make_test_samples.py`, `make_mock_orchard.py`, `eval_larch.py`, `eval_cover_crop.py`, `compare_on_site_photos.py` | Tests and test data |

## Limits

- Most training photos are close-ups or side views. The overhead data is larch crowns and one soybean set, which is not much variety.
- The native plant labels are rough. "No live leaves" mixes dead plants with dormant ones, so the model knows dead-looking from green but not early stress in natives.
- The score is the model's confidence that something is healthy, not how badly stressed it is. Most scores land near 0 or 1, so the middle two tiers are rarely used.
- "No plants" is decided by a color rule, not learned. It handles soil and concrete but can be fooled by strongly colored surfaces.
- Reddish new growth and fall color can look like stress.
- Everything here uses visible light. Early drought stress often only shows in near-infrared.
