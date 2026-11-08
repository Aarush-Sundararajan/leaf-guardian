# LEAF Guardian: Neural-Network Health Classifier

This folder holds the machine-learning version of LEAF Guardian's plant-health scoring. It is planned to replace, or work alongside, the hand-tuned color rules in `software/ndvi_pipeline/rgb_health.py`.

**Goal:** given **one full stitched site image**, rate the health of every zone separately, and say **which areas to focus on**.

```
 stitched site image ─► split into zones ─► neural network scores each zone ─► tiers ─► focus areas + report
                                            (P(healthy), 0–1)                  (Healthy / Monitor /
                                                                                Action Needed / Critical)
```

## Results

Two versions have been trained (about 20 minutes each on a laptop RTX 4060 GPU). **v2 is the default.**

| | v1 (crop datasets) | **v2 (+ California natives)** |
|:--|:--|:--|
| Training data | 11 public datasets, 30,521 images | + **10,508 iNaturalist photos of 798 California native species** = 41,029 images |
| Augmentation | flips, ±20° rotation | + **random 90° rotations** (overhead photos have no "up") |
| **California natives** (1,050 held-out photos) | 61.3% (barely better than guessing) | **90.0%** |
| Original 11 sources (3,044 held-out photos) | 96.8% | 96.6% |
| Drone (UAV) images (284 held-out) | 99.6% | **100%** |
| Whole test set | 96.9%, ROC-AUC 0.992 | 94.9%, ROC-AUC 0.985 (includes the harder native photos) |
| Hand-check photos (`test_samples/individual`) | 41 / 43 | 41 / 43 |
| Hand-check **California natives** (`test_samples/individual_ca_natives`) | — | 20 / 24 |
| Mock stitched sites, grid mode (48 zones) | 44 / 48 | 42 / 48 (more false alarms on the all-healthy site) |

**Takeaway:** adding California natives raised native-plant accuracy from 61% to 90% without hurting the other datasets. The cost is that v2 is a little more suspicious of pale, sunlit foliage: it raised more false alarms on the all-healthy mock site. Several of v2's "mistakes" on native plants are really label noise in the iNaturalist data. For example, one "healthy" photo shows only oak bark, and one "no live leaves" photo shows a plant in full bloom.

<p align="center">
  <img src="figures/training_curve.png" width="58%" alt="Training curves v1 vs v2">
  <img src="figures/confusion_matrix.png" width="34%" alt="v2 confusion matrix">
</p>

### California native plants

<p align="center">
  <img src="figures/ca_natives_predictions.jpg" width="90%" alt="v2 predictions on held-out California native photos">
  <br><sub>v2 on 24 held-out iNaturalist photos of California natives (green border = correct, red = wrong): 20 / 24 correct.</sub>
</p>

### On real overhead photos

The real test is the project's own overhead photos (`data/drone_imagery/grid_test`). There are no labels for these yet, so this is a visual check.

<p align="center">
  <img src="figures/real_overhead_site_map.jpg" width="55%" alt="Neural-network site map of real overhead photos">
</p>

- Concrete, shadows, and the railing are marked **No plants** (grey). The old color-rule scorer rated these 0.07–0.14, i.e. *Critical*, which would cause a false alarm on every path.
- Healthy green rose foliage scores high (overall plant health 0.87 with v2).
- The upper-left corner of reddish-brown, yellowing leaves is the area flagged for attention. *Caveat:* young rose leaves are naturally reddish, so this needs ground truth to confirm.

Side-by-side with the rule-based scorer: [`figures/nn_vs_rules_real_photos.jpg`](figures/nn_vs_rules_real_photos.jpg).

### Mock site with a known answer

<p align="center">
  <img src="figures/mock_site_A_answer_key.jpg" width="31%" alt="Answer key: red = stressed">
  <img src="figures/mock_site_A_map.jpg" width="31%" alt="Grid-mode output">
  <img src="figures/mock_site_A_area_map.jpg" width="31%" alt="Area-mode output">
  <br><sub>Left: answer key (red = wilting soybean). Middle: grid mode. Right: area mode. Both find problem area #1 upper-left and #2 lower-right.</sub>
</p>

## Try it: Site Analyzer app

A local web app for testing the model on any image. Upload a drone photo or a stitched site image (or click a sample) to get the problem-area map, the health heatmap, a ranked "where to focus" list, a table of every plant found, and a downloadable report.

```bash
.venv/Scripts/python -m pip install flask      # one time
.venv/Scripts/python ml/app.py                 # then open http://127.0.0.1:7860
```

- **What are you checking?** Pick one of four modes:
  - *Site / drone survey:* many plants; the default.
  - *Close-up:* one plant fills the photo.
  - *Orchard trees:* per-tree dieback.
  - *Cover crop:* termination timing. Accepts several photos of the same plot from different dates.

  The model looks through windows sized relative to the image, so the right mode matters. A healthy close-up scored 0.39 with site-sized windows but 0.86 in close-up mode.
- **Drone resolution (optional):** cm per pixel. When set, problem areas are reported in **m²**.
- Images under 1,000 px get a warning: the model needs leaf-level detail, so tiny images are less reliable.
- The model loads once onto the GPU. Each analysis takes about 2–4 s.

<p align="center"><img src="figures/site_analyzer_app.jpg" width="85%" alt="Site Analyzer app"></p>

## For CA LEAF: orchard dieback and cover-crop timing

In November 2026, CA LEAF members described two real needs:
1. Their **~40 apricot trees** have **Eutypa dieback** in the treetops.
2. Their **cover crops** (cereal grains and brassicas) need to be **terminated** (chopped down) once they reach a certain height and start drying out.

Two new modes address these.

### Orchard mode: per-tree dieback screening (`analyze_orchard.py`)

**What Eutypa looks like from above.** Eutypa dieback kills **one limb at a time**. In late spring or summer the branch wilts suddenly, and its **brown, curled leaves stay attached**, often into the next winter ([UC IPM](https://ipm.ucanr.edu/PMG/GARDEN/FRUIT/DISEASE/eutypadieback.html)). From the air, that shows up as a dead *wedge* inside an otherwise green crown.

**How it works:**
1. **Find each tree crown.** Plant pixels are separated by the shadow gaps between crowns, and the crown size is estimated automatically, or set from the drone resolution plus the crown diameter in meters.
2. **Measure dead foliage.** Within each crown, dead or stressed foliage = neural-network stress (crown-sized windows) OR dead-leaf color.
3. **Exclude soil.** Dry soil is the same tan as dead leaves, so the tool **learns each site's soil color** from open ground and never counts soil as dead leaves.
4. **Classify the damage pattern** by where the damage sits in the crown:

| Pattern | Status | Suggested action |
|:--|:--|:--|
| < 5% of crown | Healthy | — |
| Damage concentrated in one side (≥ 65% of it within a 135° wedge) | **Limb dieback (Eutypa-like)** | Inspect that limb for cankers at old pruning wounds and amber gum; if confirmed, prune ≥ 1 ft below the canker in dry summer weather |
| Damage spread evenly | Whole-canopy stress | Check irrigation and soil moisture first, then nutrients and roots |
| ≥ 60% of crown | Severe decline | Inspect trunk and roots; consider replacement |

It also reports **which side** of the crown is affected, so a crew knows which limb to check.

**This is screening, not diagnosis.** No public labeled Eutypa image dataset exists, so there is no Eutypa-specific classifier. *Botryosphaeria* causes similar dieback, so confirm flagged trees in the field or with a lab.

**Testing:**

| Test | Result |
|:--|:--|
| **Mock orchard**: 16 crowns cut from real overhead canopy photos on dry soil, with known conditions (`make_mock_orchard.py`) | **16 / 16 trees classified correctly**; **damaged side correct for all 4 limb-dieback trees**; measured dieback ~31% vs. true ~30%. Two crowns were split in two (18 trees counted) |
| **Real drone imagery with per-tree labels**: larch casebearer damage, Sweden (`eval_larch.py`) | **Damage scoring works:** across 2,959 labeled crowns in 60 held-out images, the measured damaged share of the crown is 6% healthy / 21% light damage / 54% heavy damage. **AUC 0.97** for healthy vs. heavily damaged (0.85 light vs. heavy). **Automatic crown finding is weak in dense forest:** 49% of labeled crowns found, with the size estimate off ~1.3× on median. Give `--gsd` and `--crown-m` there |

Dense forest is harder than an orchard, where trees have open ground between them. For LEAF's apricot grove, enter the drone resolution and a typical crown diameter (about 4–6 m for mature apricots) to make tree separation reliable.

<p align="center">
  <img src="figures/mock_orchard_input.jpg" width="38%" alt="Mock orchard input">
  <img src="figures/mock_orchard_map.jpg" width="38%" alt="Orchard mode output">
  <br><sub>Mock orchard test. Left: input (4 trees with one dead limb, 2 with all-over stress, 2 mostly dead). Right: orchard mode output. Red tint = dead or stressed foliage; outline color = status.</sub>
</p>

**Best survey timing:**
- **Summer:** dead leaves contrast with green foliage.
- **Winter:** Eutypa-killed limbs keep their dry leaves after healthy limbs have dropped theirs.

### Cover crop mode: when to terminate (`cover_crop.py`)

Cover crops are usually terminated at a growth stage, before they set seed and while they still hold water and nutrients:
- **cereals:** around boot to heading (about 18–24 in for rye)
- **brassicas:** at first flowering

For each overhead photo of the plot, cover crop mode measures:
- **green cover**
- **greenness** (VARI), which falls as plants mature and dry
- **flowering**: yellow (mustard, canola) and white (radish) flowers
- **straw / drying**: seed heads and senescence

With **several dated flights** (dates are read from the photos or filenames), it also tracks the trend and recommends one of:
- **keep growing**
- **schedule termination in 1–2 weeks** (growth has slowed, or greenness is past its peak)
- **terminate now** (flowering has started, or cereals are heading and drying)

| Test on real photos labeled by iNaturalist volunteers (`eval_cover_crop.py`) | Detected | False alarms | AUC |
|:--|:--|:--|:--|
| Brassica **flowering** (black mustard, shortpod mustard, wild radish; 40 + 40) | 62% | 10% | 0.86 |
| Cereal **drying** (wild / cultivated oats; 22 dried + 14 green) | 73% | 43% | 0.73 |

The oat false alarms mostly come from dry grass in the *background* of ground-level photos. Overhead plot photos should do better, but this is untested until there is real plot imagery. The trend logic was checked on synthetic flight sequences (still growing / growth slowed / past peak / flowering).

**Height can't be measured from one overhead photo.** To track height, either:
- fly overlapping photos and build a 3D canopy height model (e.g. [OpenDroneMap](https://www.opendronemap.org/); researchers used this kind of point cloud to spot Eutypa in vineyards, [Ouyang et al. 2021](https://oeno-one.eu/article/view/3078)), or
- photograph a marked height pole in the plot.

## How it works

### Training data

Eleven public datasets (see [DATASETS.md](DATASETS.md) for the full catalog of 245), plus California natives from iNaturalist, were merged into one **healthy vs. stressed** dataset of **41,029 images**:

| Source | Images used | Why it's included |
|:--|--:|:--|
| Banana leaf nutrients | 5,348 | Nutrient deficiency (abiotic stress) |
| Grapevine leaf disease (Portugal) | 5,267 | Vineyard field photos |
| SoyNet | 3,655 | Field soybean, healthy vs. diseased |
| Three-plant leaf disease | 3,639 | Tree/shrub leaves, smartphone field photos |
| MH-SoyaHealthVision **UAV** | 2,842 | **Drone imagery**, closest to LEAF Guardian's view |
| MH-SoyaHealthVision leaf | 2,782 | Field leaf photos |
| PlantDoc | 2,572 | In-the-wild photos, 13 species |
| Soybean leaf wilt | 1,419 | **Wilting / drought-type stress**, canopy view |
| Bean disease (Uganda) | 1,295 | Field photos |
| CoLeaf (coffee nutrients) | 902 | Nutrient deficiency |
| Maize nitrogen deficiency | 800 | Nitrogen stress in the field |
| **iNaturalist California natives** (v2) | **10,508** | **798 native species**. *Green leaves* → healthy; *no live leaves* → stressed (dead or dormant). Downloaded by `fetch_inaturalist.py`; CC0 / CC BY / CC BY-NC, with attribution saved |

Each source's classes were mapped to `healthy` or `stressed`. Ambiguous classes (mild wilt level 1, medium nitrogen rate) were dropped rather than guessed. Every source was split 80/10/10 into train / validation / test, so each one is represented in testing.

### Model

- **Transfer learning** from **ConvNeXt-Tiny**, a modern image network pretrained on ImageNet-22k (14 million images).
- **Phase 1:** freeze the pretrained network and train only a new 2-class output layer (2 epochs).
- **Phase 2:** unfreeze everything and fine-tune with a small learning rate (8 epochs, one-cycle schedule, mixed precision on an RTX 4060 laptop GPU).
- **Augmentation chosen for overhead drone photos:** random 90° rotations and flips in every direction (an overhead image has no "up"), random crops covering 25–100% of each image (so the model learns from partial views like one zone of a site), small rotations, and strong brightness / contrast / white-balance changes (drone cameras vary a lot).
- **Class weights** balance the loss, since stressed images outnumber healthy ones about 3.4 : 1.

### Scoring a full site: area mode (recommended)

`analyze_areas.py` finds **individual plants and problem areas** instead of using a fixed grid:

1. **Health heatmap.** The network slides across the stitched image in overlapping windows at two scales. Each pixel's health is the weighted average of every window covering it, which gives a smooth map.
2. **Plants.** Vegetation pixels are found by color (shadows enclosed by foliage are filled in). Touching plants are separated with a distance-transform **watershed**, and each plant / patch gets its own health score and tier.
3. **Problem areas.** Connected plant regions scoring below 0.40 (*Action Needed* / *Critical*) are outlined along the real plant shapes. They are ranked by severity × size, with a location, a size (% of site, or **m²** when `--gsd` gives the drone's cm-per-pixel resolution), and a recommended action.

| Mock site (known answer) | Result |
|:--|:--|
| Site A: stressed block upper-left + one tile lower-right | #1 upper-left, #2 lower-right ✔ |
| Site B: all healthy | 4 false-alarm areas (2–7% of site each) ✘ |
| Site C: diagonal band covering 50% of the site | #1 = 52% of site ✔, plus one 1.3% false alarm |

<p align="center">
  <img src="figures/area_map_real_photos.jpg" width="45%" alt="Area-mode map of real overhead photos">
  <img src="figures/area_heatmap_real_photos.jpg" width="45%" alt="Health heatmap">
  <br><sub>Left: plants outlined and colored by tier, with numbered problem areas. Right: health heatmap (red = unhealthy, blue = healthy).</sub>
</p>

### Scoring a full site: grid mode

`analyze_site.py` takes a stitched image, or a folder of `row.col.jpg` photos that it stitches first, and then:

1. Splits it into zones (3 × 3 per photo by default, matching `stitch_grid.py`).
2. Scores each zone with the network. **Score = probability the zone is healthy.**
3. Marks zones with under 15% vegetation pixels as **No plants**, since the network was only trained on plants.
4. Assigns the same four tiers as the rule-based scorer.
5. Groups neighbouring *Action Needed* / *Critical* zones into **focus areas** and ranks them by severity × size. Each area gets a plain-language location ("upper-left", "center", …) and a recommended action.
6. Writes an annotated map with numbered focus areas, a text report, and a JSON file.

## Usage

All commands run from the repo root using the project's virtual environment.

```bash
# one-time setup
py -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python -m pip install timm pillow numpy matplotlib scikit-learn opencv-python pyarrow

# 1. build the training set (expects the downloads described in DATASETS.md in ml/data/raw/)
.venv/Scripts/python ml/fetch_inaturalist.py   # California natives from iNaturalist (~15 min)
.venv/Scripts/python ml/prepare_data.py

# 2. train and evaluate
.venv/Scripts/python ml/train.py --batch 48 --epochs 8 --run health_v2
.venv/Scripts/python ml/evaluate.py --run health_v2

# 3. analyze a site (area mode: plants + problem areas), or grid mode
.venv/Scripts/python ml/analyze_areas.py data/drone_imagery/grid_test
.venv/Scripts/python ml/analyze_areas.py path/to/composite.jpg --gsd 0.5   # 0.5 cm/pixel -> areas in m²
.venv/Scripts/python ml/analyze_areas.py path/to/closeup.jpg --closeup      # one plant fills the photo
.venv/Scripts/python ml/analyze_orchard.py path/to/orchard.jpg --gsd 2 --crown-m 4   # apricot orchard
.venv/Scripts/python ml/cover_crop.py path/to/plot_flights/ --crop mix          # several dated photos
.venv/Scripts/python ml/analyze_site.py data/drone_imagery/grid_test
.venv/Scripts/python ml/analyze_site.py path/to/composite.png --grid 8

# 4. label your own survey photos for fine-tuning
.venv/Scripts/python ml/label_tool.py data/drone_imagery/grid_test --grid 4
```

| File | Purpose |
|:--|:--|
| `DATASETS.md` | Catalog of 245 relevant public datasets, ranked by fit |
| `fetch_inaturalist.py` | Downloads California native plant photos with health labels from iNaturalist |
| `prepare_data.py` | Merges source datasets into `healthy` / `stressed` folders |
| `train.py` | Two-phase transfer-learning training |
| `evaluate.py` | Test-set accuracy, ROC-AUC, confusion matrix, per-source accuracy |
| `health_model.py` | Load the model; score a list of crops or a whole image grid |
| `app.py` | **Site Analyzer web app: upload an image, get the full analysis in the browser** |
| `analyze_orchard.py` | **Orchard mode: per-tree dieback screening (Eutypa-like limb dieback vs. whole-canopy stress)** |
| `cover_crop.py` | **Cover crop mode: green cover, greenness, flowering, drying, and termination timing across flights** |
| `eval_larch.py`, `make_mock_orchard.py`, `eval_cover_crop.py` | Tests for orchard and cover crop modes |
| `analyze_areas.py` | **Full-site analysis by area: health heatmap, individual plants, ranked problem areas** |
| `analyze_site.py` | Full-site analysis on a fixed grid: zone scores, tiers, focus areas |
| `compare_on_site_photos.py` | Side-by-side: neural network vs. rule-based scorer on our photos |
| `label_tool.py` | Keyboard tool to label grid cells (H / S / D / N) for fine-tuning |

Large files (datasets in `ml/data/`, model weights in `ml/runs/`) are not committed to git.

## Limitations and next steps

**Limitations (be upfront about these in any write-up)**

1. **Mostly not overhead data.** LEAF Guardian's drone photos will be taken straight down, but most training images, including all the iNaturalist photos, are close-ups or side views. Only the soybean UAV set is truly overhead. The model does well on it (100%), but that is one crop.
2. **California native labels are approximate.** iNaturalist's "no live leaves" mixes dead plants with naturally dormant ones (summer-dormant buckeye, winter oaks), and some photos are mislabeled. v2 learns "dead or leafless" well, but not early, subtle stress in natives.
3. **Scores are confidences, not severity.** The model outputs "probability healthy", which is usually near 0 or 1. As a result, the *Monitor* and *Action Needed* tiers are rarely used. A severity scale needs graded labels (e.g. the wilt dataset's 0–5 levels).
4. **"No plants" is a color rule, not learned.** Dull soil and concrete are excluded correctly, but strongly orange surfaces (like walls under the Tello's warm color cast) pass as plants.
5. **Lighting.** Very sunlit, washed-out foliage scores lower than it should.
6. **Stress vs. natural color.** Reddish new growth or naturally yellow-green species can look like stress.

**Next steps, in order**

1. **Label our own overhead photos of CA LEAF plantings** with `label_tool.py` (H / S / D / N), starting with every survey flight.
2. **Add overhead training data** from [DATASETS.md](DATASETS.md): deadtrees.earth, OAM-TCD, wetveg2mm riparian vegetation, woody-plant encroachment UAV, larch casebearer.
3. **Train v2** with:
   - full 90° rotations, since overhead images have no "up"
   - a learned **no plants** class
   - a **dead** class, so the four labels match the labeling tool
4. **Graded severity:** use ordinal labels (wilt 0–5, nitrogen rates) so scores spread across all four tiers.
5. **Fine-tune on CA LEAF imagery** and publish it as the first labeled California native plant-health dataset.
