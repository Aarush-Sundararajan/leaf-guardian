# LEAF Guardian: Neural-Network Health Classifier

This folder holds the machine-learning version of LEAF Guardian's plant-health scoring. It is planned to replace, or work alongside, the hand-tuned color rules in `software/ndvi_pipeline/rgb_health.py`.

**Goal:** given **one full stitched site image**, rate the health of every zone separately, and say **which areas to focus on**.

```
 stitched site image ─► split into zones ─► neural network scores each zone ─► tiers ─► focus areas + report
                                            (P(healthy), 0–1)                  (Healthy / Monitor /
                                                                                Action Needed / Critical)
```

## Results (v1)

Trained in about 20 minutes on a laptop RTX 4060 GPU.

| Test | Result |
|:--|:--|
| **Held-out test set** (3,044 images never seen in training) | **96.9% accuracy**, ROC-AUC **0.992** |
| Healthy class | precision 0.91, recall 0.95 |
| Stressed class | precision 0.99, recall 0.97 |
| **Drone (UAV) images** in the test set | **99.6%** (284 images) |
| Weakest sources | maize nitrogen 91.2%, banana nutrients 91.6% (subtle nutrient stress) |
| Hand-check photos (`test_samples/individual`) | 41 / 43 correct |
| **Mock stitched sites** (3 sites × 16 zones, zone by zone) | **44 / 48 zones correct (92%)**. Focus area #1 lands on the true stressed cluster |

<p align="center">
  <img src="figures/training_curve.png" width="58%" alt="Training curve">
  <img src="figures/confusion_matrix.png" width="34%" alt="Confusion matrix">
</p>

### On real overhead photos

The real test is the project's own overhead photos (`data/drone_imagery/grid_test`). There are no labels for these yet, so this is a visual check.

<p align="center">
  <img src="figures/real_overhead_site_map.jpg" width="55%" alt="Neural-network site map of real overhead photos">
</p>

- Concrete, shadows, and the railing are marked **No plants** (grey). The old color-rule scorer rated these 0.07–0.14, i.e. *Critical*, which would cause a false alarm on every path.
- Healthy green rose foliage scores 0.72–1.00.
- Focus area **#1** is the upper-left corner of reddish-brown, yellowing leaves. *Caveat:* young rose leaves are naturally reddish, so this needs ground truth to confirm.

Side-by-side with the rule-based scorer: [`figures/nn_vs_rules_real_photos.jpg`](figures/nn_vs_rules_real_photos.jpg).

### Mock site with a known answer

<p align="center">
  <img src="figures/mock_site_A_answer_key.jpg" width="38%" alt="Answer key: red = stressed">
  <img src="figures/mock_site_A_map.jpg" width="38%" alt="Model output with focus areas">
  <br><sub>Left: answer key (red = wilting soybean). Right: model output. All 4 stressed zones are flagged and grouped into focus areas #1 (upper-left) and #2 (lower-right). One healthy zone, (2,1), is also flagged.</sub>
</p>

## How it works

### Training data

Eleven public datasets (see [DATASETS.md](DATASETS.md) for the full catalog of 245) were merged into one **healthy vs. stressed** dataset of **30,521 images**:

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

Each source's classes were mapped to `healthy` or `stressed`. Ambiguous classes (mild wilt level 1, medium nitrogen rate) were dropped rather than guessed. Every source was split 80/10/10 into train / validation / test, so each one is represented in testing.

### Model

- **Transfer learning** from **ConvNeXt-Tiny**, a modern image network pretrained on ImageNet-22k (14 million images).
- **Phase 1:** freeze the pretrained network and train only a new 2-class output layer (2 epochs).
- **Phase 2:** unfreeze everything and fine-tune with a small learning rate (8 epochs, one-cycle schedule, mixed precision on an RTX 4060 laptop GPU).
- **Augmentation chosen for drone use:** random crops covering 25–100% of each image (so the model learns from partial views like a grid zone), flips in every direction (aerial images have no "up"), rotation, and strong brightness / contrast / white-balance changes (drone cameras vary a lot).
- **Class weights** balance the loss, since stressed images outnumber healthy ones about 3.4 : 1.

### Scoring a full site: area mode (recommended)

`analyze_areas.py` finds **individual plants and problem areas** instead of using a fixed grid:

1. **Health heatmap.** The network slides across the stitched image in overlapping windows at two scales. Each pixel's health is the weighted average of every window covering it, which gives a smooth map.
2. **Plants.** Vegetation pixels are found by color (shadows enclosed by foliage are filled in). Touching plants are separated with a distance-transform **watershed**, and each plant / patch gets its own health score and tier.
3. **Problem areas.** Connected plant regions scoring below 0.40 (*Action Needed* / *Critical*) are outlined along the real plant shapes. They are ranked by severity × size, with a location, a size (% of site, or **m²** when `--gsd` gives the drone's cm-per-pixel resolution), and a recommended action.

| Mock site (known answer) | Result |
|:--|:--|
| Site A: stressed block upper-left + one tile lower-right | #1 upper-left, #2 lower-right ✔ |
| Site C: diagonal band covering 50% of the site | #1 = 49% of site ✔, plus one 0.7% false alarm |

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
.venv/Scripts/python ml/prepare_data.py

# 2. train and evaluate
.venv/Scripts/python ml/train.py --batch 48 --epochs 8 --run health_v1
.venv/Scripts/python ml/evaluate.py --run health_v1

# 3. analyze a site (area mode: plants + problem areas), or grid mode
.venv/Scripts/python ml/analyze_areas.py data/drone_imagery/grid_test
.venv/Scripts/python ml/analyze_areas.py path/to/composite.jpg --gsd 0.5   # 0.5 cm/pixel -> areas in m²
.venv/Scripts/python ml/analyze_site.py data/drone_imagery/grid_test
.venv/Scripts/python ml/analyze_site.py path/to/composite.png --grid 8

# 4. label your own survey photos for fine-tuning
.venv/Scripts/python ml/label_tool.py data/drone_imagery/grid_test --grid 4
```

| File | Purpose |
|:--|:--|
| `DATASETS.md` | Catalog of 245 relevant public datasets, ranked by fit |
| `prepare_data.py` | Merges source datasets into `healthy` / `stressed` folders |
| `train.py` | Two-phase transfer-learning training |
| `evaluate.py` | Test-set accuracy, ROC-AUC, confusion matrix, per-source accuracy |
| `health_model.py` | Load the model; score a list of crops or a whole image grid |
| `analyze_areas.py` | **Full-site analysis by area: health heatmap, individual plants, ranked problem areas** |
| `analyze_site.py` | Full-site analysis on a fixed grid: zone scores, tiers, focus areas |
| `compare_on_site_photos.py` | Side-by-side: neural network vs. rule-based scorer on our photos |
| `label_tool.py` | Keyboard tool to label grid cells (H / S / D / N) for fine-tuning |

Large files (datasets in `ml/data/`, model weights in `ml/runs/`) are not committed to git.

## Limitations and next steps

**Limitations (be upfront about these in any write-up)**

1. **Mostly not overhead data.** LEAF Guardian's drone photos will be taken straight down, but most training images are close-ups or side views. Only the soybean UAV set is truly overhead. The model does well on it (99.6%), but that is one crop.
2. **Not California natives.** Every training species is a crop. Results on native shrubs, grasses, and wildflowers are untested.
3. **Scores are confidences, not severity.** The model outputs "probability healthy", which is usually near 0 or 1. As a result, the *Monitor* and *Action Needed* tiers are rarely used. A severity scale needs graded labels (e.g. the wilt dataset's 0–5 levels).
4. **"No plants" is a color rule, not learned.** Dull soil and concrete are excluded correctly, but strongly orange surfaces (like walls under the Tello's warm color cast) pass as plants.
5. **Lighting.** Very sunlit, washed-out foliage scores lower than it should.
6. **Stress vs. natural color.** Reddish new growth or naturally yellow-green species can look like stress.

**Next steps, in order**

1. **Label our own overhead photos** with `label_tool.py` (H / S / D / N), starting with every survey flight.
2. **Add overhead training data** from [DATASETS.md](DATASETS.md): deadtrees.earth, OAM-TCD, wetveg2mm riparian vegetation, woody-plant encroachment UAV, larch casebearer.
3. **Train v2** with:
   - full 90° rotations, since overhead images have no "up"
   - a learned **no plants** class
   - a **dead** class, so the four labels match the labeling tool
4. **Graded severity:** use ordinal labels (wilt 0–5, nitrogen rates) so scores spread across all four tiers.
5. **Fine-tune on CA LEAF imagery** and publish it as the first labeled California native plant-health dataset.
