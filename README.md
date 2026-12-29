<p align="center">
  <img src="docs/images/banner.png" alt="LEAF Guardian" width="100%">
</p>

# LEAF Guardian

LEAF Guardian is my project to help small restoration nonprofits keep track of plant health with a cheap drone. The drone photographs a planting site from above, software stitches the photos into one map, and a neural network marks the areas that look stressed so volunteers know where to go first.

I am building it with CORE, the California Orchard Restoration Experiment. It is still research. Some parts work well, some have only been tested on mock data, and one failed on its first real flight. I try to be clear below about which is which.

More detail: [project proposal](docs/PROJECT_PROPOSAL.md), [machine learning notes](ml/README.md), [dataset list](ml/DATASETS.md), [dev log](DEVLOG.md).

## The problem

A coordinator at a small restoration nonprofit looks after 5 to 20 planting sites with a handful of volunteers and a budget that mostly goes to plants. They check on plants by walking each site, and most sites get one to three visits a year.

A plant that starts struggling can usually be saved for the first two or three months. Early drought stress shows up in near-infrared before the eye can see it, then the leaves yellow, then they brown. If the next visit is four months away, the plant is dead when someone finally looks.

The tools that could catch this were not built for these groups:

| Option | Cost | Why it doesn't fit |
|:--|:--|:--|
| Walking the site (what they do now) | Volunteer time | Slow, depends on who is looking, leaves no record, misses early stress |
| Satellite imagery | Free to about $1,500 a month | Sentinel-2 pixels are 10 m wide, bigger than a cluster of seedlings |
| Hired aerial survey | $300 to $5,000 per survey | Too expensive to repeat, and takes weeks to schedule |
| Commercial multispectral drone | $18,000 and up | More than many of these groups spend in a year |

My target is a kit of a few hundred dollars that a volunteer can run.

## How it works

<p align="center">
  <img src="docs/images/pipeline.png" alt="Plan, fly, capture, stitch, score, report" width="100%">
</p>

Each area gets a health score from 0 to 1 and one of four tiers:

| Tier | Score | What to do |
|:--|:--|:--|
| Healthy | 0.65 and up | Nothing |
| Monitor | 0.40 to 0.65 | Look at it within two weeks |
| Action Needed | 0.20 to 0.40 | Water it and check for pests or disease within a week |
| Critical | below 0.20 | Go now |

## Where it stands

**Health model.** The current model (v3) is a ConvNeXt-Tiny network fine-tuned on 71,611 photos from 19 public sources, including 10,508 photos of California native plants and 11,396 overhead drone crops of tree crowns. On 8,265 test photos it never saw, it gets 96.7% right. It gets 90% on California natives and 99.7% on the overhead tree crowns. Details and caveats are in the [ML notes](ml/README.md).

**First real flight (28 Nov 2026).** I flew two zones by hand with a DJI Mini 4K, 52 photos in total. The software placed every photo using the GPS, heading and altitude saved in the file, then analyzed the mosaics.

<table>
  <tr>
    <td width="50%"><img src="docs/images/field/grid2_1_stitched.jpg" alt="Stitched cover crop field"></td>
    <td width="50%"><img src="docs/images/field/grid2_3_heatmap.jpg" alt="Health heatmap of the cover crop field"></td>
  </tr>
  <tr>
    <td align="center"><sub>Zone 2, a newly seeded cover crop field: 28 photos stitched by GPS</sub></td>
    <td align="center"><sub>Health heatmap of the vegetated patches (blue is healthy, red is not)</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/field/grid1_1_stitched.jpg" alt="Stitched tree zone"></td>
    <td width="50%"><img src="docs/images/field/grid1_2_analyzed.jpg" alt="Analyzed tree zone"></td>
  </tr>
  <tr>
    <td align="center"><sub>Zone 1, young trees and a mulch path: 24 photos</sub></td>
    <td align="center"><sub>Vegetated patches colored by tier, with the problem areas numbered</sub></td>
  </tr>
</table>

What I learned from it:

- The cover crop check worked. Green cover was about 7% (2 to 13% per photo) with no flowering, so the crop is still establishing. This flight is the baseline for later ones.
- The per-tree dieback check failed. The trees were dropping their leaves for winter, the shadows were long, and the tool read bare soil as dead canopy. It needs trees in leaf.
- I flew too low with too little overlap. At 6 to 10 m each photo covers about 11 by 6 m, and I moved about that far between shots, so the mosaics have gaps. Next time I will fly near 20 m with about 70% overlap, closer to midday.

**Requests from CORE.** When I showed them the project they asked for two things: a way to spot Eutypa dieback in their roughly 40 apricot trees, and help timing when to cut down (terminate) their cover crops. Both now exist as early tools. See the [ML notes](ml/README.md#tools-built-for-core).

**Try it.** There is a small local web app. Drop in a photo and it returns the map, the heatmap, a ranked list of areas to check and a report.

```bash
.venv/Scripts/python ml/app.py
```

Then open http://127.0.0.1:7860.

<p align="center"><img src="ml/figures/site_analyzer_app.jpg" width="80%" alt="Site Analyzer app"></p>

## How I got here

### Software

**1. Satellite data first.** Before I had a drone I built the scoring pipeline on Sentinel-2 imagery of Coyote Hills Regional Park in Fremont. It computes NDVI from the red and near-infrared bands and a greenness index from the visible bands, scores a 9 by 9 grid with each, and maps where the two disagree.

<p align="center">
  <img src="data/sentinel_data/color_images/sat_rgb_2022-Aug-CoyoteHills.png" width="45%" alt="Sentinel-2 true color">
  <img src="data/sentinel_data/color_images/ndvi_2022-Aug-CoyoteHills.png" width="45%" alt="Sentinel-2 NDVI">
</p>

The most useful thing that came out of this was a bug. Greenish bay water has the same hue as leaves, so the color score called it healthy vegetation while NDVI correctly said it was not. Requiring a minimum color saturation fixed it, because water is washed out next to real foliage.

<p align="center">
  <img src="data/sentinel_data/combined_maps/discrepancy_comparison.png" width="90%" alt="Disagreement between color and NDVI scores before and after the saturation fix">
</p>

Satellite data cannot do the real job, though. One pixel covers 100 square meters and a seedling covers less than one. I keep the satellite pipeline as a baseline to compare against.

**2. Real photos and a rule-based score.** Next I photographed plants from above in a grid and wrote `stitch_grid.py` to tile them and score each cell. The score averages two things: the share of green versus yellow and brown pixels (in HSV color space), and VARI, a published vegetation index that only needs red, green and blue.

<p align="center">
  <img src="docs/images/real_grid_composite_2x2.jpg" width="38%" alt="Stitched overhead photos">
  <img src="docs/images/real_grid_analyzed_2x2.jpg" width="38%" alt="Rule-based scores per cell">
</p>

This works on clean photos but breaks easily. It rated concrete and shadows as Critical, and it depends on thresholds I tuned by hand.

**3. A neural network.** The model replaces those thresholds with something learned from labeled photos. It also finds individual plants and outlines problem areas, where the rule-based version scored a fixed grid. The [ML notes](ml/README.md) cover the data, the three versions and the tests.

**4. GPS mosaics.** Tiling photos edge to edge repeats any ground that two photos share. `mosaic_gps.py` puts each photo where it was actually taken, at its true scale, so overlapping ground appears once.

### Hardware

**DJI Tello (about $150).** I chose it because it can be flown from Python on a laptop. It hovers, flies a square, and flew a full 3 by 3 grid mission on its own, taking a photo at each stop. That proved the loop from flight to report. Its camera is the problem: it cannot look down (the downward camera is reserved for positioning), the frames have a strong blue cast, and without GPS it drifts outdoors.

<p align="center">
  <img src="docs/images/tello_vertical_grid_composite_3x3.jpg" width="45%" alt="Tello grid mission composite">
  <img src="docs/images/tello_vertical_grid_analyzed_3x3.jpg" width="45%" alt="Tello grid mission analyzed">
  <br><sub>The first autonomous Tello mission, flown indoors against a wall because the camera cannot point down</sub>
</p>

**DJI Mini 4K (about $299).** Its gimbal points straight down and the photos are sharp, with GPS in every file. It cannot fly waypoint missions or be controlled from a laptop, so I fly it by hand and move the photos over on the microSD card. The November field flight used this drone.

So one drone has the autonomy and the other has the camera. I also looked at the Parrot ANAFI (discontinued), the DJI Mini 4 Pro (waypoints, but phone-only) and the Holybro X500 (good, but costs more than building one).

## What's next

- Fly the sites again, higher and with more overlap, and keep flying the cover crop every two weeks to see the growth curve.
- Label my own overhead photos with `label_tool.py` and fine-tune on them. No public dataset has California native plants with health labels, so this would be the first.
- Re-test the tree dieback check when the apricot trees are in leaf.
- Teach the model a "no plants" class and a severity scale. Right now it only says how confident it is that something is healthy.
- Build a drone that does both jobs: an F450 frame with a Pixhawk flight controller and GPS, a Raspberry Pi, and a downward camera with a NoIR module for near-infrared. About $660 in parts. Missions would run from Python and can be tested in a simulator first.

## Running it

```bash
git clone https://github.com/Aarush-Sundararajan/leaf-guardian.git
cd leaf-guardian
py -m pip install numpy matplotlib rasterio opencv-python djitellopy
```

Run everything from the repo root, since data paths are relative.

| To do this | Run |
|:--|:--|
| Mock drone survey, no hardware | `py software/tello_control/waypoint_mission.py` |
| Tile and score a folder of `row.col.jpg` photos | `py software/ndvi_pipeline/stitch_grid.py data/drone_imagery/grid_test` |
| Build a GPS mosaic from DJI photos | `py software/ndvi_pipeline/mosaic_gps.py <photo folder> <output folder> --rows 4` |
| Satellite pipeline (needs Sentinel-2 band files) | `py software/ndvi_pipeline/run_combined.py` |
| Fly the Tello for real | `py software/tello_control/waypoint_mission.py --real` |

The neural network needs its own environment and a GPU. Setup is in the [ML notes](ml/README.md#setup).

```
leaf-guardian/
  data/        satellite outputs, drone photos, flight logs
  docs/        project proposal and images
  ml/          neural network: training, analysis tools, web app, tests
  software/
    ndvi_pipeline/    satellite scoring, stitching, GPS mosaics, rule-based health score
    tello_control/    Tello missions and hardware test scripts
```

---

Aarush Sundararajan, in partnership with CORE (California Orchard Restoration Experiment).
