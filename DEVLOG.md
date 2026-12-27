# Development Log

## June 9, 2026
- Created GitHub repo `leaf-guardian` with initial folder structure
- Installed djitellopy, opencv-python, numpy, matplotlib via `py -m pip`
- Sent CA LEAF outreach email requesting domain expertise on plant stress 
  indicators, species survival rates, and seasonal monitoring priorities
- Ordered Camrise Tello Boost Combo (drone + 3 batteries + charging hub)
- Added `.gitignore` for large raw data files
- FAA registration completed

## June 10, 2026
- Created Copernicus Data Space account
- Located Coyote Hills Regional Park (37.5579, -122.0656) as placeholder 
  CA LEAF site for pipeline development
- Downloaded first Sentinel-2 L2A scene (Aug 12, 2022)
- Built `sentinel_ndvi.py` - reads B04 (red) and B08 (NIR) bands, computes 
  NDVI, outputs color-coded PNG
- Generated first NDVI map: Mean NDVI = 0.123 for Coyote Hills, Aug 2022
- Resolved Python environment issue (Windows `py` launcher vs `python3`)
- Wrote initial README
- Raw `.jp2` files excluded from repo via `.gitignore` - only processed 
  outputs committed

## June 12, 2026
- Pivoted project scope: replaced satellite-based time-series approach 
  with drone-based RGB + NDVI cross-validation (per revised project outline)
- Built `rgb_health_grid()` in `rgb_health.py`:
  - Splits image into NxN grid
  - Excludes sky (blue hue) and shadow (low brightness) pixels before scoring
  - Computes green/brown ratio per cell, output 0-1
  - Zero-score cells rendered black on output map
- Built `ndvi_health_grid()` in `sentinel_ndvi.py`:
  - Splits NDVI array into NxN grid
  - Normalizes mean NDVI per cell (clipped 0-0.8) to 0-1 scale
  - Zero-score cells rendered black on output map
- Both classifiers now share a common 0-1 scale and grid format - 
  groundwork for combined RGB+NDVI map
- Tested grid sizes 4x4, 6x6, and 10x10 on Coyote Hills NDVI data
- Established NDVI interpretation reference table (water/bare/stressed/
  healthy/dense vegetation ranges) for classifier thresholds

## June 15, 2026
- Built `combine_maps.py`:
  - `combine_health_maps()` averages RGB and NDVI grid scores into a 
    combined health map
  - Computes discrepancy map (absolute difference between RGB and NDVI 
    scores per cell)
- Initial combine test (RGB from test plant photo + NDVI from full 
  Sentinel-2 tile) showed near-total discrepancy - confirmed this was due 
  to comparing unrelated locations, not a code issue
- Built `sentinel_rgb.py` - generates true-color image from B02/B03/B04 
  bands of the same Sentinel-2 scene used for NDVI
- Added cropping step (rasterio windowed read) to align RGB and NDVI to 
  the same ~2km area for direct comparison
- Re-centered crop coordinates to 37.5555, -122.0780 to better target 
  Coyote Hills park area (grassland/wetland) instead of adjacent 
  residential/industrial zone
- Ran full aligned pipeline (true color, NDVI, combined map, discrepancy) 
  on properly cropped Coyote Hills data - first meaningful same-location 
  RGB vs NDVI comparison
- **MAJOR INSSUE:** Highest discrepancy region corresponds to a dark green 
  water channel - RGB misclassifies it as healthy vegetation (green hue), 
  while NDVI correctly identifies it as non-vegetation (water). 
  Demonstrates a concrete case where NIR-based classification outperforms 
  visible-color classification - candidate finding for methodology writeup

 ## June 16, 2026

Spent today fixing yesterday's water problem and cleaning up the project structure.

The fix for the green water misclassification was simpler than expected - added a saturation check (s > 80) to the green mask in rgb_health.py. Turns out water and algae-tinted surfaces share the same hue range as healthy leaves (35-85), but they're washed out compared to actual foliage. The saturation filter catches that difference and it worked without breaking detection on real plants.

Also reorganized the data folder since things were getting messy - split sentinel_data into color_images, grid_analyses, and combined_maps subfolders instead of everything dumped in one place. Pulled the cropping logic that was duplicated between sentinel_ndvi.py and sentinel_rgb.py into one shared function (sentinel_utils.py) so both scripts crop the exact same area every time - no more wondering if NDVI and RGB are actually looking at the same patch of ground.

Re-centered the crop again (37.552707N, 122.092559W) but it's still picking up some bay water - mean NDVI came out to 0.122. Decided not to keep chasing a "clean" crop with zero water, since CA LEAF sites near wetlands probably look like this too. Better to deal with it honestly than pretend it away.

The actual useful output today was figuring out what the discrepancy map is telling us. Wrote it down as a simple rule of thumb:
- High NDVI but low RGB = dry grass (the NIR signal sticks around even after it stops looking green)
- High RGB but low NDVI = probably still some misclassification, or small shrubs not filling a whole satellite cell
- Both high = real healthy vegetation
- Both low = bare ground, pavement, or water

That gives the discrepancy layer an actual explanation instead of just being "two numbers that don't match."

Also wrote the Tello mission script today even without the drone in hand. It flies a basic 4-point square and logs battery levels to a JSON file. Since the drone doesn't arrive until the 26th, built a fake MockTello class that pretends to connect, take off, fly, and land so I could test the whole script logic now. When the real drone shows up it should just be a one-flag change (--real) to switch from mock to live.

## June 18 - July 1, 2026
- Tello arrived. Hover, single-axis moves and a 60 cm square all work from Python
- Flips fail under about 50% battery, and the drone needs a power cycle between sessions or it refuses commands
- First frames from the video stream are black, so the capture script now waits and throws away early frames
- Every capture has a strong blue cast. Tried three white balance fixes, none fully solves it
- The downward camera can't be read on the standard Tello. Wrote `vertical_grid_mission.py` to fly a grid against a wall with the forward camera instead
- First full autonomous 3x3 grid flight with photos, stitched and scored afterwards
- Added VARI, yellow detection, four tiers and a text report to `rgb_health.py`

## July - October 2026
- Bought a DJI Mini 4K for the camera (gimbal points straight down). Found out it can't fly waypoint missions or be controlled from a laptop, so it is manual only
- Coaching sessions pushed me to pin down who this is for and what the alternatives cost. Rewrote the problem statement around small restoration nonprofits
- Fall was mostly marching band and robotics, so not much building

## November 3, 2026
- Went through public plant image datasets and wrote up the useful ones in `ml/DATASETS.md`
- Trained the first neural network (v1) on 11 datasets, 30,521 photos: 96.9% on held-out test photos
- v1 scored 61% on California native plants, basically guessing. Pulled 10,508 native plant photos from iNaturalist and trained v2: 90% on natives
- Switched from scoring a fixed grid to outlining plants and problem areas (`analyze_areas.py`)
- Built a small web app so I can drop in a photo and see the analysis

## November 7, 2026
- Talked with people at CA LEAF. Two things they want: spotting Eutypa dieback in their apricot trees, and knowing when to terminate cover crops
- Wrote `analyze_orchard.py` (per-tree dieback pattern) and `cover_crop.py` (green cover, flowering, drying)
- The orchard tool got 16 of 16 on a mock orchard I made. That is an easy test and I know it
- Found that dry soil was being counted as plants everywhere. Fixed the color rule

## November 28, 2026
- First real flight with the Mini 4K: 24 photos over the tree area, 28 over the cover crop field, flown by hand in a zigzag
- Wrote `mosaic_gps.py` to place photos by the GPS, heading and altitude in each file
- Cover crop field: about 7% green cover, no flowering, still establishing. Good baseline
- Tree dieback tool failed completely. Trees were losing their leaves, shadows were long, soil got read as dead canopy
- Flew too low (6 to 10 m) with almost no overlap, so the mosaics have gaps. Next time about 20 m and 70% overlap

## November 29-30, 2026
- The field flight showed the model needs overhead training data. Added 11,396 overhead tree crowns and six tree and shrub leaf datasets
- Trained v3 on 71,611 photos. The laptop went to sleep twice mid-run, so the saved model is from epoch 6 of 10
- v3 vs v2 on the same test photos: overhead tree crowns 99.7% vs 38.6%, natives the same at 90%, overall 96.7% vs 74.6%

## December 26, 2026
- Reran v3 training for the full schedule with the laptop kept awake. Test accuracy 97.0% vs 96.7% for the cut-off run, natives 89.2% vs 90.0%. No real difference, so the cut-off checkpoint stays as the default
