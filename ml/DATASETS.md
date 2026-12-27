# Plant health image datasets

This is the list of public image datasets I went through while looking for training data: 242 in total, checked in November 2026. 19 of them are in the current model.

The "fit" column is my own rating:

- High: real field photos with healthy and stressed labels, or drone images of vegetation health
- Medium: the right kind of labels, but a narrow crop, plain backgrounds, or the wrong scale
- Low: useful background (species ID, land cover, methods) but no health labels

What I looked for, in order:

1. Field photos over lab photos. Models trained on leaves shot against plain backgrounds do badly outdoors.
2. Abiotic stress. Restoration plantings mostly die from drought, heat and poor nutrition, not crop diseases, so wilting and deficiency datasets matter most and are the hardest to find.
3. Overhead scale. A drone sees whole plants and patches of canopy, not single leaves.
4. California natives. No public dataset has California restoration species with health labels. See the last section.

## 1. Used to train the model

These are merged into one healthy vs. stressed training set. Rows marked v2 or v3 were added in that version; the rest have been in since v1. Details are in the [ML notes](README.md).

| Fit | Dataset | What's in it | Label mapping used |
|:--|:--|:--|:--|
| High | [Soybean leaf wilt](https://huggingface.co/datasets/Project-AgML/soybean_leaf_wilt_classification_2) | 1,892 field photos, NC, wilt severity 0 to 5 | 0 to healthy; 2 to 5 to stressed; 1 dropped as ambiguous |
| High | [Maize nitrogen deficiency](https://huggingface.co/datasets/Project-AgML/maize_nitrogen_deficiency_classification) | 1,200 leaves at 0 / 75 / 136 kg N/ha | 136 to healthy; 0 to stressed; 75 dropped |
| High | [CoLeaf-DB coffee nutrients](https://huggingface.co/datasets/Project-AgML/CoLeaf_nutritional_deficiency_classification) | 902 leaves, 8 nutrient deficiencies + healthy | healthy to healthy; all deficiencies to stressed |
| High | [Banana leaf nutrients](https://huggingface.co/datasets/Project-AgML/banana_leaf_nutrient_classification) (raw split) | 5,348 leaves, 8 deficiencies + healthy | same as above |
| High | [MH-SoyaHealthVision UAV](https://huggingface.co/datasets/Project-AgML/MH_SoyaHealthVision_disease_classification_uav) | 2,842 drone images of soybean canopy | Healthy to healthy; rest to stressed |
| High | [MH-SoyaHealthVision leaf](https://huggingface.co/datasets/Project-AgML/MH_SoyaHealthVision_disease_classification_leaf) | 2,782 field leaf photos | same |
| High | [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | 2,598 in-the-wild images, 13 species, 27 classes | "... leaf" to healthy; diseases to stressed |
| High | [SoyNet leaf health](https://huggingface.co/datasets/Project-AgML/SoyNet_leaf_health_classification) | 3,655 field images, Healthy / Disease | direct |
| High | [Grapevine leaf disease (Portugal)](https://huggingface.co/datasets/Project-AgML/grapevine_leaf_disease_portugal) | 5,267 vineyard leaf photos | Healthy to healthy; rest to stressed |
| Medium | [Bean disease (Uganda)](https://huggingface.co/datasets/Project-AgML/bean_disease_uganda) | 1,295 field photos, healthy / leaf spot / rust | healthy to healthy; rest to stressed |
| High | [iNaturalist California natives](https://www.inaturalist.org/) (via [API](https://api.inaturalist.org/v1/docs/)) | 10,508 research-grade photos, 798 CA native species, "Leaves" annotation | Green Leaves to healthy; No Live Leaves to stressed (v2) |
| Medium | [Three-plant leaf disease](https://huggingface.co/datasets/Project-AgML/three_plant_leaf_disease_classification) (raw split) | 3,941 smartphone photos, 3 tree species | Healthy_Leaf to healthy; diseases to stressed; "Citrus" dropped |
| High | [Larch casebearer tree crowns](https://huggingface.co/datasets/Project-AgML/larch_casebearer_uav_detection) | 11,396 overhead drone crops of single tree crowns | healthy to healthy; high damage to stressed; light damage dropped (v3) |
| Medium | [Bay leaf disease](https://huggingface.co/datasets/Project-AgML/bay_leaf_disease_classification) | 5,696 leaf photos: healthy, diseased, dry | Healthy to healthy; rest to stressed (v3) |
| Medium | [Mango leaf (MangoLeafBD)](https://huggingface.co/datasets/Project-AgML/MangoLeafBD_disease_classification) | 4,000 leaves, 7 problems including die back | Healthy to healthy; rest to stressed (v3) |
| Medium | [Date palm leaf](https://huggingface.co/datasets/Project-AgML/date_palm_leaf_disease_classification) | 3,089 field photos, diseases plus Mg, Mn and K deficiency | Healthy sample to healthy; rest to stressed (v3) |
| Medium | [Grape leaf disease](https://huggingface.co/datasets/Project-AgML/grape_leaf_disease_classification) | 2,726 leaf photos | Healthy Leaves to healthy; rest to stressed (v3) |
| Medium | [Fig leaf](https://huggingface.co/datasets/Project-AgML/fig_leaf_ficus_worm_classification) | 2,321 field photos of fig foliage | healthy to healthy; infected to stressed (v3) |
| Medium | [Lemon leaf disease](https://huggingface.co/datasets/Project-AgML/lemon_leaf_disease_classification) (raw split) | 1,354 leaves, includes deficiency and dry leaf | Healthy Leaf to healthy; rest to stressed (v3) |

## 2. Other datasets worth knowing

| Fit | Dataset | Scale | What's in it | Notes |
|:--|:--|:--|:--|:--|
| High | [OLID I](https://zenodo.org/record/8105154) | Close-range | 4,749 field images, 57 classes, biotic and abiotic stress, multi-label | CC BY 4.0. Best abiotic-stress set; next to add |
| High | [PlantSeg](https://arxiv.org/abs/2409.04038), [test split on HF](https://huggingface.co/datasets/Voxel51/PlantSeg-Test) | Close-range | 11,458 in-the-wild images with disease segmentation masks, 115 diseases, 34 plants | Masks match grid-cell scoring |
| High | [PlantWild](https://huggingface.co/datasets/Voxel51/PlantWild) | Close-range | ~30,000 in-the-wild images, image + text labels | Largest in-the-wild classification set |
| High | [deadtrees.earth](https://deadtrees.earth/), [paper](https://www.biorxiv.org/content/10.1101/2024.10.18.619094) | Drone / aerial | 2,000+ cm-resolution orthophotos, 58,000 ha of live/dead tree labels | Best match for "dead vs. alive from the air" |
| High | [DTE-aerial](https://arxiv.org/abs/2605.19605) | Aerial | 385K patches (2.5 to 20 cm), tree cover + mortality segmentation | 2026 preprint, CC BY 4.0 |
| High | [Forest Damages: Larch Casebearer](https://lila.science/datasets/forest-damages-larch-casebearer/), [HF](https://huggingface.co/datasets/Voxel51/Larch_Tree_Damage) | Drone | 1,543 drone images, trees labeled by damage severity | CDLA-Permissive |
| High | [Detka et al. 2023, CA coastal shrubs](https://www.mdpi.com/2504-446X/7/7/421) | Drone | Drone deep learning in chaparral, coastal sage scrub, oak woodland | Methodology to copy; email authors for data |
| Medium | [PDD271](https://github.com/liuxindazz/PDD271) | Close-range | 220,592 images, 271 disease classes | Huge; check access terms |
| Medium | [DND-SB sugar beet nutrients](https://pmc.ncbi.nlm.nih.gov/articles/PMC7589690/) | Close-range / plot | 5,648 field images, N/P/K deficiency | From a long-term fertilizer trial |
| Medium | [CoLeaf-DB (original)](https://data.mendeley.com/datasets/brfgw46wzb) | Close-range | 1,006 coffee leaves by nutrient deficiency | Original release of the AgML copy |
| Medium | [WeedsGalore](https://github.com/GFZ/weedsgalore) | Drone | Multispectral UAV (RGB + red-edge + NIR), maize + weeds | Shows value of NIR bands |
| Medium | [BAWSeg](https://ieee-dataport.org/documents/multispectral-remote-sensing-weed-detection-west-australian-agricultural-lands) | Drone | Multispectral UAV orthomosaics, crop/weed polygons | Multi-year |
| Medium | [OAM-TCD tree cover](https://huggingface.co/datasets/restor/tcd), [code](https://github.com/Restor-Foundation/tcd) | Drone / aerial | 5,000+ tiles, 10 cm, tree crown segmentation | Vegetation masks for aerial images |
| Medium | [NeonTreeEvaluation](https://github.com/weecology/NeonTreeEvaluation) | Aerial | Tree crown benchmark, RGB + hyperspectral + LiDAR | US NEON sites |
| Medium | [ReforesTree](https://github.com/gyrrei/ReforesTree) | Drone | Drone imagery of tropical agroforestry plots, tree labels | Restoration context |
| Medium | [Agriculture-Vision](https://github.com/SHI-Labs/Agriculture-Vision) | Aerial | Large aerial farmland dataset with field-anomaly labels (e.g. nutrient deficiency, drydown, storm damage, weed clusters) | RGB + NIR |
| Medium | [TreeFinder](https://neurips.cc/virtual/2025/poster/121794) | Aerial (NAIP 60 cm) | US-scale individual tree mortality benchmark | Same imagery as the NAIP plan |
| Medium | [DeepWeeds](https://github.com/AlexOlsen/DeepWeeds) | Ground | 17,509 rangeland images, 8 weed species + negatives | Native-rangeland setting |
| Medium | [Maize drought (Goyal et al.)](https://arxiv.org/abs/2404.10073) | Close-range | RGB maize images for early drought detection | Check data availability |
| Medium | [Potato UAV drought (Patra & Sahoo)](https://arxiv.org/abs/2407.21666) | Drone | UAV imagery of drought-stressed potato | Check data availability |
| Low | [Nature Multi-View (NMV)](https://huggingface.co/datasets/andyvhuynh/NatureMultiView) | Ground + NAIP | 3M+ image pairs, 6,000+ California native/introduced species | Best CA species source |
| Low | [iNaturalist competitions](https://github.com/visipedia/inat_comp), [API](https://api.inaturalist.org/v1/docs/) | Ground | Millions of research-grade observations | Query CA natives directly |
| Low | [Pl@ntNet-300K](https://zenodo.org/records/5645731), [code](https://github.com/plantnet/PlantNet-300K) | Ground | 306K images, 1,081 species | Species ID pretraining |
| Low | [California pollination embeddings](https://huggingface.co/datasets/deepearth/california-flourishing-pollination) | Ground | Embeddings for CA iNaturalist observations | Embeddings, not raw photos |
| Low | [IP102](https://github.com/xpwu95/IP102) | Close-range | 75,000 images, 102 insect pests | Pest damage context |
| Low | [EuroSAT](https://github.com/phelber/EuroSAT), [HF](https://huggingface.co/datasets/blanchon/EuroSAT_RGB) | Satellite (Sentinel-2) | 27,000 land-cover patches | Matches the Sentinel-2 pipeline |
| Low | [BigEarthNet](https://bigearth.net/) | Satellite (Sentinel-2) | 590K multi-label Sentinel-2 patches | Satellite baseline |
| Low | [CWFID](https://github.com/cwfid/dataset) | Ground | Crop/weed field images with plant masks | Vegetation masking |
| Low | [Sugar Beets 2016 (Bonn)](https://www.ipb.uni-bonn.de/data/sugarbeets2016/) | Ground robot | RGB + NIR field images, crop/weed labels | Includes NIR channel |
| Low | [PPDRD survey list](https://github.com/xml94/PPDRD) |, | Curated index of plant disease datasets | For finding more |


## 3. AgML catalog

[AgML](https://project-agml.github.io/) is a curated library of agricultural datasets, all reformatted to a standard layout on Hugging Face so they load with one line. The tables below list the AgML datasets relevant to plant health. Fruit grading, insects, roots, point clouds, and similar off-topic sets are left out.

```python
from datasets import load_dataset
ds = load_dataset("Project-AgML/soybean_leaf_wilt_classification_2")
```


### Abiotic stress: nutrient deficiency, wilting, nitrogen

| # | Dataset | Task | Images | License |
|--:|:--|:--|:--|:--|
| 1 | [lettuce stress thermal](https://huggingface.co/datasets/Project-AgML/lettuce_stress_thermal) | other | <1K | cc-by-4.0 |
| 2 | [pine wilt segmentation](https://huggingface.co/datasets/Project-AgML/pine_wilt_segmentation) | image-segmentation | 1K to 10K | cc-by-4.0 |
| 3 | [sorghum uav nitrogen regression](https://huggingface.co/datasets/Project-AgML/sorghum_uav_nitrogen_regression) | other | <1K | cc-by-4.0 |

### Aerial / UAV vegetation, tree health, and land cover

| # | Dataset | Task | Images | License |
|--:|:--|:--|:--|:--|
| 4 | [AppleTreeDataset intertwined segmentation](https://huggingface.co/datasets/Project-AgML/AppleTreeDataset_intertwined_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 5 | [bean synthetic earlygrowth aerial](https://huggingface.co/datasets/Project-AgML/bean_synthetic_earlygrowth_aerial) | image-segmentation | 1K to 10K | mit |
| 6 | [cocoa agroforestry multispectral](https://huggingface.co/datasets/Project-AgML/cocoa_agroforestry_multispectral) | image-classification | 1K to 10K | cc-by-4.0 |
| 7 | [coconut tree disease classification](https://huggingface.co/datasets/Project-AgML/coconut_tree_disease_classification) |, | 1K to 10K | see card |
| 8 | [coffee rust multispec classification](https://huggingface.co/datasets/Project-AgML/coffee_rust_multispec_classification) | image-classification | 1K to 10K | cc0-1.0 |
| 9 | [gran canaria vegetation segmentation](https://huggingface.co/datasets/Project-AgML/gran_canaria_vegetation_segmentation) |, | <1K | see card |
| 10 | [ImageWeeds aerial weed detection](https://huggingface.co/datasets/Project-AgML/ImageWeeds_aerial_weed_detection) | object-detection | <1K | cc-by-4.0 |
| 11 | [InterDuPa UAV](https://huggingface.co/datasets/Project-AgML/InterDuPa_UAV) |, | <1K | cc-by-4.0 |
| 12 | [InterDuPa UAV durian](https://huggingface.co/datasets/Project-AgML/InterDuPa_UAV_durian) |, | 1K to 10K | cc-by-4.0 |
| 13 | [InterDuPa UAV papaya](https://huggingface.co/datasets/Project-AgML/InterDuPa_UAV_papaya) |, | 1K to 10K | cc-by-4.0 |
| 14 | [lautx tree segmentation](https://huggingface.co/datasets/Project-AgML/lautx_tree_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 15 | [niwo tree crown detection](https://huggingface.co/datasets/Project-AgML/niwo_tree_crown_detection) | object-detection | <1K | cc-by-4.0 |
| 16 | [olive tree crown detection](https://huggingface.co/datasets/Project-AgML/olive_tree_crown_detection) | object-detection | 1K to 10K | cc-by-4.0 |
| 17 | [rural LUCC segmentation](https://huggingface.co/datasets/Project-AgML/rural_LUCC_segmentation) | image-segmentation | 1K to 10K | apache-2.0 |
| 18 | [sentinel SAR NDVI](https://huggingface.co/datasets/Project-AgML/sentinel_SAR_NDVI) |, | 1K to 10K | cc-by-4.0 |
| 19 | [Sesame Aerial weed segmentation](https://huggingface.co/datasets/Project-AgML/Sesame_Aerial_weed_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 20 | [soybean weed uav brazil](https://huggingface.co/datasets/Project-AgML/soybean_weed_uav_brazil) | image-classification | 10K to 100K | cc-by-nc-3.0 |
| 21 | [subalpine forest segmentation](https://huggingface.co/datasets/Project-AgML/subalpine_forest_segmentation) | image-segmentation | 10K to 100K | cc-by-4.0 |
| 22 | [tree crown segmentation](https://huggingface.co/datasets/Project-AgML/tree_crown_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 23 | [tree species classification CZU exact cropped](https://huggingface.co/datasets/Project-AgML/tree_species_classification_CZU_exact_cropped) | image-classification | <1K | cc-by-4.0 |
| 24 | [tree species classification CZU normal cropped](https://huggingface.co/datasets/Project-AgML/tree_species_classification_CZU_normal_cropped) | image-classification | <1K | cc-by-4.0 |
| 25 | [tree species classification slovak exact cropped](https://huggingface.co/datasets/Project-AgML/tree_species_classification_slovak_exact_cropped) | image-classification | <1K | cc-by-4.0 |
| 26 | [tree species classification slovak exact cropped extended](https://huggingface.co/datasets/Project-AgML/tree_species_classification_slovak_exact_cropped_extended) | image-classification | 1K to 10K | cc-by-4.0 |
| 27 | [tree species classification slovak normal cropped](https://huggingface.co/datasets/Project-AgML/tree_species_classification_slovak_normal_cropped) | image-classification | 1K to 10K | cc-by-4.0 |
| 28 | [tropical dry forest multispectral](https://huggingface.co/datasets/Project-AgML/tropical_dry_forest_multispectral) |, | <1K | cc-by-4.0 |
| 29 | [tropical forest classification](https://huggingface.co/datasets/Project-AgML/tropical_forest_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 30 | [UAV SaSeg spartina segmentation](https://huggingface.co/datasets/Project-AgML/UAV_SaSeg_spartina_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 31 | [UAV weed plant detection](https://huggingface.co/datasets/Project-AgML/UAV_weed_plant_detection) | object-detection | 1K to 10K | cc-by-4.0 |
| 32 | [wetveg2mm riparian vegetation classification](https://huggingface.co/datasets/Project-AgML/wetveg2mm_riparian_vegetation_classification) | image-segmentation | 1K to 10K | cc-by-4.0 |
| 33 | [wheat mosaic classification multispectral](https://huggingface.co/datasets/Project-AgML/wheat_mosaic_classification_multispectral) | image-classification | <1K | cc-by-4.0 |
| 34 | [woody plant encroachment uav segmentation](https://huggingface.co/datasets/Project-AgML/woody_plant_encroachment_uav_segmentation) | image-segmentation | 1K to 10K | cc-by-4.0 |

### Weed and vegetation segmentation (useful for vegetation masks)

| # | Dataset | Task | Images | License |
|--:|:--|:--|:--|:--|
| 35 | [barley disease segmentation](https://huggingface.co/datasets/Project-AgML/barley_disease_segmentation) | image-segmentation | 1K to 10K | cc-by-4.0 |
| 36 | [cabbage instance segmentation](https://huggingface.co/datasets/Project-AgML/cabbage_instance_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 37 | [carrot weed segmentation](https://huggingface.co/datasets/Project-AgML/carrot_weed_segmentation) | image-segmentation | <1K | cc-by-nc-sa-4.0 |
| 38 | [carrot weeds germany](https://huggingface.co/datasets/Project-AgML/carrot_weeds_germany) | image-segmentation | <1K | see card |
| 39 | [CoFly-Weed-DB weed segmentation](https://huggingface.co/datasets/Project-AgML/CoFly-Weed-DB_weed_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 40 | [crop weed detection latvia](https://huggingface.co/datasets/Project-AgML/crop_weed_detection_latvia) | object-detection | 1K to 10K | cc-by-4.0 |
| 41 | [crop weeds greece](https://huggingface.co/datasets/Project-AgML/crop_weeds_greece) | image-classification | <1K | mit |
| 42 | [cross season weed detection](https://huggingface.co/datasets/Project-AgML/cross_season_weed_detection) | object-detection | 1K to 10K | cc-by-nc-4.0 |
| 43 | [CWF788 weed segmentation](https://huggingface.co/datasets/Project-AgML/CWF788_weed_segmentation) | image-segmentation | <1K | mit |
| 44 | [DeepWeeds classification](https://huggingface.co/datasets/Project-AgML/DeepWeeds_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 45 | [early-crop-weed classification](https://huggingface.co/datasets/Project-AgML/early-crop-weed_classification) | image-classification | <1K | mit |
| 46 | [grassfield weed classification](https://huggingface.co/datasets/Project-AgML/grassfield_weed_classification) | image-classification | 1K to 10K | mit |
| 47 | [greenhouse crop weed classification](https://huggingface.co/datasets/Project-AgML/greenhouse_crop_weed_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 48 | [greenhouse crop weed detection](https://huggingface.co/datasets/Project-AgML/greenhouse_crop_weed_detection) | object-detection | <1K | cc-by-4.0 |
| 49 | [greenhouse leafy segmentation](https://huggingface.co/datasets/Project-AgML/greenhouse_leafy_segmentation) | image-segmentation | 1K to 10K | cc-by-4.0 |
| 50 | [horseradish weed detection](https://huggingface.co/datasets/Project-AgML/horseradish_weed_detection) | object-detection | 1K to 10K | cc-by-4.0 |
| 51 | [image safari crop weed segmentation](https://huggingface.co/datasets/Project-AgML/image_safari_crop_weed_segmentation) | object-detection | 1K to 10K | cc-by-sa-4.0 |
| 52 | [ImageWeeds weed detection](https://huggingface.co/datasets/Project-AgML/ImageWeeds_weed_detection) | object-detection | 1K to 10K | cc-by-4.0 |
| 53 | [LSID bean segmentation](https://huggingface.co/datasets/Project-AgML/LSID_bean_segmentation) | image-segmentation | 1K to 10K | cc-by-4.0 |
| 54 | [maize tomato weed classification](https://huggingface.co/datasets/Project-AgML/maize_tomato_weed_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 55 | [maize weed detection](https://huggingface.co/datasets/Project-AgML/maize_weed_detection) | object-detection | <1K | cc-by-4.0 |
| 56 | [merlot mildew segmentation](https://huggingface.co/datasets/Project-AgML/merlot_mildew_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 57 | [MH Weed16 weed detection](https://huggingface.co/datasets/Project-AgML/MH_Weed16_weed_detection) | object-detection | 1K to 10K | cc-by-4.0 |
| 58 | [OccPepSeg YOLO occluded segmentation](https://huggingface.co/datasets/Project-AgML/OccPepSeg_YOLO_occluded_segmentation) | image-segmentation | 1K to 10K | cc-by-4.0 |
| 59 | [onion weed segmentation](https://huggingface.co/datasets/Project-AgML/onion_weed_segmentation) | image-segmentation | <1K | cc-by-nc-sa-4.0 |
| 60 | [paddy weed target detection](https://huggingface.co/datasets/Project-AgML/paddy_weed_target_detection) | object-detection | <1K | cc-by-4.0 |
| 61 | [pdsnet field plant disease segmentation](https://huggingface.co/datasets/Project-AgML/pdsnet_field_plant_disease_segmentation) | image-segmentation | <1K | cc-by-nc-4.0 |
| 62 | [rangeland weeds australia](https://huggingface.co/datasets/Project-AgML/rangeland_weeds_australia) | image-classification | 10K to 100K | cc-by-sa-4.0 |
| 63 | [rice field weed classification](https://huggingface.co/datasets/Project-AgML/rice_field_weed_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 64 | [rice seedling segmentation](https://huggingface.co/datasets/Project-AgML/rice_seedling_segmentation) | image-segmentation | <1K | see card |
| 65 | [salma leaf segmentation](https://huggingface.co/datasets/Project-AgML/salma_leaf_segmentation) | image-segmentation | 1K to 10K | cc-by-4.0 |
| 66 | [sesame crop weed detection](https://huggingface.co/datasets/Project-AgML/sesame_crop_weed_detection) | object-detection | 1K to 10K | cc0-1.0 |
| 67 | [sorghum weed classification](https://huggingface.co/datasets/Project-AgML/sorghum_weed_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 68 | [sorghum weed segmentation](https://huggingface.co/datasets/Project-AgML/sorghum_weed_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 69 | [sugar beet weed detection](https://huggingface.co/datasets/Project-AgML/sugar_beet_weed_detection) | object-detection | 10K to 100K | cc-by-4.0 |
| 70 | [sugarbeet weed segmentation](https://huggingface.co/datasets/Project-AgML/sugarbeet_weed_segmentation) | image-segmentation | <1K | gpl-3.0 |
| 71 | [three season weed detection](https://huggingface.co/datasets/Project-AgML/three_season_weed_detection) | object-detection | 1K to 10K | cc-by-4.0 |
| 72 | [USU-Corn-WeedDB detection](https://huggingface.co/datasets/Project-AgML/USU-Corn-WeedDB_detection) | object-detection | <1K | cc-by-4.0 |
| 73 | [vegann mulitcrop presence segmentation](https://huggingface.co/datasets/Project-AgML/vegann_mulitcrop_presence_segmentation) | image-segmentation | 1K to 10K | cc-by-sa-4.0 |
| 74 | [vineyard grape segmentation](https://huggingface.co/datasets/Project-AgML/vineyard_grape_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 75 | [WE3DS weed segmentation](https://huggingface.co/datasets/Project-AgML/WE3DS_weed_segmentation) | image-segmentation | 1K to 10K | cc-by-4.0 |
| 76 | [weed crop detection](https://huggingface.co/datasets/Project-AgML/weed_crop_detection) | object-detection | 1K to 10K | cc-by-4.0 |
| 77 | [weed segmentation france](https://huggingface.co/datasets/Project-AgML/weed_segmentation_france) | image-segmentation | <1K | cc-by-4.0 |
| 78 | [WeedsGalore maize segmentation](https://huggingface.co/datasets/Project-AgML/WeedsGalore_maize_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 79 | [weedy rice segmentation](https://huggingface.co/datasets/Project-AgML/weedy_rice_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 80 | [ws dino weed segmentation](https://huggingface.co/datasets/Project-AgML/ws_dino_weed_segmentation) | image-segmentation | <1K | cc-by-4.0 |

### Crop leaf disease and damage (field and lab)

| # | Dataset | Task | Images | License |
|--:|:--|:--|:--|:--|
| 81 | [agarwood leaf disease classification](https://huggingface.co/datasets/Project-AgML/agarwood_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 82 | [AgriVision4 disease classification](https://huggingface.co/datasets/Project-AgML/AgriVision4_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 83 | [apple leaf disease classification](https://huggingface.co/datasets/Project-AgML/apple_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 84 | [appleleaf9 disease classification](https://huggingface.co/datasets/Project-AgML/appleleaf9_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 85 | [arabica coffee leaf disease classification](https://huggingface.co/datasets/Project-AgML/arabica_coffee_leaf_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 86 | [ash gourd disease classification](https://huggingface.co/datasets/Project-AgML/ash_gourd_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 87 | [banana disease classification tanzania](https://huggingface.co/datasets/Project-AgML/banana_disease_classification_tanzania) | image-classification | 10K to 100K | cc0-1.0 |
| 88 | [banana leaf disease classification](https://huggingface.co/datasets/Project-AgML/banana_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 89 | [BananaLSD leaf disease classification](https://huggingface.co/datasets/Project-AgML/BananaLSD_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 90 | [bean cowpea leaf disease classification](https://huggingface.co/datasets/Project-AgML/bean_cowpea_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 91 | [bean disease classification tanzania](https://huggingface.co/datasets/Project-AgML/bean_disease_classification_tanzania) | image-classification | 10K to 100K | cc-by-4.0 |
| 92 | [bean disease classification uganda](https://huggingface.co/datasets/Project-AgML/bean_disease_classification_uganda) | image-classification | 1K to 10K | cc0-1.0 |
| 93 | [betel leaf disease classification](https://huggingface.co/datasets/Project-AgML/betel_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 94 | [betel leaf disease classification 2](https://huggingface.co/datasets/Project-AgML/betel_leaf_disease_classification_2) | image-classification | 10K to 100K | cc-by-4.0 |
| 95 | [BGM YOLO plant disease classification](https://huggingface.co/datasets/Project-AgML/BGM_YOLO_plant_disease_classification) | object-detection | 1K to 10K | cc-by-4.0 |
| 96 | [black gram disease classification](https://huggingface.co/datasets/Project-AgML/black_gram_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 97 | [blackgram plant leaf disease classification](https://huggingface.co/datasets/Project-AgML/blackgram_plant_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 98 | [BPLD leaf disease classification](https://huggingface.co/datasets/Project-AgML/BPLD_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 99 | [chili leaf curl detection](https://huggingface.co/datasets/Project-AgML/chili_leaf_curl_detection) | object-detection | 1K to 10K | apache-2.0 |
| 100 | [chitrak leaf disease classification](https://huggingface.co/datasets/Project-AgML/chitrak_leaf_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 101 | [citrus fruit leaf disease classification](https://huggingface.co/datasets/Project-AgML/citrus_fruit_leaf_disease_classification) | image-classification | <1K | cc-by-4.0 |
| 102 | [citrusuat disease classification](https://huggingface.co/datasets/Project-AgML/citrusuat_disease_classification) | image-classification | <1K | cc-by-4.0 |
| 103 | [COLD chili leaf disease classification](https://huggingface.co/datasets/Project-AgML/COLD_chili_leaf_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 104 | [COLD onion leaf disease classification](https://huggingface.co/datasets/Project-AgML/COLD_onion_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 105 | [corn leaf disease classification](https://huggingface.co/datasets/Project-AgML/corn_leaf_disease_classification) | image-classification | <1K | cc-by-4.0 |
| 106 | [corn maize leaf disease](https://huggingface.co/datasets/Project-AgML/corn_maize_leaf_disease) |, | 1K to 10K | see card |
| 107 | [crop pest disease classification](https://huggingface.co/datasets/Project-AgML/crop_pest_disease_classification) | image-classification | 100K to 1M | cc-by-4.0 |
| 108 | [CS-D tea leaf disease classification](https://huggingface.co/datasets/Project-AgML/CS-D_tea_leaf_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 109 | [cucumber disease classification](https://huggingface.co/datasets/Project-AgML/cucumber_disease_classification) |, | 1K to 10K | see card |
| 110 | [date palm leaf disease classification iraq](https://huggingface.co/datasets/Project-AgML/date_palm_leaf_disease_classification_iraq) | image-classification | 1K to 10K | cc-by-4.0 |
| 111 | [Dhan-Shomadhan rice leaf disease classification](https://huggingface.co/datasets/Project-AgML/Dhan-Shomadhan_rice_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 112 | [durian disease classification](https://huggingface.co/datasets/Project-AgML/durian_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 113 | [durian disease classification vietnam](https://huggingface.co/datasets/Project-AgML/durian_disease_classification_vietnam) | image-classification | 1K to 10K | cc-by-4.0 |
| 114 | [eggplant disease classification](https://huggingface.co/datasets/Project-AgML/eggplant_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 115 | [eggplant leaf disease classification](https://huggingface.co/datasets/Project-AgML/eggplant_leaf_disease_classification) | image-classification | 10K to 100K | cc-by-nc-4.0 |
| 116 | [ERWIAM blight detection](https://huggingface.co/datasets/Project-AgML/ERWIAM_blight_detection) | object-detection | 1K to 10K | cc-by-4.0 |
| 117 | [grapevine disease classification](https://huggingface.co/datasets/Project-AgML/grapevine_disease_classification) | image-classification | <1K | cc-by-4.0 |
| 118 | [groundnut leaf disease classification](https://huggingface.co/datasets/Project-AgML/groundnut_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 119 | [groundnut leaf disease classification 2](https://huggingface.co/datasets/Project-AgML/groundnut_leaf_disease_classification_2) | image-classification | 1K to 10K | cc-by-4.0 |
| 120 | [guava disease classification](https://huggingface.co/datasets/Project-AgML/guava_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 121 | [guava disease classification bangladesh](https://huggingface.co/datasets/Project-AgML/guava_disease_classification_bangladesh) | image-classification | 1K to 10K | cc-by-4.0 |
| 122 | [guava disease pakistan](https://huggingface.co/datasets/Project-AgML/guava_disease_pakistan) | image-classification | <1K | see card |
| 123 | [gvlid grapevine leaf disease](https://huggingface.co/datasets/Project-AgML/gvlid_grapevine_leaf_disease) | image-classification | 1K to 10K | cc-by-4.0 |
| 124 | [Hibiscus Tea disease classification](https://huggingface.co/datasets/Project-AgML/Hibiscus_Tea_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 125 | [hog plum leaf disease classification](https://huggingface.co/datasets/Project-AgML/hog_plum_leaf_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 126 | [IDDMSLD spinach leaf disease classification](https://huggingface.co/datasets/Project-AgML/IDDMSLD_spinach_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 127 | [java plum leaf disease classification](https://huggingface.co/datasets/Project-AgML/java_plum_leaf_disease_classification) |, | 1K to 10K | see card |
| 128 | [jute disease classification](https://huggingface.co/datasets/Project-AgML/jute_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 129 | [LeafNet plant disease classification](https://huggingface.co/datasets/Project-AgML/LeafNet_plant_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 130 | [lemongrass disease classification](https://huggingface.co/datasets/Project-AgML/lemongrass_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 131 | [lentil disease classification](https://huggingface.co/datasets/Project-AgML/lentil_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 132 | [Luffa disease classification](https://huggingface.co/datasets/Project-AgML/Luffa_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 133 | [maize disease classification](https://huggingface.co/datasets/Project-AgML/maize_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 134 | [malabar spinach disease classification](https://huggingface.co/datasets/Project-AgML/malabar_spinach_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 135 | [mango disease detection rgb](https://huggingface.co/datasets/Project-AgML/mango_disease_detection_rgb) | object-detection | <1K | cc-by-4.0 |
| 136 | [mango leaf disease classification](https://huggingface.co/datasets/Project-AgML/mango_leaf_disease_classification) |, | 1K to 10K | see card |
| 137 | [mango pest original classification](https://huggingface.co/datasets/Project-AgML/mango_pest_original_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 138 | [MedLeafX disease classification](https://huggingface.co/datasets/Project-AgML/MedLeafX_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 139 | [MoringaLeafNet disease classification](https://huggingface.co/datasets/Project-AgML/MoringaLeafNet_disease_classification) | image-classification | 10K to 100K | cc-by-nc-4.0 |
| 140 | [OkraDiseaseNet disease classification](https://huggingface.co/datasets/Project-AgML/OkraDiseaseNet_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 141 | [orange leaf disease classification](https://huggingface.co/datasets/Project-AgML/orange_leaf_disease_classification) |, | 1K to 10K | see card |
| 142 | [orange leaf HLB classification](https://huggingface.co/datasets/Project-AgML/orange_leaf_HLB_classification) | image-classification | <1K | cc-by-4.0 |
| 143 | [paddy disease classification](https://huggingface.co/datasets/Project-AgML/paddy_disease_classification) |, | 10K to 100K | see card |
| 144 | [papaya leaf disease classification bangladesh](https://huggingface.co/datasets/Project-AgML/papaya_leaf_disease_classification_bangladesh) | image-classification | 1K to 10K | cc-by-4.0 |
| 145 | [papaya leaf disease classification bd](https://huggingface.co/datasets/Project-AgML/papaya_leaf_disease_classification_bd) | image-classification | 10K to 100K | apache-2.0 |
| 146 | [papaya leaf disease detection](https://huggingface.co/datasets/Project-AgML/papaya_leaf_disease_detection) | object-detection,image-classification | 1K to 10K | cc-by-4.0 |
| 147 | [PFSD Musa banana disease classification](https://huggingface.co/datasets/Project-AgML/PFSD_Musa_banana_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 148 | [plant leaf disease classification](https://huggingface.co/datasets/Project-AgML/plant_leaf_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 149 | [Plant leaf diseases dataset classification](https://huggingface.co/datasets/Project-AgML/Plant_leaf_diseases_dataset_classification) | image-classification | 100K to 1M | cc-by-4.0 |
| 150 | [plantcity leaf disease classification](https://huggingface.co/datasets/Project-AgML/plantcity_leaf_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 151 | [plum leaf disease classification](https://huggingface.co/datasets/Project-AgML/plum_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 152 | [plum leaf fruit disease classification](https://huggingface.co/datasets/Project-AgML/plum_leaf_fruit_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 153 | [pomegranate disease classification](https://huggingface.co/datasets/Project-AgML/pomegranate_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 154 | [potato disease classification](https://huggingface.co/datasets/Project-AgML/potato_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 155 | [potato leaf blight](https://huggingface.co/datasets/Project-AgML/potato_leaf_blight) | image-classification | 10K to 100K | cc-by-4.0 |
| 156 | [potato leaf blight classification](https://huggingface.co/datasets/Project-AgML/potato_leaf_blight_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 157 | [potato leaf disease classification](https://huggingface.co/datasets/Project-AgML/potato_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 158 | [PriBel betel leaf disease classification](https://huggingface.co/datasets/Project-AgML/PriBel_betel_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 159 | [radish leaf disease classification](https://huggingface.co/datasets/Project-AgML/radish_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 160 | [rice disease classification bangladesh](https://huggingface.co/datasets/Project-AgML/rice_disease_classification_bangladesh) | image-classification | 10K to 100K | cc-by-4.0 |
| 161 | [rice leaf bacterial fungal](https://huggingface.co/datasets/Project-AgML/rice_leaf_bacterial_fungal) | image-classification | 1K to 10K | cc-by-4.0 |
| 162 | [rice leaf disease classification](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification) | image-classification | 1K to 10K | see card |
| 163 | [rice leaf disease classification 2](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_2) | image-classification | 1K to 10K | cc-by-4.0 |
| 164 | [rice leaf disease classification bd](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_bd) | image-classification | <1K | cc-by-4.0 |
| 165 | [rice leaf disease classification india](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_india) | image-classification | 1K to 10K | cc-by-4.0 |
| 166 | [RoCoLe disease detection](https://huggingface.co/datasets/Project-AgML/RoCoLe_disease_detection) | object-detection,image-segmentation | 1K to 10K | cc-by-4.0 |
| 167 | [RoseLeafInsight disease classification](https://huggingface.co/datasets/Project-AgML/RoseLeafInsight_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 168 | [roseleafset disease classification](https://huggingface.co/datasets/Project-AgML/roseleafset_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 169 | [RoseNet leaf disease classification](https://huggingface.co/datasets/Project-AgML/RoseNet_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 170 | [soybean damage classification](https://huggingface.co/datasets/Project-AgML/soybean_damage_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 171 | [soybean leaf disease classification](https://huggingface.co/datasets/Project-AgML/soybean_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 172 | [soybean leaf disease classification brazil](https://huggingface.co/datasets/Project-AgML/soybean_leaf_disease_classification_brazil) | image-classification | 1K to 10K | cc-by-4.0 |
| 173 | [sugarcane damage usa](https://huggingface.co/datasets/Project-AgML/sugarcane_damage_usa) | image-classification | <1K | see card |
| 174 | [sugarcane leaf disease classification](https://huggingface.co/datasets/Project-AgML/sugarcane_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 175 | [taro blight stage classification](https://huggingface.co/datasets/Project-AgML/taro_blight_stage_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 176 | [taro leaf disease classification](https://huggingface.co/datasets/Project-AgML/taro_leaf_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 177 | [tea leaf disease classification](https://huggingface.co/datasets/Project-AgML/tea_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-nc-4.0 |
| 178 | [tea leaf disease classification bangladesh](https://huggingface.co/datasets/Project-AgML/tea_leaf_disease_classification_bangladesh) | image-classification | 1K to 10K | cc-by-4.0 |
| 179 | [tea leaf disease classification bangladesh 2](https://huggingface.co/datasets/Project-AgML/tea_leaf_disease_classification_bangladesh_2) | image-classification | 1K to 10K | cc-by-4.0 |
| 180 | [tea leaf disease pest detection](https://huggingface.co/datasets/Project-AgML/tea_leaf_disease_pest_detection) | object-detection | 1K to 10K | cc-by-4.0 |
| 181 | [teaLeafBD disease classification](https://huggingface.co/datasets/Project-AgML/teaLeafBD_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 182 | [TOM2024 disease classification](https://huggingface.co/datasets/Project-AgML/TOM2024_disease_classification) | image-classification | 10K to 100K | cc-by-4.0 |
| 183 | [tomato disease detection](https://huggingface.co/datasets/Project-AgML/tomato_disease_detection) | object-detection | 1K to 10K | cc-by-4.0 |
| 184 | [tomato disease detection greenhouse](https://huggingface.co/datasets/Project-AgML/tomato_disease_detection_greenhouse) | object-detection | 1K to 10K | cc-by-4.0 |
| 185 | [tomato leaf disease](https://huggingface.co/datasets/Project-AgML/tomato_leaf_disease) | image-classification | 10K to 100K | cc0-1.0 |
| 186 | [tomato leaf disease detection](https://huggingface.co/datasets/Project-AgML/tomato_leaf_disease_detection) | object-detection | <1K | cc-by-4.0 |
| 187 | [turmeric disease classification](https://huggingface.co/datasets/Project-AgML/turmeric_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 188 | [turmeric leaf disease classification](https://huggingface.co/datasets/Project-AgML/turmeric_leaf_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 189 | [tuta absoluta tomato damage classification](https://huggingface.co/datasets/Project-AgML/tuta_absoluta_tomato_damage_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 190 | [tuta absoluta tomato leaf classification](https://huggingface.co/datasets/Project-AgML/tuta_absoluta_tomato_leaf_classification) | image-classification | <1K | mit |
| 191 | [uci rice leaf diseases classification](https://huggingface.co/datasets/Project-AgML/uci_rice_leaf_diseases_classification) | image-classification | <1K | cc-by-4.0 |
| 192 | [watermelon disease classification](https://huggingface.co/datasets/Project-AgML/watermelon_disease_classification) | image-classification | 1K to 10K | cc-by-4.0 |
| 193 | [wheat disease detection](https://huggingface.co/datasets/Project-AgML/wheat_disease_detection) | object-detection | 1K to 10K | cc-by-4.0 |
| 194 | [YOLOv8 PlantDisease classification](https://huggingface.co/datasets/Project-AgML/YOLOv8_PlantDisease_classification) | image-classification | 10K to 100K | cc-by-4.0 |

## 4. Use with caution

- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset): 54,000 images, but every leaf is on a plain lab background. Models learn the background and fall apart in the field. I left it out.
- "Augmented" splits of AgML datasets: these are flipped and rotated copies of the same photos. If they end up in both training and test sets the accuracy is inflated. I use the raw split and augment during training. I dropped the apple leaf set for this reason, since it only ships pre-augmented images.
- Numeric class names: read the dataset card before mapping labels. The maize classes, for example, are nitrogen rates, not severity levels.
- Fruit photos: some "disease" datasets are pictures of fruit, not foliage (pomegranate, guava). Not useful here.

## 5. The gap: California native plant health

California datasets (Nature Multi-View, iNaturalist, Detka et al.) label the species but not its health. Datasets with health labels cover crops grown somewhere else. Nothing public has both.

My plan is to fill that gap with my own data: fly CA LEAF sites, label the photos zone by zone with `label_tool.py`, fine-tune on them, and publish the labeled set.
