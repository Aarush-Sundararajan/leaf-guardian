# Plant Health Image Datasets

A catalog of **245 public image datasets** relevant to training LEAF Guardian's plant-health neural network. Compiled November 2026. Every link was checked and responding when this list was made.

**Rating key**

| Rating | Meaning |
|:--|:--|
| ⭐⭐⭐ | Strong fit: real field photos with healthy vs. stressed labels, or drone imagery of vegetation health |
| ⭐⭐ | Useful: right labels but a narrower crop, lab backgrounds, or a different scale |
| ⭐ | Context: species identification, land cover, or methodology to borrow |

**What matters most for this project**

1. **Field conditions, not lab photos.** Models trained on leaves photographed on plain backgrounds (PlantVillage) fall apart outdoors.
2. **Abiotic stress.** Restoration plantings usually die from drought, heat, and nutrients, not crop diseases. Wilting and nutrient-deficiency datasets are the most valuable and the rarest.
3. **Scale.** A low-flying drone sees whole plants and canopy patches, not single leaves. UAV datasets help bridge that gap.
4. **California natives.** No public dataset pairs California restoration species with health labels. That gap is the project's opportunity (see the end of this page).

---

## 1. Used to train LEAF Guardian's model (12)

These were downloaded and merged into one **healthy vs. stressed** training set (see [`ml/README.md`](README.md)).

| Fit | Dataset | What's in it | Label mapping used |
|:--|:--|:--|:--|
| ⭐⭐⭐ | [Soybean leaf wilt](https://huggingface.co/datasets/Project-AgML/soybean_leaf_wilt_classification_2) | 1,892 field photos, NC, wilt severity 0–5 | 0 → healthy; 2–5 → stressed; 1 dropped as ambiguous |
| ⭐⭐⭐ | [Maize nitrogen deficiency](https://huggingface.co/datasets/Project-AgML/maize_nitrogen_deficiency_classification) | 1,200 leaves at 0 / 75 / 136 kg N/ha | 136 → healthy; 0 → stressed; 75 dropped |
| ⭐⭐⭐ | [CoLeaf-DB coffee nutrients](https://huggingface.co/datasets/Project-AgML/CoLeaf_nutritional_deficiency_classification) | 902 leaves, 8 nutrient deficiencies + healthy | healthy → healthy; all deficiencies → stressed |
| ⭐⭐⭐ | [Banana leaf nutrients](https://huggingface.co/datasets/Project-AgML/banana_leaf_nutrient_classification) (raw split) | 5,348 leaves, 8 deficiencies + healthy | same as above |
| ⭐⭐⭐ | [MH-SoyaHealthVision UAV](https://huggingface.co/datasets/Project-AgML/MH_SoyaHealthVision_disease_classification_uav) | 2,842 **drone** images of soybean canopy | Healthy → healthy; rest → stressed |
| ⭐⭐⭐ | [MH-SoyaHealthVision leaf](https://huggingface.co/datasets/Project-AgML/MH_SoyaHealthVision_disease_classification_leaf) | 2,782 field leaf photos | same |
| ⭐⭐⭐ | [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | 2,598 in-the-wild images, 13 species, 27 classes | "… leaf" → healthy; diseases → stressed |
| ⭐⭐⭐ | [SoyNet leaf health](https://huggingface.co/datasets/Project-AgML/SoyNet_leaf_health_classification) | 3,655 field images, Healthy / Disease | direct |
| ⭐⭐⭐ | [Grapevine leaf disease (Portugal)](https://huggingface.co/datasets/Project-AgML/grapevine_leaf_disease_portugal) | 5,267 vineyard leaf photos | Healthy → healthy; rest → stressed |
| ⭐⭐ | [Bean disease (Uganda)](https://huggingface.co/datasets/Project-AgML/bean_disease_uganda) | 1,295 field photos, healthy / leaf spot / rust | healthy → healthy; rest → stressed |
| ⭐⭐⭐ | [iNaturalist California natives](https://www.inaturalist.org/) (via [API](https://api.inaturalist.org/v1/docs/)) | 10,508 research-grade photos, **798 CA native species**, "Leaves" annotation | Green Leaves → healthy; No Live Leaves → stressed (v2) |
| ⭐⭐ | [Three-plant leaf disease](https://huggingface.co/datasets/Project-AgML/three_plant_leaf_disease_classification) (raw split) | 3,941 smartphone photos, 3 tree species | Healthy_Leaf → healthy; diseases → stressed; "Citrus" dropped |

## 2. Key datasets outside the AgML catalog

| Fit | Dataset | Scale | What's in it | Notes |
|:--|:--|:--|:--|:--|
| ⭐⭐⭐ | [OLID I](https://zenodo.org/record/8105154) | Close-range | 4,749 field images, 57 classes, **biotic and abiotic** stress, multi-label | CC BY 4.0. Best abiotic-stress set; next to add |
| ⭐⭐⭐ | [PlantSeg](https://arxiv.org/abs/2409.04038) · [test split on HF](https://huggingface.co/datasets/Voxel51/PlantSeg-Test) | Close-range | 11,458 in-the-wild images with **disease segmentation masks**, 115 diseases, 34 plants | Masks match grid-cell scoring |
| ⭐⭐⭐ | [PlantWild](https://huggingface.co/datasets/Voxel51/PlantWild) | Close-range | ~30,000 in-the-wild images, image + text labels | Largest in-the-wild classification set |
| ⭐⭐⭐ | [deadtrees.earth](https://deadtrees.earth/) · [paper](https://www.biorxiv.org/content/10.1101/2024.10.18.619094) | Drone / aerial | 2,000+ cm-resolution orthophotos, 58,000 ha of live/dead tree labels | Best match for "dead vs. alive from the air" |
| ⭐⭐⭐ | [DTE-aerial](https://arxiv.org/abs/2605.19605) | Aerial | 385K patches (2.5–20 cm), tree cover + mortality segmentation | 2026 preprint, CC BY 4.0 |
| ⭐⭐⭐ | [Forest Damages: Larch Casebearer](https://lila.science/datasets/forest-damages-larch-casebearer/) · [HF](https://huggingface.co/datasets/Voxel51/Larch_Tree_Damage) | Drone | 1,543 drone images, trees labeled by damage severity | CDLA-Permissive |
| ⭐⭐⭐ | [Detka et al. 2023, CA coastal shrubs](https://www.mdpi.com/2504-446X/7/7/421) | Drone | Drone deep learning in chaparral, coastal sage scrub, oak woodland | Methodology to copy; email authors for data |
| ⭐⭐ | [PDD271](https://github.com/liuxindazz/PDD271) | Close-range | 220,592 images, 271 disease classes | Huge; check access terms |
| ⭐⭐ | [DND-SB sugar beet nutrients](https://pmc.ncbi.nlm.nih.gov/articles/PMC7589690/) | Close-range / plot | 5,648 field images, N/P/K deficiency | From a long-term fertilizer trial |
| ⭐⭐ | [CoLeaf-DB (original)](https://data.mendeley.com/datasets/brfgw46wzb) | Close-range | 1,006 coffee leaves by nutrient deficiency | Original release of the AgML copy |
| ⭐⭐ | [WeedsGalore](https://github.com/GFZ/weedsgalore) | Drone | Multispectral UAV (RGB + red-edge + NIR), maize + weeds | Shows value of NIR bands |
| ⭐⭐ | [BAWSeg](https://ieee-dataport.org/documents/multispectral-remote-sensing-weed-detection-west-australian-agricultural-lands) | Drone | Multispectral UAV orthomosaics, crop/weed polygons | Multi-year |
| ⭐⭐ | [OAM-TCD tree cover](https://huggingface.co/datasets/restor/tcd) · [code](https://github.com/Restor-Foundation/tcd) | Drone / aerial | 5,000+ tiles, 10 cm, tree crown segmentation | Vegetation masks for aerial images |
| ⭐⭐ | [NeonTreeEvaluation](https://github.com/weecology/NeonTreeEvaluation) | Aerial | Tree crown benchmark, RGB + hyperspectral + LiDAR | US NEON sites |
| ⭐⭐ | [ReforesTree](https://github.com/gyrrei/ReforesTree) | Drone | Drone imagery of tropical agroforestry plots, tree labels | Restoration context |
| ⭐⭐ | [Agriculture-Vision](https://github.com/SHI-Labs/Agriculture-Vision) | Aerial | Large aerial farmland dataset with field-anomaly labels (e.g. nutrient deficiency, drydown, storm damage, weed clusters) | RGB + NIR |
| ⭐⭐ | [TreeFinder](https://neurips.cc/virtual/2025/poster/121794) | Aerial (NAIP 60 cm) | US-scale individual tree mortality benchmark | Same imagery as the NAIP plan |
| ⭐⭐ | [DeepWeeds](https://github.com/AlexOlsen/DeepWeeds) | Ground | 17,509 rangeland images, 8 weed species + negatives | Native-rangeland setting |
| ⭐⭐ | [Maize drought (Goyal et al.)](https://arxiv.org/abs/2404.10073) | Close-range | RGB maize images for early drought detection | Check data availability |
| ⭐⭐ | [Potato UAV drought (Patra & Sahoo)](https://arxiv.org/abs/2407.21666) | Drone | UAV imagery of drought-stressed potato | Check data availability |
| ⭐ | [Nature Multi-View (NMV)](https://huggingface.co/datasets/andyvhuynh/NatureMultiView) | Ground + NAIP | 3M+ image pairs, **6,000+ California** native/introduced species | Best CA species source |
| ⭐ | [iNaturalist competitions](https://github.com/visipedia/inat_comp) · [API](https://api.inaturalist.org/v1/docs/) | Ground | Millions of research-grade observations | Query CA natives directly |
| ⭐ | [Pl@ntNet-300K](https://zenodo.org/records/5645731) · [code](https://github.com/plantnet/PlantNet-300K) | Ground | 306K images, 1,081 species | Species ID pretraining |
| ⭐ | [California pollination embeddings](https://huggingface.co/datasets/deepearth/california-flourishing-pollination) | Ground | Embeddings for CA iNaturalist observations | Embeddings, not raw photos |
| ⭐ | [IP102](https://github.com/xpwu95/IP102) | Close-range | 75,000 images, 102 insect pests | Pest damage context |
| ⭐ | [EuroSAT](https://github.com/phelber/EuroSAT) · [HF](https://huggingface.co/datasets/blanchon/EuroSAT_RGB) | Satellite (Sentinel-2) | 27,000 land-cover patches | Matches the Sentinel-2 pipeline |
| ⭐ | [BigEarthNet](https://bigearth.net/) | Satellite (Sentinel-2) | 590K multi-label Sentinel-2 patches | Satellite baseline |
| ⭐ | [CWFID](https://github.com/cwfid/dataset) | Ground | Crop/weed field images with plant masks | Vegetation masking |
| ⭐ | [Sugar Beets 2016 (Bonn)](https://www.ipb.uni-bonn.de/data/sugarbeets2016/) | Ground robot | RGB + NIR field images, crop/weed labels | Includes NIR channel |
| ⭐ | [PPDRD survey list](https://github.com/xml94/PPDRD) | — | Curated index of plant disease datasets | For finding more |

---

## 3. AgML catalog (hosted on Hugging Face)

[AgML](https://project-agml.github.io/) is a curated library of agricultural datasets, all reformatted to a standard layout on Hugging Face so they load with one line. The tables below list the AgML datasets relevant to plant health. Fruit grading, insects, roots, point clouds, and similar off-topic sets are left out.

```python
from datasets import load_dataset
ds = load_dataset("Project-AgML/soybean_leaf_wilt_classification_2")
```


### Abiotic stress: nutrient deficiency, wilting, nitrogen (3)

| # | Dataset | Task | Images | License |
|--:|:--|:--|:--|:--|
| 45 | [lettuce stress thermal](https://huggingface.co/datasets/Project-AgML/lettuce_stress_thermal) | other | <1K | cc-by-4.0 |
| 46 | [pine wilt segmentation](https://huggingface.co/datasets/Project-AgML/pine_wilt_segmentation) | image-segmentation | 1K–10K | cc-by-4.0 |
| 47 | [sorghum uav nitrogen regression](https://huggingface.co/datasets/Project-AgML/sorghum_uav_nitrogen_regression) | other | <1K | cc-by-4.0 |

### Aerial / UAV vegetation, tree health, and land cover (32)

| # | Dataset | Task | Images | License |
|--:|:--|:--|:--|:--|
| 48 | [AppleTreeDataset intertwined segmentation](https://huggingface.co/datasets/Project-AgML/AppleTreeDataset_intertwined_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 49 | [bean synthetic earlygrowth aerial](https://huggingface.co/datasets/Project-AgML/bean_synthetic_earlygrowth_aerial) | image-segmentation | 1K–10K | mit |
| 50 | [cocoa agroforestry multispectral](https://huggingface.co/datasets/Project-AgML/cocoa_agroforestry_multispectral) | image-classification | 1K–10K | cc-by-4.0 |
| 51 | [coconut tree disease classification](https://huggingface.co/datasets/Project-AgML/coconut_tree_disease_classification) | — | 1K–10K | see card |
| 52 | [coffee rust multispec classification](https://huggingface.co/datasets/Project-AgML/coffee_rust_multispec_classification) | image-classification | 1K–10K | cc0-1.0 |
| 53 | [gran canaria vegetation segmentation](https://huggingface.co/datasets/Project-AgML/gran_canaria_vegetation_segmentation) | — | <1K | see card |
| 54 | [ImageWeeds aerial weed detection](https://huggingface.co/datasets/Project-AgML/ImageWeeds_aerial_weed_detection) | object-detection | <1K | cc-by-4.0 |
| 55 | [InterDuPa UAV](https://huggingface.co/datasets/Project-AgML/InterDuPa_UAV) | — | <1K | cc-by-4.0 |
| 56 | [InterDuPa UAV durian](https://huggingface.co/datasets/Project-AgML/InterDuPa_UAV_durian) | — | 1K–10K | cc-by-4.0 |
| 57 | [InterDuPa UAV papaya](https://huggingface.co/datasets/Project-AgML/InterDuPa_UAV_papaya) | — | 1K–10K | cc-by-4.0 |
| 58 | [larch casebearer uav detection](https://huggingface.co/datasets/Project-AgML/larch_casebearer_uav_detection) | object-detection | <1K | cdla-permissive-1.0 |
| 59 | [lautx tree segmentation](https://huggingface.co/datasets/Project-AgML/lautx_tree_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 60 | [niwo tree crown detection](https://huggingface.co/datasets/Project-AgML/niwo_tree_crown_detection) | object-detection | <1K | cc-by-4.0 |
| 61 | [olive tree crown detection](https://huggingface.co/datasets/Project-AgML/olive_tree_crown_detection) | object-detection | 1K–10K | cc-by-4.0 |
| 62 | [rural LUCC segmentation](https://huggingface.co/datasets/Project-AgML/rural_LUCC_segmentation) | image-segmentation | 1K–10K | apache-2.0 |
| 63 | [sentinel SAR NDVI](https://huggingface.co/datasets/Project-AgML/sentinel_SAR_NDVI) | — | 1K–10K | cc-by-4.0 |
| 64 | [Sesame Aerial weed segmentation](https://huggingface.co/datasets/Project-AgML/Sesame_Aerial_weed_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 65 | [soybean weed uav brazil](https://huggingface.co/datasets/Project-AgML/soybean_weed_uav_brazil) | image-classification | 10K–100K | cc-by-nc-3.0 |
| 66 | [subalpine forest segmentation](https://huggingface.co/datasets/Project-AgML/subalpine_forest_segmentation) | image-segmentation | 10K–100K | cc-by-4.0 |
| 67 | [tree crown segmentation](https://huggingface.co/datasets/Project-AgML/tree_crown_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 68 | [tree species classification CZU exact cropped](https://huggingface.co/datasets/Project-AgML/tree_species_classification_CZU_exact_cropped) | image-classification | <1K | cc-by-4.0 |
| 69 | [tree species classification CZU normal cropped](https://huggingface.co/datasets/Project-AgML/tree_species_classification_CZU_normal_cropped) | image-classification | <1K | cc-by-4.0 |
| 70 | [tree species classification slovak exact cropped](https://huggingface.co/datasets/Project-AgML/tree_species_classification_slovak_exact_cropped) | image-classification | <1K | cc-by-4.0 |
| 71 | [tree species classification slovak exact cropped extended](https://huggingface.co/datasets/Project-AgML/tree_species_classification_slovak_exact_cropped_extended) | image-classification | 1K–10K | cc-by-4.0 |
| 72 | [tree species classification slovak normal cropped](https://huggingface.co/datasets/Project-AgML/tree_species_classification_slovak_normal_cropped) | image-classification | 1K–10K | cc-by-4.0 |
| 73 | [tropical dry forest multispectral](https://huggingface.co/datasets/Project-AgML/tropical_dry_forest_multispectral) | — | <1K | cc-by-4.0 |
| 74 | [tropical forest classification](https://huggingface.co/datasets/Project-AgML/tropical_forest_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 75 | [UAV SaSeg spartina segmentation](https://huggingface.co/datasets/Project-AgML/UAV_SaSeg_spartina_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 76 | [UAV weed plant detection](https://huggingface.co/datasets/Project-AgML/UAV_weed_plant_detection) | object-detection | 1K–10K | cc-by-4.0 |
| 77 | [wetveg2mm riparian vegetation classification](https://huggingface.co/datasets/Project-AgML/wetveg2mm_riparian_vegetation_classification) | image-segmentation | 1K–10K | cc-by-4.0 |
| 78 | [wheat mosaic classification multispectral](https://huggingface.co/datasets/Project-AgML/wheat_mosaic_classification_multispectral) | image-classification | <1K | cc-by-4.0 |
| 79 | [woody plant encroachment uav segmentation](https://huggingface.co/datasets/Project-AgML/woody_plant_encroachment_uav_segmentation) | image-segmentation | 1K–10K | cc-by-4.0 |

### Weed and vegetation segmentation (useful for vegetation masks) (46)

| # | Dataset | Task | Images | License |
|--:|:--|:--|:--|:--|
| 80 | [barley disease segmentation](https://huggingface.co/datasets/Project-AgML/barley_disease_segmentation) | image-segmentation | 1K–10K | cc-by-4.0 |
| 81 | [cabbage instance segmentation](https://huggingface.co/datasets/Project-AgML/cabbage_instance_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 82 | [carrot weed segmentation](https://huggingface.co/datasets/Project-AgML/carrot_weed_segmentation) | image-segmentation | <1K | cc-by-nc-sa-4.0 |
| 83 | [carrot weeds germany](https://huggingface.co/datasets/Project-AgML/carrot_weeds_germany) | image-segmentation | <1K | see card |
| 84 | [CoFly-Weed-DB weed segmentation](https://huggingface.co/datasets/Project-AgML/CoFly-Weed-DB_weed_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 85 | [crop weed detection latvia](https://huggingface.co/datasets/Project-AgML/crop_weed_detection_latvia) | object-detection | 1K–10K | cc-by-4.0 |
| 86 | [crop weeds greece](https://huggingface.co/datasets/Project-AgML/crop_weeds_greece) | image-classification | <1K | mit |
| 87 | [cross season weed detection](https://huggingface.co/datasets/Project-AgML/cross_season_weed_detection) | object-detection | 1K–10K | cc-by-nc-4.0 |
| 88 | [CWF788 weed segmentation](https://huggingface.co/datasets/Project-AgML/CWF788_weed_segmentation) | image-segmentation | <1K | mit |
| 89 | [DeepWeeds classification](https://huggingface.co/datasets/Project-AgML/DeepWeeds_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 90 | [early-crop-weed classification](https://huggingface.co/datasets/Project-AgML/early-crop-weed_classification) | image-classification | <1K | mit |
| 91 | [grassfield weed classification](https://huggingface.co/datasets/Project-AgML/grassfield_weed_classification) | image-classification | 1K–10K | mit |
| 92 | [greenhouse crop weed classification](https://huggingface.co/datasets/Project-AgML/greenhouse_crop_weed_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 93 | [greenhouse crop weed detection](https://huggingface.co/datasets/Project-AgML/greenhouse_crop_weed_detection) | object-detection | <1K | cc-by-4.0 |
| 94 | [greenhouse leafy segmentation](https://huggingface.co/datasets/Project-AgML/greenhouse_leafy_segmentation) | image-segmentation | 1K–10K | cc-by-4.0 |
| 95 | [horseradish weed detection](https://huggingface.co/datasets/Project-AgML/horseradish_weed_detection) | object-detection | 1K–10K | cc-by-4.0 |
| 96 | [image safari crop weed segmentation](https://huggingface.co/datasets/Project-AgML/image_safari_crop_weed_segmentation) | object-detection | 1K–10K | cc-by-sa-4.0 |
| 97 | [ImageWeeds weed detection](https://huggingface.co/datasets/Project-AgML/ImageWeeds_weed_detection) | object-detection | 1K–10K | cc-by-4.0 |
| 98 | [LSID bean segmentation](https://huggingface.co/datasets/Project-AgML/LSID_bean_segmentation) | image-segmentation | 1K–10K | cc-by-4.0 |
| 99 | [maize tomato weed classification](https://huggingface.co/datasets/Project-AgML/maize_tomato_weed_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 100 | [maize weed detection](https://huggingface.co/datasets/Project-AgML/maize_weed_detection) | object-detection | <1K | cc-by-4.0 |
| 101 | [merlot mildew segmentation](https://huggingface.co/datasets/Project-AgML/merlot_mildew_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 102 | [MH Weed16 weed detection](https://huggingface.co/datasets/Project-AgML/MH_Weed16_weed_detection) | object-detection | 1K–10K | cc-by-4.0 |
| 103 | [OccPepSeg YOLO occluded segmentation](https://huggingface.co/datasets/Project-AgML/OccPepSeg_YOLO_occluded_segmentation) | image-segmentation | 1K–10K | cc-by-4.0 |
| 104 | [onion weed segmentation](https://huggingface.co/datasets/Project-AgML/onion_weed_segmentation) | image-segmentation | <1K | cc-by-nc-sa-4.0 |
| 105 | [paddy weed target detection](https://huggingface.co/datasets/Project-AgML/paddy_weed_target_detection) | object-detection | <1K | cc-by-4.0 |
| 106 | [pdsnet field plant disease segmentation](https://huggingface.co/datasets/Project-AgML/pdsnet_field_plant_disease_segmentation) | image-segmentation | <1K | cc-by-nc-4.0 |
| 107 | [rangeland weeds australia](https://huggingface.co/datasets/Project-AgML/rangeland_weeds_australia) | image-classification | 10K–100K | cc-by-sa-4.0 |
| 108 | [rice field weed classification](https://huggingface.co/datasets/Project-AgML/rice_field_weed_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 109 | [rice seedling segmentation](https://huggingface.co/datasets/Project-AgML/rice_seedling_segmentation) | image-segmentation | <1K | see card |
| 110 | [salma leaf segmentation](https://huggingface.co/datasets/Project-AgML/salma_leaf_segmentation) | image-segmentation | 1K–10K | cc-by-4.0 |
| 111 | [sesame crop weed detection](https://huggingface.co/datasets/Project-AgML/sesame_crop_weed_detection) | object-detection | 1K–10K | cc0-1.0 |
| 112 | [sorghum weed classification](https://huggingface.co/datasets/Project-AgML/sorghum_weed_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 113 | [sorghum weed segmentation](https://huggingface.co/datasets/Project-AgML/sorghum_weed_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 114 | [sugar beet weed detection](https://huggingface.co/datasets/Project-AgML/sugar_beet_weed_detection) | object-detection | 10K–100K | cc-by-4.0 |
| 115 | [sugarbeet weed segmentation](https://huggingface.co/datasets/Project-AgML/sugarbeet_weed_segmentation) | image-segmentation | <1K | gpl-3.0 |
| 116 | [three season weed detection](https://huggingface.co/datasets/Project-AgML/three_season_weed_detection) | object-detection | 1K–10K | cc-by-4.0 |
| 117 | [USU-Corn-WeedDB detection](https://huggingface.co/datasets/Project-AgML/USU-Corn-WeedDB_detection) | object-detection | <1K | cc-by-4.0 |
| 118 | [vegann mulitcrop presence segmentation](https://huggingface.co/datasets/Project-AgML/vegann_mulitcrop_presence_segmentation) | image-segmentation | 1K–10K | cc-by-sa-4.0 |
| 119 | [vineyard grape segmentation](https://huggingface.co/datasets/Project-AgML/vineyard_grape_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 120 | [WE3DS weed segmentation](https://huggingface.co/datasets/Project-AgML/WE3DS_weed_segmentation) | image-segmentation | 1K–10K | cc-by-4.0 |
| 121 | [weed crop detection](https://huggingface.co/datasets/Project-AgML/weed_crop_detection) | object-detection | 1K–10K | cc-by-4.0 |
| 122 | [weed segmentation france](https://huggingface.co/datasets/Project-AgML/weed_segmentation_france) | image-segmentation | <1K | cc-by-4.0 |
| 123 | [WeedsGalore maize segmentation](https://huggingface.co/datasets/Project-AgML/WeedsGalore_maize_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 124 | [weedy rice segmentation](https://huggingface.co/datasets/Project-AgML/weedy_rice_segmentation) | image-segmentation | <1K | cc-by-4.0 |
| 125 | [ws dino weed segmentation](https://huggingface.co/datasets/Project-AgML/ws_dino_weed_segmentation) | image-segmentation | <1K | cc-by-4.0 |

### Crop leaf disease and damage (field and lab) (120)

| # | Dataset | Task | Images | License |
|--:|:--|:--|:--|:--|
| 126 | [agarwood leaf disease classification](https://huggingface.co/datasets/Project-AgML/agarwood_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 127 | [AgriVision4 disease classification](https://huggingface.co/datasets/Project-AgML/AgriVision4_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 128 | [apple leaf disease classification](https://huggingface.co/datasets/Project-AgML/apple_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 129 | [appleleaf9 disease classification](https://huggingface.co/datasets/Project-AgML/appleleaf9_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 130 | [arabica coffee leaf disease classification](https://huggingface.co/datasets/Project-AgML/arabica_coffee_leaf_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 131 | [ash gourd disease classification](https://huggingface.co/datasets/Project-AgML/ash_gourd_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 132 | [banana disease classification tanzania](https://huggingface.co/datasets/Project-AgML/banana_disease_classification_tanzania) | image-classification | 10K–100K | cc0-1.0 |
| 133 | [banana leaf disease classification](https://huggingface.co/datasets/Project-AgML/banana_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 134 | [BananaLSD leaf disease classification](https://huggingface.co/datasets/Project-AgML/BananaLSD_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 135 | [bay leaf disease classification](https://huggingface.co/datasets/Project-AgML/bay_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 136 | [bean cowpea leaf disease classification](https://huggingface.co/datasets/Project-AgML/bean_cowpea_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 137 | [bean disease classification tanzania](https://huggingface.co/datasets/Project-AgML/bean_disease_classification_tanzania) | image-classification | 10K–100K | cc-by-4.0 |
| 138 | [bean disease classification uganda](https://huggingface.co/datasets/Project-AgML/bean_disease_classification_uganda) | image-classification | 1K–10K | cc0-1.0 |
| 139 | [betel leaf disease classification](https://huggingface.co/datasets/Project-AgML/betel_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 140 | [betel leaf disease classification 2](https://huggingface.co/datasets/Project-AgML/betel_leaf_disease_classification_2) | image-classification | 10K–100K | cc-by-4.0 |
| 141 | [BGM YOLO plant disease classification](https://huggingface.co/datasets/Project-AgML/BGM_YOLO_plant_disease_classification) | object-detection | 1K–10K | cc-by-4.0 |
| 142 | [black gram disease classification](https://huggingface.co/datasets/Project-AgML/black_gram_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 143 | [blackgram plant leaf disease classification](https://huggingface.co/datasets/Project-AgML/blackgram_plant_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 144 | [BPLD leaf disease classification](https://huggingface.co/datasets/Project-AgML/BPLD_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 145 | [chili leaf curl detection](https://huggingface.co/datasets/Project-AgML/chili_leaf_curl_detection) | object-detection | 1K–10K | apache-2.0 |
| 146 | [chitrak leaf disease classification](https://huggingface.co/datasets/Project-AgML/chitrak_leaf_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 147 | [citrus fruit leaf disease classification](https://huggingface.co/datasets/Project-AgML/citrus_fruit_leaf_disease_classification) | image-classification | <1K | cc-by-4.0 |
| 148 | [citrusuat disease classification](https://huggingface.co/datasets/Project-AgML/citrusuat_disease_classification) | image-classification | <1K | cc-by-4.0 |
| 149 | [COLD chili leaf disease classification](https://huggingface.co/datasets/Project-AgML/COLD_chili_leaf_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 150 | [COLD onion leaf disease classification](https://huggingface.co/datasets/Project-AgML/COLD_onion_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 151 | [corn leaf disease classification](https://huggingface.co/datasets/Project-AgML/corn_leaf_disease_classification) | image-classification | <1K | cc-by-4.0 |
| 152 | [corn maize leaf disease](https://huggingface.co/datasets/Project-AgML/corn_maize_leaf_disease) | — | 1K–10K | see card |
| 153 | [crop pest disease classification](https://huggingface.co/datasets/Project-AgML/crop_pest_disease_classification) | image-classification | 100K–1M | cc-by-4.0 |
| 154 | [CS-D tea leaf disease classification](https://huggingface.co/datasets/Project-AgML/CS-D_tea_leaf_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 155 | [cucumber disease classification](https://huggingface.co/datasets/Project-AgML/cucumber_disease_classification) | — | 1K–10K | see card |
| 156 | [date palm leaf disease classification](https://huggingface.co/datasets/Project-AgML/date_palm_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 157 | [date palm leaf disease classification iraq](https://huggingface.co/datasets/Project-AgML/date_palm_leaf_disease_classification_iraq) | image-classification | 1K–10K | cc-by-4.0 |
| 158 | [Dhan-Shomadhan rice leaf disease classification](https://huggingface.co/datasets/Project-AgML/Dhan-Shomadhan_rice_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 159 | [durian disease classification](https://huggingface.co/datasets/Project-AgML/durian_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 160 | [durian disease classification vietnam](https://huggingface.co/datasets/Project-AgML/durian_disease_classification_vietnam) | image-classification | 1K–10K | cc-by-4.0 |
| 161 | [eggplant disease classification](https://huggingface.co/datasets/Project-AgML/eggplant_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 162 | [eggplant leaf disease classification](https://huggingface.co/datasets/Project-AgML/eggplant_leaf_disease_classification) | image-classification | 10K–100K | cc-by-nc-4.0 |
| 163 | [ERWIAM blight detection](https://huggingface.co/datasets/Project-AgML/ERWIAM_blight_detection) | object-detection | 1K–10K | cc-by-4.0 |
| 164 | [fig leaf ficus worm classification](https://huggingface.co/datasets/Project-AgML/fig_leaf_ficus_worm_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 165 | [grape leaf disease classification](https://huggingface.co/datasets/Project-AgML/grape_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 166 | [grapevine disease classification](https://huggingface.co/datasets/Project-AgML/grapevine_disease_classification) | image-classification | <1K | cc-by-4.0 |
| 167 | [groundnut leaf disease classification](https://huggingface.co/datasets/Project-AgML/groundnut_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 168 | [groundnut leaf disease classification 2](https://huggingface.co/datasets/Project-AgML/groundnut_leaf_disease_classification_2) | image-classification | 1K–10K | cc-by-4.0 |
| 169 | [guava disease classification](https://huggingface.co/datasets/Project-AgML/guava_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 170 | [guava disease classification bangladesh](https://huggingface.co/datasets/Project-AgML/guava_disease_classification_bangladesh) | image-classification | 1K–10K | cc-by-4.0 |
| 171 | [guava disease pakistan](https://huggingface.co/datasets/Project-AgML/guava_disease_pakistan) | image-classification | <1K | see card |
| 172 | [gvlid grapevine leaf disease](https://huggingface.co/datasets/Project-AgML/gvlid_grapevine_leaf_disease) | image-classification | 1K–10K | cc-by-4.0 |
| 173 | [Hibiscus Tea disease classification](https://huggingface.co/datasets/Project-AgML/Hibiscus_Tea_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 174 | [hog plum leaf disease classification](https://huggingface.co/datasets/Project-AgML/hog_plum_leaf_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 175 | [IDDMSLD spinach leaf disease classification](https://huggingface.co/datasets/Project-AgML/IDDMSLD_spinach_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 176 | [java plum leaf disease classification](https://huggingface.co/datasets/Project-AgML/java_plum_leaf_disease_classification) | — | 1K–10K | see card |
| 177 | [jute disease classification](https://huggingface.co/datasets/Project-AgML/jute_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 178 | [LeafNet plant disease classification](https://huggingface.co/datasets/Project-AgML/LeafNet_plant_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 179 | [lemon leaf disease classification](https://huggingface.co/datasets/Project-AgML/lemon_leaf_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 180 | [lemongrass disease classification](https://huggingface.co/datasets/Project-AgML/lemongrass_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 181 | [lentil disease classification](https://huggingface.co/datasets/Project-AgML/lentil_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 182 | [Luffa disease classification](https://huggingface.co/datasets/Project-AgML/Luffa_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 183 | [maize disease classification](https://huggingface.co/datasets/Project-AgML/maize_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 184 | [malabar spinach disease classification](https://huggingface.co/datasets/Project-AgML/malabar_spinach_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 185 | [mango disease detection rgb](https://huggingface.co/datasets/Project-AgML/mango_disease_detection_rgb) | object-detection | <1K | cc-by-4.0 |
| 186 | [mango leaf disease classification](https://huggingface.co/datasets/Project-AgML/mango_leaf_disease_classification) | — | 1K–10K | see card |
| 187 | [mango pest original classification](https://huggingface.co/datasets/Project-AgML/mango_pest_original_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 188 | [MangoLeafBD disease classification](https://huggingface.co/datasets/Project-AgML/MangoLeafBD_disease_classification) | image-classification | 1K–10K | cc-by-nc-3.0 |
| 189 | [MedLeafX disease classification](https://huggingface.co/datasets/Project-AgML/MedLeafX_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 190 | [MoringaLeafNet disease classification](https://huggingface.co/datasets/Project-AgML/MoringaLeafNet_disease_classification) | image-classification | 10K–100K | cc-by-nc-4.0 |
| 191 | [OkraDiseaseNet disease classification](https://huggingface.co/datasets/Project-AgML/OkraDiseaseNet_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 192 | [orange leaf disease classification](https://huggingface.co/datasets/Project-AgML/orange_leaf_disease_classification) | — | 1K–10K | see card |
| 193 | [orange leaf HLB classification](https://huggingface.co/datasets/Project-AgML/orange_leaf_HLB_classification) | image-classification | <1K | cc-by-4.0 |
| 194 | [paddy disease classification](https://huggingface.co/datasets/Project-AgML/paddy_disease_classification) | — | 10K–100K | see card |
| 195 | [papaya leaf disease classification bangladesh](https://huggingface.co/datasets/Project-AgML/papaya_leaf_disease_classification_bangladesh) | image-classification | 1K–10K | cc-by-4.0 |
| 196 | [papaya leaf disease classification bd](https://huggingface.co/datasets/Project-AgML/papaya_leaf_disease_classification_bd) | image-classification | 10K–100K | apache-2.0 |
| 197 | [papaya leaf disease detection](https://huggingface.co/datasets/Project-AgML/papaya_leaf_disease_detection) | object-detection,image-classification | 1K–10K | cc-by-4.0 |
| 198 | [PFSD Musa banana disease classification](https://huggingface.co/datasets/Project-AgML/PFSD_Musa_banana_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 199 | [plant leaf disease classification](https://huggingface.co/datasets/Project-AgML/plant_leaf_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 200 | [Plant leaf diseases dataset classification](https://huggingface.co/datasets/Project-AgML/Plant_leaf_diseases_dataset_classification) | image-classification | 100K–1M | cc-by-4.0 |
| 201 | [plantcity leaf disease classification](https://huggingface.co/datasets/Project-AgML/plantcity_leaf_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 202 | [plum leaf disease classification](https://huggingface.co/datasets/Project-AgML/plum_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 203 | [plum leaf fruit disease classification](https://huggingface.co/datasets/Project-AgML/plum_leaf_fruit_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 204 | [pomegranate disease classification](https://huggingface.co/datasets/Project-AgML/pomegranate_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 205 | [potato disease classification](https://huggingface.co/datasets/Project-AgML/potato_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 206 | [potato leaf blight](https://huggingface.co/datasets/Project-AgML/potato_leaf_blight) | image-classification | 10K–100K | cc-by-4.0 |
| 207 | [potato leaf blight classification](https://huggingface.co/datasets/Project-AgML/potato_leaf_blight_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 208 | [potato leaf disease classification](https://huggingface.co/datasets/Project-AgML/potato_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 209 | [PriBel betel leaf disease classification](https://huggingface.co/datasets/Project-AgML/PriBel_betel_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 210 | [radish leaf disease classification](https://huggingface.co/datasets/Project-AgML/radish_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 211 | [rice disease classification bangladesh](https://huggingface.co/datasets/Project-AgML/rice_disease_classification_bangladesh) | image-classification | 10K–100K | cc-by-4.0 |
| 212 | [rice leaf bacterial fungal](https://huggingface.co/datasets/Project-AgML/rice_leaf_bacterial_fungal) | image-classification | 1K–10K | cc-by-4.0 |
| 213 | [rice leaf disease classification](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification) | image-classification | 1K–10K | see card |
| 214 | [rice leaf disease classification 2](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_2) | image-classification | 1K–10K | cc-by-4.0 |
| 215 | [rice leaf disease classification bd](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_bd) | image-classification | <1K | cc-by-4.0 |
| 216 | [rice leaf disease classification india](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_india) | image-classification | 1K–10K | cc-by-4.0 |
| 217 | [RoCoLe disease detection](https://huggingface.co/datasets/Project-AgML/RoCoLe_disease_detection) | object-detection,image-segmentation | 1K–10K | cc-by-4.0 |
| 218 | [RoseLeafInsight disease classification](https://huggingface.co/datasets/Project-AgML/RoseLeafInsight_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 219 | [roseleafset disease classification](https://huggingface.co/datasets/Project-AgML/roseleafset_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 220 | [RoseNet leaf disease classification](https://huggingface.co/datasets/Project-AgML/RoseNet_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 221 | [soybean damage classification](https://huggingface.co/datasets/Project-AgML/soybean_damage_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 222 | [soybean leaf disease classification](https://huggingface.co/datasets/Project-AgML/soybean_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 223 | [soybean leaf disease classification brazil](https://huggingface.co/datasets/Project-AgML/soybean_leaf_disease_classification_brazil) | image-classification | 1K–10K | cc-by-4.0 |
| 224 | [sugarcane damage usa](https://huggingface.co/datasets/Project-AgML/sugarcane_damage_usa) | image-classification | <1K | see card |
| 225 | [sugarcane leaf disease classification](https://huggingface.co/datasets/Project-AgML/sugarcane_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 226 | [taro blight stage classification](https://huggingface.co/datasets/Project-AgML/taro_blight_stage_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 227 | [taro leaf disease classification](https://huggingface.co/datasets/Project-AgML/taro_leaf_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 228 | [tea leaf disease classification](https://huggingface.co/datasets/Project-AgML/tea_leaf_disease_classification) | image-classification | 1K–10K | cc-by-nc-4.0 |
| 229 | [tea leaf disease classification bangladesh](https://huggingface.co/datasets/Project-AgML/tea_leaf_disease_classification_bangladesh) | image-classification | 1K–10K | cc-by-4.0 |
| 230 | [tea leaf disease classification bangladesh 2](https://huggingface.co/datasets/Project-AgML/tea_leaf_disease_classification_bangladesh_2) | image-classification | 1K–10K | cc-by-4.0 |
| 231 | [tea leaf disease pest detection](https://huggingface.co/datasets/Project-AgML/tea_leaf_disease_pest_detection) | object-detection | 1K–10K | cc-by-4.0 |
| 232 | [teaLeafBD disease classification](https://huggingface.co/datasets/Project-AgML/teaLeafBD_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 233 | [TOM2024 disease classification](https://huggingface.co/datasets/Project-AgML/TOM2024_disease_classification) | image-classification | 10K–100K | cc-by-4.0 |
| 234 | [tomato disease detection](https://huggingface.co/datasets/Project-AgML/tomato_disease_detection) | object-detection | 1K–10K | cc-by-4.0 |
| 235 | [tomato disease detection greenhouse](https://huggingface.co/datasets/Project-AgML/tomato_disease_detection_greenhouse) | object-detection | 1K–10K | cc-by-4.0 |
| 236 | [tomato leaf disease](https://huggingface.co/datasets/Project-AgML/tomato_leaf_disease) | image-classification | 10K–100K | cc0-1.0 |
| 237 | [tomato leaf disease detection](https://huggingface.co/datasets/Project-AgML/tomato_leaf_disease_detection) | object-detection | <1K | cc-by-4.0 |
| 238 | [turmeric disease classification](https://huggingface.co/datasets/Project-AgML/turmeric_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 239 | [turmeric leaf disease classification](https://huggingface.co/datasets/Project-AgML/turmeric_leaf_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 240 | [tuta absoluta tomato damage classification](https://huggingface.co/datasets/Project-AgML/tuta_absoluta_tomato_damage_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 241 | [tuta absoluta tomato leaf classification](https://huggingface.co/datasets/Project-AgML/tuta_absoluta_tomato_leaf_classification) | image-classification | <1K | mit |
| 242 | [uci rice leaf diseases classification](https://huggingface.co/datasets/Project-AgML/uci_rice_leaf_diseases_classification) | image-classification | <1K | cc-by-4.0 |
| 243 | [watermelon disease classification](https://huggingface.co/datasets/Project-AgML/watermelon_disease_classification) | image-classification | 1K–10K | cc-by-4.0 |
| 244 | [wheat disease detection](https://huggingface.co/datasets/Project-AgML/wheat_disease_detection) | object-detection | 1K–10K | cc-by-4.0 |
| 245 | [YOLOv8 PlantDisease classification](https://huggingface.co/datasets/Project-AgML/YOLOv8_PlantDisease_classification) | image-classification | 10K–100K | cc-by-4.0 |

---

## 4. Use with caution

| Dataset | Why |
|:--|:--|
| [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) · [HF](https://huggingface.co/datasets/mohanty/PlantVillage) | 54,000 images, but leaves are photographed on plain lab backgrounds. Models learn the background and degrade badly in the field. Fine for pretraining experiments only. |
| "Augmented" splits of AgML datasets | Flipped/rotated copies of the same photos. Mixing them into a test set inflates accuracy. Use the raw split and augment during training instead. |
| Datasets with numeric class names | Check the card before mapping labels (e.g. maize classes are nitrogen *rates*, not severity). |

## 5. The gap: California native plant health

None of the datasets above pairs **California native restoration species** with **health labels**:

- California datasets (NMV, iNaturalist, Detka et al.) have species labels but no health labels.
- Health-labeled datasets cover crops grown elsewhere (soybean, coffee, banana, grape…).

**Plan to close it:**
1. Use the transfer-learned model in this repo as a starting point.
2. Collect drone and close-up photos at CA LEAF sites, and tag each grid cell Healthy / Stressed / Dead with a labeling tool.
3. Fine-tune on that data and publish it (Hugging Face or Zenodo) as the **first labeled California native plant health dataset**.
