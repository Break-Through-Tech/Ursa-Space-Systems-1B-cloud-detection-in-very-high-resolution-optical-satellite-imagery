# Cloud Detection in Very-High-Resolution Optical Satellite Imagery

Break Through Tech AI Studio, Fall 2026 · Host: Ursa Space Systems · Team 1B

---

### 👥 **Team Members**

| Name | GitHub Handle | Contribution |
|------|---------------|--------------|
| Zainab Salau | @Mataimvcb | Ground truth, evaluation, DCP, OmniCloudMask, error analysis, documentation |
| Rushil Dileep | @rushil-dil | EDA, RGB threshold, tiling, batch runner, eval set, head-to-head benchmark |
| Patience Divine Aimee IZERE | @AimeePatience | Threshold tuning, HOT, SAM |

---

## 🎯 **Project Highlights**

- Built and compared five cloud detectors on Maxar Open Data imagery: three classical rules (RGB brightness/saturation, Dark Channel Prior, Haze Optimized Transform) and two pretrained models (SAM zero-shot and OmniCloudMask).
- Scored every method with one shared runner and one scorer against Maxar's cloud masks on scenes from 8 disaster events (538 scenes scored for OmniCloudMask).
- OmniCloudMask reached F1 0.80 (precision 0.80, recall 0.83), well above the best classical rule (RGB, F1 0.59), and had the highest F1 in all 8 events.
- In our tests, the purpose-built cloud model did better than a general foundation model: SAM zero-shot (run by Aimee) scored F1 0.46, below the simple RGB rule.
- Ran an error analysis on full scenes to show where each method fails: broken cloud, thin cloud, and scenes that are mostly no-data.

---

## 👩🏽‍💻 **Setup and Installation**

1. Clone the repository:
   ```bash
   git clone https://github.com/Break-Through-Tech/Ursa-Space-Systems-1B-cloud-detection-in-very-high-resolution-optical-satellite-imagery.git
   cd Ursa-Space-Systems-1B-cloud-detection-in-very-high-resolution-optical-satellite-imagery
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install pandas omnicloudmask  # not yet in requirements.txt (to fix)
   ```
   For SAM only: `pip install segment-anything`, download a SAM checkpoint, and set `SAM_CHECKPOINT` and `SAM_MODEL_TYPE` (see `docs/06_sam_zero_shot.md`).
4. Data: no download needed. Images and masks stream from the public Maxar Open Data catalog. The scene list is in `data/labeled_scenes.csv`, built by `scripts/scene_finder.py`.
5. Run a method on all scenes:
   ```bash
   python scripts/run_baselines.py --method rgb    # or dcp, hot, omcm, sam
   python scripts/run_baselines.py --method omcm --limit 2   # quick test on 2 scenes
   ```
   Results go to `results/<method>_tiles.csv` (one row per tile) and `results/summary_by_event.csv` (mean precision, recall, F1 per event).

---

## 🏗️ **Project Overview**

This project is part of Break Through Tech AI Studio, where fellows work in teams on a real problem from a host company. Our host is Ursa Space Systems.

Clouds block the ground in optical satellite images. After a disaster, analysts need to know which pixels show the ground and which are hidden by cloud. A good cloud mask tells them which parts of an image to trust.

Our goal was to detect clouds in very-high-resolution Maxar images and compare two kinds of approaches:
- Classical rules that need no training (brightness, haze, and dark-channel cues).
- Pretrained models: a general foundation model (SAM) and a purpose-built cloud model (OmniCloudMask).

---

## 📊 **Data Exploration**

- **Source:** Maxar Open Data, served through a public STAC catalog. Each scene has a visual RGB GeoTIFF and, for about 10% of scenes, a Maxar cloud mask.
- **Mask values:** 0 = no-data, 1 = clear, 2 = cloud, 3 = shadow. We scored cloud vs. not-cloud, counted shadow as not-cloud, and left no-data out.
- **Scenes:** `scripts/scene_finder.py` walked the catalog to find cloudy scenes that have a Maxar cloud mask. The list in `data/labeled_scenes.csv` covers 8 events: Cyclone Chido, Hurricane Maria, Hurricane Helene, Hurricane Milton, Cyclone Emnati, the Ghana explosion, South Africa flooding, and the Tonga volcano.
- **Grids:** masks are 2176 × 2176 px. Images were resampled to the mask grid, and scenes were split into tiles for scoring.

**Challenges and assumptions**
- Maxar's masks are made by Maxar's own model, not by hand. Our scores measure agreement with Maxar's masks, not true ground truth.
- 10 South Africa scenes (capture `10200100C3078400`) have single-band images and failed in our OmniCloudMask run, so 538 scenes were scored for OMCM.
- Many scenes are mostly no-data with a thin strip of image, which makes their scores noisy.

---

## 🧠 **Model Development**

| Method | Type | How it works |
|--------|------|--------------|
| RGB threshold | Classical | Cloud = bright and low saturation. Thresholds tuned with a sweep. |
| Dark Channel Prior (DCP) | Classical | Based on the dark channel prior from He et al. (2009), a haze cue. |
| Haze Optimized Transform (HOT) | Classical | Distance from a clear-sky line in blue vs. red. Threshold −0.08. |
| SAM (zero-shot) | Foundation model | SAM finds regions; a region counts as cloud if mean brightness > 0.5 and saturation < 0.2. |
| OmniCloudMask (OMCM) | Pretrained cloud model | Predicts thick and thin cloud from Red, Green, and Near-Infrared bands. |

- **One pipeline for all methods:** `src/methods/registry.py` wraps each method into the same `detect(image) -> mask` shape, and `scripts/run_baselines.py` runs any method over every scene and scores each tile with the shared `evaluate()`.
- **OMCM inputs:** OMCM needs Near-Infrared, which the visual images don't have, so it reads the multispectral (`-ms`) file, resampled to 10 m, and runs once per scene before the mask is split into tiles.
- **No training:** every method is either rule-based or used as a pretrained model with no fine-tuning.
- **Metrics:** precision, recall, and F1 for the cloud class, averaged over tiles.

---

## 📈 **Results & Key Findings**

**Overall scores (tile mean, vs. Maxar cloud masks)**

RGB, DCP, HOT and SAM scores are from `results/summary_by_event.csv` on `main`. OmniCloudMask scores are from our OMCM run (`omcm_summary_by_event.csv`, 538 scenes).

| Method | Precision | Recall | F1 |
|--------|-----------|--------|----|
| OmniCloudMask | 0.80 | 0.83 | **0.80** |
| RGB threshold | 0.80 | 0.52 | 0.59 |
| HOT | 0.50 | 0.87 | 0.58 |
| DCP | 0.85 | 0.38 | 0.48 |
| SAM (zero-shot) | 0.70 | 0.42 | 0.46 |

**OMCM vs. RGB F1 by event**

| Event | OMCM | RGB |
|-------|------|-----|
| Cyclone Chido | 0.93 | 0.67 |
| Hurricane Maria | 0.72 | 0.51 |
| Hurricane Helene | 0.78 | 0.50 |
| Hurricane Milton | 0.66 | 0.44 |
| Cyclone Emnati | 0.80 | 0.63 |
| Ghana explosion | 0.82 | 0.70 |
| South Africa flooding | 0.74 | 0.33 |
| Tonga volcano | 0.85 | 0.62 |

**Key findings**
- OMCM was the best method overall and in every event.
- RGB and DCP are precise but miss thin and broken cloud.
- HOT catches almost all cloud but also flags a lot of clear ground.
- SAM scored below the simple RGB rule. SAM wasn't trained to find clouds, which may be why the purpose-built model did better.

**Error analysis (3 full scenes)**

These scores use a different method from the tables above: all pixels in the whole scene pooled together, not averaged over tiles. SAM was not included.

| Scene | OMCM | RGB | HOT | DCP |
|-------|------|-----|-----|-----|
| Cyclone Emnati, full scene (thick cloud) | 0.95 | 0.90 | 0.55 | 0.83 |
| Hurricane Milton, full scene (broken cloud) | 0.79 | 0.12 | 0.35 | 0.03 |
| South Africa flooding, full scene (thin cloud over a town) | 0.89 | 0.42 | 0.38 | 0.02 |

- On the thick-cloud scene, every method except HOT scored F1 0.83 or higher. The gap opens on broken and thin cloud.
- In the scenes we looked at, OMCM drew cloud wider than Maxar's mask, likely because it also marks thin cloud and small broken clouds. Some of this "error" may be Maxar's mask missing thin cloud.
- In one South Africa scene, OMCM may be flagging bright bare soil and rooftops as cloud. This came from one small preview and needs more checking.
- The worst tile scores come from scenes that are mostly no-data with a thin strip of image.
- Whole-scene scores were higher than tile-mean scores for the same scenes. Averaging over small tiles may be part of the reason, but we have not tested this.

---

## 🚀 **Next Steps**

**Limitations**
- Maxar's masks are model-made, so our scores show agreement with Maxar's model, not true accuracy.
- OMCM used Near-Infrared; the other methods only had RGB.
- We did not check that the `-ms` grid lines up exactly with the mask grid (nearest-neighbour resampling).
- The HOT threshold was tuned on about 100 of the same scenes we scored, so its score may be slightly high.
- 10 single-band South Africa scenes could not be scored.
- We found no smoke scenes and did not search for snow, so those cases are untested.
- Our thresholds were tuned on the same scenes we scored, which can make scores look better than they would on new images.
- Our error analysis looked closely at only about 7 scenes.
- We scored cloud only, not cloud shadow.

**With more time**
- Split scenes into a tuning set and a held-out test set before tuning, and report scores only on the held-out set.
- Hand-label a small set of tiles to check Maxar's masks.
- Report scores with and without mostly-no-data scenes.
- Compare tile-mean and whole-scene scoring on all scenes.
- Find and test smoke, snow, and bright-desert scenes.
- Try SAM with Near-Infrared, or fine-tune a cloud model on Maxar imagery.
- Tune DCP and try combining RGB and HOT.

---

## 📝 **License**

This project is licensed under the MIT License. See [LICENSE](LICENSE).

---

## 📄 **References**

**Methods we built or used**
- He, K., Sun, J., & Tang, X. (2009). Single image haze removal using dark channel prior. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 1956–1963. https://doi.org/10.1109/CVPR.2009.5206515
- Zhang, Y., Guindon, B., & Cihlar, J. (2002). An image transform to characterize and compensate for spatial variations in thin cloud contamination of Landsat images. *Remote Sensing of Environment*, 82(2–3), 173–187. https://doi.org/10.1016/S0034-4257(02)00034-2
- Zhang, Q., & Xiao, C. (2014). Cloud detection of RGB color aerial photographs by progressive refinement scheme. *IEEE Transactions on Geoscience and Remote Sensing*, 52(11), 7264–7275. https://doi.org/10.1109/TGRS.2014.2310240
- Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., Xiao, T., Whitehead, S., Berg, A. C., Lo, W.-Y., Dollár, P., & Girshick, R. (2023). Segment Anything. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 4015–4026.
- Ren, S., Luzi, F., Lahrichi, S., Kassaw, K., Collins, L. M., Bradbury, K., & Malof, J. M. (2024). Segment anything, from space? *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 8340–8350. https://doi.org/10.1109/WACV57701.2024.00817
- Wright, N., Duncan, J. M. A., Callow, J. N., Thompson, S. E., & George, R. J. (2025). Training sensor-agnostic deep learning models for remote sensing: Achieving state-of-the-art cloud and cloud shadow identification with OmniCloudMask. *Remote Sensing of Environment*, 322, 114694. https://doi.org/10.1016/j.rse.2025.114694

**Background**
- Mahajan, S., & Fataniya, B. (2020). Cloud detection methodologies: Variants and development—a review. *Complex & Intelligent Systems*, 6(2), 251–261. https://doi.org/10.1007/s40747-019-00128-0

**Data and software**
- Maxar Open Data Program (now run by Vantor): https://www.maxar.com/open-data
- OmniCloudMask Python library: https://github.com/DPIRD-DMA/OmniCloudMask
- btt_cloud_mask_example (reference cloud masks for Maxar Open Data images): https://github.com/jeckseveg/btt_cloud_mask_example

---

## 🙏 **Acknowledgements**
- **Pradumna Gautam**, our AI Studio Coach, for keeping the project moving, answering our technical questions, and helping with logistics and company questions.
- **Nicholas**, our Challenge Advisor and an engineer at Ursa Space Systems, for guiding our work and keeping us on track as we presented our findings.
- **Johan**, our mentor, for advice on professional development and the job market.
- **Ursa Space Systems** for hosting this project, and **Break Through Tech AI Studio** for the program.
