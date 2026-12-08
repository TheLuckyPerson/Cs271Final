# Art Dataset (AI and Human Art)

This is data merger repo, merges two datasets, AI-ArtBench Dataset and a subset of ARIA dataset, and creates a larger art dataset organized by generative model architecture families, 
with all images standardized to 512×512 PNG RGB.
The resulted dataset contains a total Images of 250,987.

## Overview

**This repo does the following:**
- Reads raw AI-ArtBench and ARIA datasets
- Resizes all images to 512×512 pixels
- Skip if and image smaller than 100px
- Converts to PNG RGB format
- Organizes by architecture family
- Generates comprehensive metadata csv




## Source Datasets

### AI-ArtBench
- **Content**: Classical fine art across 10 art styles
- **AI Models**:
  - Latent Diffusion (original LDM)
  - Stable Diffusion (improved LDM)
- **Styles**: art_nouveau, baroque, expressionism, impressionism, post_impressionism, realism, renaissance, romanticism, surrealism, ukiyo-e
- **Splits**: train + test

### ARIA (Filtered)
- **Content**: Art and Pixiv categories only
- **AI Models**:
  - DreamStudio (Stable Diffusion variant)
  - StarryAI (Stable Diffusion fine-tuned)
  - DALL-E (OpenAI - different architecture)
  - Midjourney (Proprietary architecture)
- **Human Art**: Mixed styles (art + pixiv)





## Quick Start


### Prerequisites

```bash
pip install pillow tqdm
```

### 1. Download Datasets

**ARIA:**
- Download from: https://kansas-my.sharepoint.com/:f:/g/personal/y844l178_home_ku_edu/EsbfHWbpRGZIrka8U53CyVEBqxJZA1IwKXRx1pSejuMffA?e=o2f0eD
- Extract to: `data/raw/ARIA`
- **Filter** to keep only art + pixiv categories

**AI-ArtBench:**
- Download from: https://www.kaggle.com/datasets/ravidussilva/real-ai-art
- Extract to: `data/raw/AI-ArtBench`

### 2. Run the Merge

**Option A: Simple runner**
```bash
python src/run_merge.py
```

**Option B: Main script (with confirmation)**
```bash
python src/merge_architecture_families.py
```





## Dataset Output Structure

### Directory Layout

```

data/art_dataset/
├── real/
│   ├── classical_art/           # AI-ArtBench human-created artworks (~60k images)
│   │   ├── 0_000001.png
│   │   └── ...
│   ├── general_art/             # ARIA art category - contemporary diverse art styles (~5k images)
│   │   ├── 0_000001.png
│   │   └── ...
│   └── illustrations/           # ARIA pixiv category - anime/manga style digital illustrations (~3k images)
│       ├── 0_000001.png
│       └── ...
├── fake/
│   ├── latent_diffusion/
│   │   ├── original_ldm/        # AI-ArtBench Original LDM (~62k images)
│   │   │   ├── 1_000001.png
│   │   │   └── ...
│   │   ├── stable_diffusion/    # AI-ArtBench Stable Diffusion (~63k images)
│   │   │   ├── 1_000001.png
│   │   │   └── ...
│   │   ├── dreamstudio/         # ARIA - SD variant (~18k images)
│   │   │   ├── 1_000001.png
│   │   │   └── ...
│   │   └── starryai/            # ARIA - SD fine-tuned (~13k images)
│   │       ├── 1_000001.png
│   │       └── ...
│   ├── dalle/                   # ARIA - OpenAI DALL-E (~15k images)
│   │   ├── 1_000001.png
│   │   └── ...
│   └── midjourney/              # ARIA - Proprietary architecture (~21k images)
│       ├── 1_000001.png
│       └── ...
├── metadata.csv
└── merge_statistics.json


```




## Dataset Summary

**Total Images: 250,987**

#### Real Images (68,050 total - 27%)
- **Classical Art**: 60,000 images (from AI-ArtBench)
- **General Art**: 5,237 images (from ARIA art category)
- **Illustrations**: 2,813 images (from ARIA pixiv category - anime/manga style)

#### Fake Images (182,937 total - 73%)

**Latent Diffusion Family** (153,578 images):
- **Original LDM**: 62,092 images
- **Stable Diffusion**: 62,923 images
- **DreamStudio**: 15,635 images (SD variant)
- **StarryAI**: 12,928 images (SD fine-tuned)

**Alternative Architectures** (29,359 images):
- **DALL-E**: 14,976 images
- **Midjourney**: 14,383 images





## Organization by Architecture

Groups models by their underlying architectures:

**Latent Diffusion Family:**
- Original LDM (CompVis)
- Stable Diffusion (improved LDM)
- DreamStudio (commercial SD variant)
- StarryAI (fine-tuned SD)

**Alternative Architectures:**
- DALL-E (OpenAI autoregressive)
- Midjourney (proprietary)

**Human Art:**
- Classical (curated historical artworks)
- General (contemporary art platforms)
- Illustrations (anime/manga style)


## File Naming Convention

All files use a simple prefix + counter naming scheme to avoid Windows path length issues:

- **Real images (human art)**: `0_000001.png`, `0_000002.png`, etc.
- **Fake images (AI-generated)**: `1_000001.png`, `1_000002.png`, etc.




## Reference

### AI-ArtBench

This dataset was originally created for the study "ArtBrain: An Explainable end-to-end Toolkit for Classification and Attribution of AI-Generated Art and Style" by Silva et al.
```
Silva et al. (2024) 'ArtBrain: An Explainable end-to-end Toolkit for Classification and Attribution of AI-Generated Art and Style', arXiv. Available at: https://doi.org/10.48550/arXiv.2412.01512
```

### ARIA (Art subset)
This dataset is part of this paper: The Adversarial AI-Art: Understanding, Generation, Detection, and Benchmarking by Li, Y. et al.
```
Li, Y. et al. (2024)  'The Adversarial AI-Art: Understanding, Generation, Detection, and Benchmarking', arXiv. Available at: https://arxiv.org/abs/2404.14581
```
