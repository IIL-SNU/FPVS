# Fourier Ptychographic Virtual Staining (FPVS)

Inference code for **Semi-supervised virtual staining using learned-illumination Fourier ptychography for high-speed label-free histopathology**, *Journal of Physics: Photonics* 8, 015025 (2026).

[[Paper]](https://doi.org/10.1088/2515-7647/ae270f)

[Kyung Chul Lee](https://kyungchullee.com/)<sup>1,2,3,5</sup>, Hyesuk Chae<sup>2</sup>, Jongho Kim<sup>1</sup>, Lucas Kreiss<sup>3,4</sup>, Hyeongyu Kim<sup>2</sup>, Yong Guk Kang<sup>1</sup>, Kevin C. Zhou<sup>3,5</sup>, Amey Chaware<sup>3</sup>, Kanghyun Kim<sup>3</sup>, Shiqi Xu<sup>3</sup>, Suki Kang<sup>2</sup>, Geunbae Bang<sup>2</sup>, Nam Hoon Cho<sup>2</sup>, Dosik Hwang<sup>2</sup>, Roarke Horstmeyer<sup>3</sup>, [Seung Ah Lee](https://imaging.snu.ac.kr/home)<sup>1</sup>

<sup>1</sup> Seoul National University, <sup>2</sup> Yonsei University, <sup>3</sup> Duke University, <sup>4</sup> Friedrich-Alexander University (FAU), <sup>5</sup> University of Michigan

## Overview

FPVS turns label-free tissue images into virtually stained images in two stages:

1. **Phase reconstruction:** a learned illumination layer compresses 193 single-LED images into 16 multiplexed measurements, and an RCAN-based network reconstructs high-resolution phase from them.
2. **Virtual staining:** a U-Net converts phase into an RGB stain. It learns color from stained tissue, while a feature-matching loss on unpaired unstained tissue helps it generalize to label-free slides.

## Structure

```
inference.py    phase reconstruction and virtual staining
models.py       network definitions
dataset.py      .mat tile loader
utils.py        normalization, quantization, LED plots
matlab/         dataset preparation
data/           two sample tiles (phase only, no RGB stain label)
```

## Installation

```bash
git clone https://github.com/IIL-SNU/FPVS.git
cd FPVS
pip install -r requirements.txt
```

## Data

Each tile is a `.mat` file containing:

| Variable | Shape | Description |
|---|---|---|
| `data` | 200 × 200 × 193 | raw images, one per LED |
| `obj` | 600 × 600 × 8 | channel 5: reference phase (channels 1–3 hold the RGB stain for stained tissue) |
| `cropR` | 193 × 4 | Fourier-space crop of each LED (not used by the networks) |

Use `matlab/prepare_dataset.m` to create tiles from raw FPM stacks and their reconstructions. The reference phase in `obj` is only used to compute the reported metrics.

The full dataset is available from the corresponding authors upon reasonable request.

## Inference

```bash
python inference.py --data-dirs data --recon-weights <recon.pth> --stain-weights <stain.pth>
```

The default network uses 16 illumination patterns (3 bright-field, 13 dark-field). Stained images, phase images and LED patterns are saved to `results/`.

## Citation

```bibtex
@article{lee2026fpvs,
  title   = {Semi-supervised virtual staining using learned-illumination {Fourier} ptychography for high-speed label-free histopathology},
  author  = {Lee, Kyung Chul and Chae, Hyesuk and Kim, Jongho and Kreiss, Lucas and Kim, Hyeongyu and Kang, Yong Guk and Zhou, Kevin C. and Chaware, Amey and Kim, Kanghyun and Xu, Shiqi and Kang, Suki and Bang, Geunbae and Cho, Nam Hoon and Hwang, Dosik and Horstmeyer, Roarke and Lee, Seung Ah},
  journal = {Journal of Physics: Photonics},
  volume  = {8},
  number  = {1},
  pages   = {015025},
  year    = {2026},
  doi     = {10.1088/2515-7647/ae270f}
}
```

## License

[MIT](LICENSE)
