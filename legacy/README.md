# Legacy - Generative AI Experiments

Two independent ML experiments for generating synthetic images from the DE BRUITS photographic archive. Neither is integrated with the current Flask application - they are standalone research pipelines.

## Overview

| Folder | Model | Framework | Purpose |
|--------|-------|-----------|---------|
| `can/` | Wasserstein GAN | TensorFlow 1.14 / Python 3.7 | Generate abstract art from training photos |
| `gan/` | pix2pix (U-Net GAN) | TensorFlow 2.15 / Python 3.x | Image-to-image translation with artistic filters |

---

## `can/` - Wasserstein Creative GAN

A deep convolutional GAN with Wasserstein loss + gradient penalty. Trains on 128x128 JPEG images and generates synthetic art images.

### Scripts

| File | Purpose |
|------|---------|
| `src/main.py` | Entry point - parses flags and launches training |
| `src/cgan.py` | `CGAN` class: generator (deconvnet) + discriminator (strided convnet), Wasserstein loss |
| `src/util.py` | Helpers: image normalization, resizing, shuffling, saving outputs |

### How to run

From the `can/` directory:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements_can.txt

# Put training images (JPEGs) in can/new_data/, then:
python3 src/main.py
```

### Key flags (edit defaults in `src/main.py`)

| Flag | Default | Description |
|------|---------|-------------|
| `--epochs` | 100 | Training epochs |
| `--image_size` | 128 | Input image size in pixels |
| `--batch_size` | 64 | Batch size |
| `--z_dim` | 128 | Noise vector dimension |
| `--learning_rate` | 0.0001 | Adam learning rate |
| `--checkpoint_dir` | `checkpoint/` | Where to save checkpoints |

### Output

| Path | Contents |
|------|---------|
| `fake_art/` | Generated images saved every epoch |
| `checkpoint/` | Model checkpoints |
| `logs/` | TensorBoard summaries |

---

## `gan/` - pix2pix Image-to-Image GAN

A U-Net generator (encoder-decoder with skip connections, residual blocks) paired with a PatchGAN discriminator. Trained on input/target image pairs derived by applying different artistic filters to the same source image. Supports two execution modes: `local` (files on disk) and `jenkins` (MongoDB/GridFS).

### Scripts

| File | Purpose |
|------|---------|
| `src/preprocess.py` | Loads images, applies input/target filters, saves paired arrays to `.npz` |
| `src/train_gan.py` | Trains the pix2pix GAN; saves models and evolution frames |
| `src/superresolution.py` | Post-processes output images: Gaussian blur, histogram equalization, resize |
| `src/create_video.py` | Assembles evolution frames into an MP4 video |
| `src/inference.py` | Runs saved generator on the test set |
| `src/image.py` | `ImageClass`: resize + apply artistic filters (see filter list below) |
| `src/mongodb_lib.py` | MongoDB/GridFS helpers for `jenkins` mode |
| `src/encode_images.py` | (Jenkins only) Uploads local images to MongoDB |
| `src/split_video.py` | Splits a video file into PNG frames |
| `src/remove_background.py` | Removes background from frames using `rembg` |
| `src/overlap_results.py` | Randomly blends images from two inference runs |

### How to run (local mode)

From the `gan/` directory:

```bash
# 1. Set up environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements_gan.txt

# 2. Put source images in:
#    data/train/   (training images)
#    data/test/    (test images)

# 3. Preprocess - creates paired .npz datasets
python src/preprocess.py local art special-input original 0.01

# 4. Train - saves models and evolution frames
python src/train_gan.py local art special-input original 0.01

# 5. Post-process evolution frames
python src/superresolution.py data/evolution_gan

# 6. Compile into video
python src/create_video.py local data/super_resolution x x x x
```

### CLI arguments

All main scripts (`preprocess.py`, `train_gan.py`, `inference.py`, `create_video.py`) take:

```
python src/<script>.py <MODE> <DATASET> <INPUT_FILTER> <TARGET_FILTER> <LEARNING_RATE>
```

| Argument | Description |
|----------|-------------|
| `MODE` | `local` (disk) or `jenkins` (MongoDB) |
| `DATASET` | Output file prefix, e.g. `art` |
| `INPUT_FILTER` | Filter for source images |
| `TARGET_FILTER` | Filter for target images |
| `LEARNING_RATE` | Adam learning rate, e.g. `0.01` |

**Available filters** (defined in `src/image.py`):

| Filter | Effect |
|--------|--------|
| `original` | No transformation |
| `slic-N` | SLIC superpixel segmentation with N segments |
| `solarize` | Solarize at threshold 130 |
| `color` | BGR to HSV color space |
| `gaussian` | Laplace edge filter |
| `edges` | Canny edge detection |
| `blur` | Box blur |
| `sharpen` | Sharpening kernel |
| `special-input` | Box blur + Laplace |
| `special-target` | Bitwise invert + box blur |

### Output directories

| Path | Contents |
|------|---------|
| `data/train/`, `data/test/` | Input images |
| `data/<DATASET>_*_preprocessed_*.npz` | Preprocessed paired arrays |
| `data/evolution_gan/` | Test frames saved every 10 training steps |
| `data/super_resolution/` | Post-processed evolution frames |
| `data/model/` | Saved Keras models (`.h5`) |
| `data/videos/` | Compiled MP4 videos |
| `frames/` | Frames extracted by `split_video.py` |

### Jenkins / MongoDB mode

Set credentials and cluster details in `config_pipeline.yaml`. The `jenkins` mode replaces all file I/O with MongoDB GridFS calls, used for CI/CD pipeline deployments. `encode_images.py` must be run first to upload training images to GridFS.
