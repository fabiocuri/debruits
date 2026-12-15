#!/bin/bash
# Run the pix2pix GAN pipeline locally.
# Place training images in gan/data/train/ and test images in gan/data/test/ first.
# Args: <mode> <dataset> <input_filter> <target_filter> <learning_rate>

set -e

python3 -m venv venv
source venv/bin/activate
pip install -r requirements_gan.txt

# 1. Preprocess - apply filters and save paired .npz datasets
python src/preprocess.py local art special-input original 0.01

# 2. Train - saves models to data/model/ and evolution frames to data/evolution_gan/
python src/train_gan.py local art special-input original 0.01

# 3. Post-process evolution frames (blur, histogram eq, resize)
python src/superresolution.py data/evolution_gan

# 4. Compile into video
python src/create_video.py local data/super_resolution x x x x
