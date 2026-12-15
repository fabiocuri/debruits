#!/bin/bash
# Run the Creative GAN locally.
# Place training images (JPEGs) in can/new_data/ before running.

set -e

python3 -m venv venv
source venv/bin/activate
pip install -r requirements_can.txt

python3 src/main.py
