#!/usr/bin/env bash

set -euo pipefail

# Run from the project directory regardless of the caller's location.
cd "$(dirname "$0")"

echo "Installing system dependencies..."

sudo apt-get update

sudo apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    libgl1 \
    libgles2 \
    libegl1 \
    libglib2.0-0t64 \
    libgomp1 \
    curl \
    git \
    ffmpeg

echo "Setting up Python virtual environment..."

if [ ! -d "venv" ]; then
    python3 -m venv venv
fi

source venv/bin/activate

echo "Upgrading Python installation tools..."

python -m pip install --upgrade pip setuptools wheel

echo "Installing Python dependencies..."

python -m pip install -r requirements.txt

echo "Checking dependency compatibility..."

python -m pip check

echo "Verifying installations..."

python -c "
import cv2
import mediapipe
import numpy

print('OpenCV:', cv2.__version__)
print('MediaPipe:', mediapipe.__version__)
print('NumPy:', numpy.__version__)
print('All core dependencies imported successfully.')
"

echo "Setup completed successfully."