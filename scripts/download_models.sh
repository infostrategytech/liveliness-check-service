#!/usr/bin/env bash

set -euo pipefail

# Run relative to the repository, not the caller's working directory.
cd "$(dirname "$0")/.."

mkdir -p models

# Download the short-range face detector.
FACE_DETECTOR_URL="https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"

# Download the face landmarker.
FACE_LANDMARKER_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"

echo "Downloading BlazeFace model..."

curl -fL "$FACE_DETECTOR_URL" \
    -o models/face_detector.tflite

echo "Downloading Face Landmarker model..."

curl -fL "$FACE_LANDMARKER_URL" \
    -o models/face_landmarker.task

echo "Model downloads completed successfully."

ls -lh models/

echo "Model checksums:"

sha256sum models/face_detector.tflite \
          models/face_landmarker.task