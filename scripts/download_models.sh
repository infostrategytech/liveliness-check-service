#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p models

# MediaPipe models (Apache-2.0)
FACE_DETECTOR_URL="https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
FACE_LANDMARKER_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"

# Passive Anti-Spoofing MiniFASNet ensemble (Apache-2.0, Silent-Face-Anti-Spoofing)
PAD_V2_URL="https://huggingface.co/yakhyo/uniface-weights/resolve/main/minifasnet_v2.onnx"
PAD_V1SE_URL="https://huggingface.co/yakhyo/uniface-weights/resolve/main/minifasnet_v1se.onnx"

echo "Downloading BlazeFace detector..."
curl -fL "$FACE_DETECTOR_URL" -o models/face_detector.tflite

echo "Downloading MediaPipe Face Landmarker..."
curl -fL "$FACE_LANDMARKER_URL" -o models/face_landmarker.task

echo "Downloading MiniFASNetV2 (2.7x Passive PAD, Apache-2.0)..."
curl -fL "$PAD_V2_URL" -o models/minifasnet_v2.onnx

echo "Downloading MiniFASNetV1SE (4.0x Passive PAD, Apache-2.0)..."
curl -fL "$PAD_V1SE_URL" -o models/minifasnet_v1se.onnx

echo "Model downloads completed."
ls -lh models/
