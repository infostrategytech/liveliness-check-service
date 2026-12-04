// Loads MediaPipe models and exposes face pose and centering checks.

import { FaceLandmarker, FaceDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
import { appState, dom, setStatus } from "./state.js";

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";

export let videoLandmarker = null;
export let imageDetector = null;
export let activeDelegate = "GPU";

async function createLandmarkerWithFallback(fileset, cfg) {
  for (const delegate of ["GPU", "CPU"]) {
    try {
      const instance = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "/models/face_landmarker.task", delegate },
        runningMode: "VIDEO",
        numFaces: 2,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: false,
        minFaceDetectionConfidence: cfg.confidence ?? 0.5,
        minFacePresenceConfidence: cfg.presence_confidence ?? 0.5,
        minTrackingConfidence: cfg.tracking_confidence ?? 0.5,
      });
      activeDelegate = delegate;
      return instance;
    } catch { /* try CPU fallback */ }
  }
  throw new Error("Could not initialize FaceLandmarker on GPU or CPU");
}

export async function loadDetectors() {
  try {
    const fileset = await FilesetResolver.forVisionTasks(WASM_ROOT);
    videoLandmarker = await createLandmarkerWithFallback(fileset, appState.config);
    imageDetector = await FaceDetector.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: "/models/face_detector.tflite", delegate: activeDelegate },
      runningMode: "IMAGE",
      minDetectionConfidence: appState.config.confidence ?? 0.5,
    });
    dom.stats.innerHTML = dom.stats.innerHTML.replace("loading...", `MediaPipe Landmarker (${activeDelegate})`);
  } catch (e) {
    videoLandmarker = null;
    imageDetector = null;
    dom.stats.innerHTML = dom.stats.innerHTML.replace("loading...", "unavailable");
    setStatus("Tracker error: " + e.message);
  }
}

export function closeDetectors() {
  videoLandmarker?.close();
  imageDetector?.close();
  videoLandmarker = null;
  imageDetector = null;
}

export function extractFaceMetrics(landmarks, blendshapes, width, height) {
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (const pt of landmarks) {
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }
  const box = {
    originX: minX * width,
    originY: minY * height,
    width: Math.max(1, (maxX - minX) * width),
    height: Math.max(1, (maxY - minY) * height),
  };

  // Negative yaw means the face turns left; positive yaw means right.
  const nose = landmarks[1], rightCheek = landmarks[234], leftCheek = landmarks[454];
  const dR = Math.max(0, nose.x - rightCheek.x);
  const dL = Math.max(0, leftCheek.x - nose.x);
  const yaw = ((dL - dR) / Math.max(1e-4, dL + dR)) * 55.0;

  // Positive pitch is upward; negative pitch is downward.
  const forehead = landmarks[10], chin = landmarks[152];
  const dUp = Math.max(0, nose.y - forehead.y);
  const dDown = Math.max(0, chin.y - nose.y);
  const rawPitch = ((dDown / Math.max(1e-4, dUp + dDown)) - 0.44) * 95.0;

  const cats = {};
  if (blendshapes?.categories) {
    for (const c of blendshapes.categories) cats[c.categoryName] = c.score;
  }
  return {
    box,
    yaw,
    rawPitch,
    smile: 0.5 * ((cats.mouthSmileLeft || 0) + (cats.mouthSmileRight || 0)),
    blink: 0.5 * ((cats.eyeBlinkLeft || 0) + (cats.eyeBlinkRight || 0)),
    jaw_open: cats.jawOpen || 0,
  };
}

// Keeps the distance and centering guidance consistent across screen sizes.
export function positioningIssue(box, frameW, frameH) {
  const widthRatio = box.width / Math.max(1, frameW);
  if (widthRatio < 0.20) return "Move closer.";
  if (widthRatio > 0.65) return "Move back slightly.";
  const cx = (box.originX + box.width / 2) / Math.max(1, frameW);
  const cy = (box.originY + box.height / 2) / Math.max(1, frameH);
  if (Math.abs(cx - 0.5) > 0.16 || Math.abs(cy - 0.5) > 0.18) {
    return "Centre your face in the frame.";
  }
  return null;
}

export function drawOverlay(metrics, nFaces, occluded, paused, margin) {
  const { octx, overlay } = dom;
  const w = overlay.width, h = overlay.height;
  octx.clearRect(0, 0, w, h);

  const mode = !metrics ? "idle" : (occluded || nFaces > 1 || paused) ? "warn" : "ok";
  octx.save();
  octx.strokeStyle = mode === "ok" ? "rgba(76,195,138,0.85)" : mode === "warn" ? "rgba(251,146,60,0.92)" : "rgba(255,255,255,0.55)";
  octx.lineWidth = 3;
  octx.setLineDash([8, 6]);
  octx.beginPath();
  octx.ellipse(w / 2, h / 2, w * 0.24, h * 0.37, 0, 0, Math.PI * 2);
  octx.stroke();
  octx.restore();

  if (metrics) {
    const b = metrics.box;
    const cx = b.originX + b.width / 2, cy = b.originY + b.height / 2 - 0.06 * b.height;
    const s = Math.max(b.width, b.height) * margin;
    octx.strokeStyle = (occluded || paused) ? "#fb923c" : "#4cc38a";
    octx.lineWidth = Math.max(2, w / 260);
    octx.strokeRect(cx - s / 2, cy - s / 2, s, s);
  }
}
