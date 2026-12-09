import { FaceLandmarker, FaceDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
import { appState, dom, IS_MOBILE, setStatus } from "./state.js";
import {
  challengePose,
  challengePoseFromLandmarks,
  POSITIONING_DEFAULTS,
  positioningGuidance,
  quaternionToRotation,
  rotationToEuler,
} from "./rules.js";
import { ovalGeometry } from "./guide.js";

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";

export let videoLandmarker = null;
export let imageDetector = null;
export let activeDelegate = "GPU";
let fileset = null;

// GPU (WebGL) inference is fast on desktops but on many phones, iOS Safari in particular, it initialises fine and
// then returns no faces at all. Phones start on CPU; ?delegate=gpu|cpu overrides for testing.
function preferredDelegates() {
  const forced = new URLSearchParams(location.search).get("delegate")?.toUpperCase();
  if (forced === "GPU" || forced === "CPU") return [forced, forced === "GPU" ? "CPU" : "GPU"];
  return IS_MOBILE ? ["CPU", "GPU"] : ["GPU", "CPU"];
}

async function createLandmarkerWithFallback(fileset, cfg, order = preferredDelegates()) {
  for (const delegate of order) {
    try {
      const instance = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "/models/face_landmarker.task", delegate },
        runningMode: "VIDEO",
        numFaces: 2,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,  // head pose, computed exactly as the server does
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
    fileset = await FilesetResolver.forVisionTasks(WASM_ROOT);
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

// Watchdog: frames flowing on GPU but no face for ~3 s straight usually means a broken WebGL path, not an empty
// scene. Switch to CPU once and keep going.
let emptyFrames = 0, switching = false, lastTs = 0, gpuEverFound = false;
export async function noteDetection(nFaces) {
  if (nFaces > 0) { emptyFrames = 0; if (activeDelegate === "GPU") gpuEverFound = true; return; }
  // Once GPU has found a face it works; an empty frame after that just means nobody is in view.
  if (activeDelegate !== "GPU" || gpuEverFound || switching) return;
  if (++emptyFrames < 90 || !fileset) return;
  switching = true;
  try {
    const cpu = await createLandmarkerWithFallback(fileset, appState.config, ["CPU"]);
    videoLandmarker?.close();
    videoLandmarker = cpu;
    setStatus("No face found on GPU inference; switched the face tracker to CPU.");
    dom.stats.innerHTML = dom.stats.innerHTML.replace(/MediaPipe \(GPU\)/, "MediaPipe (CPU)");
  } catch { /* stay on GPU */ }
  finally { emptyFrames = 0; switching = false; }
}

/** detectForVideo needs strictly increasing timestamps; some mobile browsers repeat performance.now() values. */
export function nextTimestamp(now) { lastTs = Math.max(now, lastTs + 1); return lastTs; }

export function closeDetectors() {
  videoLandmarker?.close();
  imageDetector?.close();
  videoLandmarker = null;
  imageDetector = null;
}

// FPS-agnostic One-Euro filter on SO(3) unit quaternions: eliminates landmark jitter when holding still while
// keeping near-zero lag during fast head turns, with identical dynamics at 10 FPS (mobile) and 60 FPS (desktop).
const OE_MIN_CUTOFF = 1.4;
const OE_BETA = 0.06;
const OE_D_CUTOFF = 1.0;
let oeState = null;

export function resetPoseSmoothing() { oeState = null; }

function oeAlpha(cutoffHz, dtSec) {
  const tau = 1 / (2 * Math.PI * cutoffHz);
  return 1 / (1 + tau / dtSec);
}

function smoothQuaternion(q, nowMs) {
  if (!oeState || !Number.isFinite(nowMs) || nowMs <= oeState.t || (nowMs - oeState.t) > 500) {
    oeState = { q: [...q], omega: 0, t: nowMs || performance.now() };
    return oeState.q;
  }
  const dt = Math.max(1 / 120, Math.min(0.25, (nowMs - oeState.t) / 1000));
  const prev = oeState.q;
  let [w, x, y, z] = q;
  let dot = w * prev[0] + x * prev[1] + y * prev[2] + z * prev[3];
  if (dot < 0) { w = -w; x = -x; y = -y; z = -z; dot = -dot; }
  const angleDeg = 2 * Math.acos(Math.min(1, dot)) * (180 / Math.PI);
  const instOmega = angleDeg / dt;
  const aD = oeAlpha(OE_D_CUTOFF, dt);
  const omega = aD * instOmega + (1 - aD) * oeState.omega;
  const cutoff = OE_MIN_CUTOFF + OE_BETA * omega;
  const a = oeAlpha(cutoff, dt);
  let sw = (1 - a) * prev[0] + a * w;
  let sx = (1 - a) * prev[1] + a * x;
  let sy = (1 - a) * prev[2] + a * y;
  let sz = (1 - a) * prev[3] + a * z;
  const n = Math.hypot(sw, sx, sy, sz) || 1;
  sw /= n; sx /= n; sy /= n; sz /= n;
  const out = sw < 0 ? [-sw, -sx, -sy, -sz] : [sw, sx, sy, sz];
  oeState = { q: out, omega, t: nowMs };
  return out;
}

export function extractFaceMetrics(landmarks, blendshapes, width, height, matrix = null, nowMs = performance.now()) {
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

  // Camera-agnostic 3D rigid upper-face Procrustes pose (identical to server head_pose.py), with matrix and
  // landmark-ratio fallbacks only if 3D landmarks are unavailable.
  let yaw = 0, rawPitch = 0, roll = 0, q = null, rawQ = null;
  const lmPose = challengePoseFromLandmarks(landmarks, width, height);
  if (lmPose && lmPose.q) {
    rawQ = lmPose.q;
    q = smoothQuaternion(lmPose.q, nowMs);
    const R = quaternionToRotation(q);
    if (R) {
      const e = rotationToEuler(R);
      yaw = -e.yaw; rawPitch = -e.pitch; roll = e.roll;
    } else {
      yaw = lmPose.yaw; rawPitch = lmPose.pitch; roll = lmPose.roll;
    }
  } else {
    let pose = matrix ? challengePose(matrix.data || matrix) : null;
    if (!pose) {
      const nose = landmarks[1], rightCheek = landmarks[234], leftCheek = landmarks[454];
      const dR = Math.max(0, nose.x - rightCheek.x), dL = Math.max(0, leftCheek.x - nose.x);
      const forehead = landmarks[10], chin = landmarks[152];
      const dUp = Math.max(0, nose.y - forehead.y), dDown = Math.max(0, chin.y - nose.y);
      pose = { yaw: ((dL - dR) / Math.max(1e-4, dL + dR)) * 55.0, pitch: ((dDown / Math.max(1e-4, dUp + dDown)) - 0.44) * 95.0, roll: 0 };
    }
    yaw = pose.yaw; rawPitch = pose.pitch; roll = pose.roll || 0;
  }

  const cats = {};
  if (blendshapes?.categories) {
    for (const c of blendshapes.categories) cats[c.categoryName] = c.score;
  }
  return {
    box,
    yaw,
    rawPitch,
    roll,
    q,
    rawQ,
    smile: 0.5 * ((cats.mouthSmileLeft || 0) + (cats.mouthSmileRight || 0)),
    blink: 0.5 * ((cats.eyeBlinkLeft || 0) + (cats.eyeBlinkRight || 0)),
    jaw_open: cats.jawOpen || 0,
  };
}

/** Server positioning rule (rules.js, thresholds from /config.json) applied to the landmark box, plus a nudge to
 *  fill the oval: the server accepts faces from 25% of the short side, but bigger faces give better captures. */
export function positioningIssue(box, frameW, frameH) {
  const { rx } = ovalGeometry(frameW, frameH);
  if (frameW && frameH && box.width < rx * 2 * 0.62) return "Move closer to fill the oval.";
  return positioningGuidance({ x: box.originX, y: box.originY, width: box.width, height: box.height }, frameW, frameH,
                             { ...POSITIONING_DEFAULTS, ...(appState.config.positioning || {}) });
}
