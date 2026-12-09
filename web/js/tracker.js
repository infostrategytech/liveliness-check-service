import { FaceLandmarker, FaceDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
import { appState, dom, IS_MOBILE, setStatus } from "./state.js";
import { challengePose, POSITIONING_DEFAULTS, positioningGuidance } from "./rules.js";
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

// Light smoothing of the pose so the hold check does not flicker on single-frame jitter (~1 frame of lag).
let smoothed = null;
export function resetPoseSmoothing() { smoothed = null; }
function smooth(p) {
  if (!smoothed) smoothed = { ...p };
  else for (const k of ["yaw", "pitch"]) smoothed[k] = 0.55 * p[k] + 0.45 * smoothed[k];
  return smoothed;
}

export function extractFaceMetrics(landmarks, blendshapes, width, height, matrix = null) {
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

  // Head pose from MediaPipe's transformation matrix with the server's own formula (rules.js challengePose):
  // yaw < 0 when the user turns to their own left, pitch > 0 when they look up. The old landmark-ratio estimate
  // stays only as a fallback; it read pitch at about a third of the real angle.
  let pose = matrix ? challengePose(matrix.data || matrix) : null;
  if (!pose) {
    const nose = landmarks[1], rightCheek = landmarks[234], leftCheek = landmarks[454];
    const dR = Math.max(0, nose.x - rightCheek.x), dL = Math.max(0, leftCheek.x - nose.x);
    const forehead = landmarks[10], chin = landmarks[152];
    const dUp = Math.max(0, nose.y - forehead.y), dDown = Math.max(0, chin.y - nose.y);
    pose = { yaw: ((dL - dR) / Math.max(1e-4, dL + dR)) * 55.0, pitch: ((dDown / Math.max(1e-4, dUp + dDown)) - 0.44) * 95.0 };
  }
  const { yaw, pitch: rawPitch } = smooth(pose);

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

/** Server positioning rule (rules.js, thresholds from /config.json) applied to the landmark box, plus a nudge to
 *  fill the oval: the server accepts faces from 25% of the short side, but bigger faces give better captures. */
export function positioningIssue(box, frameW, frameH) {
  const { rx } = ovalGeometry(frameW, frameH);
  if (frameW && frameH && box.width < rx * 2 * 0.62) return "Move closer to fill the oval.";
  return positioningGuidance({ x: box.originX, y: box.originY, width: box.width, height: box.height }, frameW, frameH,
                             { ...POSITIONING_DEFAULTS, ...(appState.config.positioning || {}) });
}
