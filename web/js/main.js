import { $, appState, applyThresholds, clearBars, dom, loadRuntimeConfigAndThresholds, resetOcclusionFlags, say, setStatus, updateFlags } from "./state.js";
import { activeDelegate, closeDetectors, extractFaceMetrics, imageDetector, loadDetectors, nextTimestamp, noteDetection, positioningIssue, resetPoseSmoothing, resetWatchdog, videoLandmarker } from "./tracker.js";
import { attachStream, openCamera, populateCameraPicker, rememberCamera } from "./camera.js";
import { drawGuide } from "./guide.js";
import { analyzeWithBackend, assessBrowserQuality, checkBackendHealth, drawFaceCrop, loadBrowserModel, onnxSession, toTensor } from "./occlusion.js";
import { advanceLiveness, beginLivenessSession, liveness, resetLiveness, setChallengePaused } from "./challenge.js";
import { clearPadBar, padState, pollLivePad } from "./passive.js";

const ARROWS = { TURN_LEFT: "left", TURN_RIGHT: "right", NOD_UP: "up" };
let lastMetrics = null, lastFaces = 0;

/** What the oval should show right now: colour from the current guidance, progress, and a direction arrow. */
function guideState(metrics, nFaces) {
  const L = liveness;
  const progress = L && L.phase !== "DONE" ? (parseFloat(dom.challengeProgress.style.width) || 0) / 100 : 0;
  if (L?.phase === "DONE") return { tone: L.verdictOk ? "ok" : "bad", progress: 1 };
  if (L?.phase === "PASSIVE_CHECK" || L?.phase === "VERIFYING") return { tone: "ok", busy: true };
  if (nFaces > 1) return { tone: "bad", progress: 0 };
  if (!metrics) return { tone: L ? "warn" : "idle", progress: 0 };
  if (L?.phase === "CHALLENGE") {
    const ch = L.challenges[L.stepIdx];
    const arrow = L.pausedReason || L.awaitReturn ? null : ARROWS[ch?.code] || null;
    return { tone: L.pausedReason ? "warn" : "ok", progress, arrow };
  }
  return { tone: appState.guideOk ? "ok" : "warn", progress };
}

/** Size the camera box to the camera's own shape (portrait phones, 16:9 and 4:3 webcams) so nothing is cropped
 *  and the oval is always fully visible, capped to the screen height. */
function fitStage() {
  const vw = dom.video.videoWidth, vh = dom.video.videoHeight;
  if (!vw || !vh) return;
  dom.stage.style.aspectRatio = `${vw} / ${vh}`;
  dom.stage.style.width = `min(100%, calc(72vh * ${(vw / vh).toFixed(4)}))`;
  dom.stage.style.marginInline = "auto";
}

let stream = null, rafId = null, generation = 0, lastVideoTime = -1, latestBox = null, logCount = 0;
let lastBackendAt = 0, lastQualityAt = 0, lastOccAt = 0, occBusy = false, latencyEma = null, fpsEma = null, lastFrameAt = performance.now(), faceLostAt = null;

function updateIdleBanner(metrics, nFaces, quality) {
  const posMsg = positioningIssue(metrics.box, dom.video.videoWidth, dom.video.videoHeight), f = appState.flags, qf = quality?.flags || [];
  const msg = nFaces > 1 ? "Make sure only your face is visible."
    : padState.spoofFlag ? "We couldn't verify you. Make sure you are directly in front of the camera."
    : f.covered_lower_face?.flag ? "Make sure your face is not covered."
    : f.other_occlusion?.flag ? "Make sure your face is clearly visible."
    : f.glasses?.flag ? "Glasses detected. Take off your glasses."
    : qf.includes("LOW_LIGHT") ? "Move to a well-lit area."
    : qf.includes("EXCESSIVE_BACKLIGHT") ? "Turn toward a light source."
    : qf.includes("IMAGE_BLURRY") ? "Hold still." : posMsg || (qf.includes("OVEREXPOSED") ? "Move away from direct light." : null);
  say(msg || "Looks good. Ready to capture.", !msg);
}

async function loop(token) {
  if (token !== generation || !appState.running) return;
  const now = performance.now();
  if (dom.video.readyState >= 2 && dom.video.currentTime !== lastVideoTime) {
    lastVideoTime = dom.video.currentTime;
    const w = dom.video.videoWidth, h = dom.video.videoHeight;
    if (dom.overlay.width !== w || dom.overlay.height !== h) { dom.overlay.width = w; dom.overlay.height = h; }

    let metrics = null, nFaces = 0;
    if (!videoLandmarker) {
      say("Loading face tracker...", true);
    } else {
      let res = { faceLandmarks: [] }, detectErr = false;
      try {
        res = videoLandmarker.detectForVideo(dom.video, nextTimestamp(now));
      } catch (err) {
        detectErr = true;
        console.warn("FaceLandmarker detectForVideo error:", err);
      }
      nFaces = res.faceLandmarks ? res.faceLandmarks.length : 0;
      noteDetection(nFaces, detectErr);
      let bestArea = -1;
      (res.faceLandmarks || []).forEach((lms, i) => {
        const m = extractFaceMetrics(lms, res.faceBlendshapes?.[i], w, h, res.facialTransformationMatrixes?.[i], now);
        const area = m.box.width * m.box.height;
        if (area > bestArea) { bestArea = area; metrics = m; }
      });
    }

    lastMetrics = metrics; lastFaces = nFaces;

    if (!videoLandmarker) {
      latestBox = null;
    } else if (!metrics) {
      latestBox = null; resetOcclusionFlags(); clearBars(); clearPadBar(); appState.lastQuality = null;
      if (faceLostAt === null) faceLostAt = now;
      if (now - faceLostAt >= 250) resetPoseSmoothing();
      if (liveness?.phase === "CHALLENGE") {
        // Brief grace (< 250 ms) avoids wiping an in-progress head turn on a 1-frame detector flicker.
        if (now - faceLostAt >= 250) setChallengePaused("Position your face within the frame.");
      } else {
        if (liveness?.phase === "NEUTRAL") liveness.neutralStreak = 0;
        say("Position your face within the frame.", false);
      }
    } else {
      faceLostAt = null;
      latestBox = metrics.box;
      // The 112 px crop feeds occlusion and quality only, so build it only when one of them runs this frame.
      const needCrop = !appState.lastQuality || now - lastQualityAt >= 400 || (onnxSession && now - lastOccAt >= 150);
      const cropData = needCrop ? drawFaceCrop(dom.video, metrics.box, +dom.margin.value) : null;
      if (!liveness || liveness.phase === "DONE") {
        dom.mYaw.textContent = `${metrics.yaw.toFixed(0)}°`; dom.mPitch.textContent = `${metrics.rawPitch.toFixed(0)}°`;
        dom.mSmile.textContent = `${(metrics.smile * 100).toFixed(0)}%`; dom.mBlink.textContent = `${(metrics.blink * 100).toFixed(0)}%`;
        dom.mJaw.textContent = `${(metrics.jaw_open * 100).toFixed(0)}%`;
      }
      const inChallenge = Boolean(liveness && liveness.phase !== "DONE");
      // Quality guidance runs in the browser in every mode, so it works even if the ONNX model cannot load.
      if (cropData && (!appState.lastQuality || now - lastQualityAt >= 400)) {
        appState.lastQuality = assessBrowserQuality(dom.video, cropData, metrics.box);
        lastQualityAt = now;
      }
      if (dom.inferenceMode.value === "backend") {
        if (now - lastBackendAt >= 260) { lastBackendAt = now; analyzeWithBackend(dom.video, metrics.box, nFaces, inChallenge); }
      } else if (onnxSession) {
        // Occlusion every ~150 ms, not every frame: on phones a per-frame run starves the tracker and the
        // challenge hold timing.
        // Not awaited: the tracker keeps running at camera rate while the model works.
        const occInterval = inChallenge ? 260 : 150;
        if (cropData && !occBusy && now - lastOccAt >= occInterval) {
          lastOccAt = now; occBusy = true;
          const t0 = performance.now();
          onnxSession.run({ face: toTensor(cropData) }).then(out => {
            const dt = performance.now() - t0;
            latencyEma = latencyEma === null ? dt : 0.9 * latencyEma + 0.1 * dt;
            if (token === generation) updateFlags(out[Object.keys(out)[0]].data);
          }).catch(() => {}).finally(() => { occBusy = false; });
        }
        if (!inChallenge) pollLivePad(dom.video, metrics.box, now);  // advisory bar only; the server decides
        if (!inChallenge) updateIdleBanner(metrics, nFaces, appState.lastQuality);
      }
      if (inChallenge) advanceLiveness(metrics, nFaces, appState.lastQuality);
    }

    fpsEma = fpsEma === null ? 1000 / Math.max(1, now - lastFrameAt) : 0.9 * fpsEma + 0.1 * (1000 / Math.max(1, now - lastFrameAt));
    lastFrameAt = now;
    if (dom.inferenceMode.value === "browser") {
      dom.stats.innerHTML = `Latency: ${latencyEma ? latencyEma.toFixed(1) + " ms" : "n/a"}<br>FPS: ${fpsEma.toFixed(0)}<br>Tracker: MediaPipe (${activeDelegate})`;
    }
  }
  // The guide animates every display frame (colour fades, progress, arrows), not only on new camera frames.
  if (dom.overlay.width) drawGuide(dom.octx, dom.overlay.width, dom.overlay.height, guideState(lastMetrics, lastFaces),
                                   dom.stage.classList.contains("mirror"));
  rafId = requestAnimationFrame(() => loop(token));
}

function stopCamera(msg = "Camera stopped.") {
  generation++; appState.running = false; cancelAnimationFrame(rafId);
  stream?.getTracks().forEach(t => t.stop()); stream = null; dom.video.srcObject = null;
  dom.octx.clearRect(0, 0, dom.overlay.width, dom.overlay.height);
  lastMetrics = null; lastFaces = 0;
  dom.start.textContent = "Start camera"; dom.start.classList.add("primary");
  clearPadBar(); resetLiveness(); say(msg, true);
}

async function startCamera(deviceId) {
  const token = ++generation;
  appState.lastImage = null; dom.photo.style.display = "none"; dom.video.style.display = "block"; dom.stage.classList.add("mirror");
  try {
    const acquired = await openCamera(deviceId);
    if (token !== generation) { acquired.getTracks().forEach(t => t.stop()); return; }
    stream = acquired;
    await attachStream(dom.video, stream);
    fitStage();
    dom.video.addEventListener("resize", fitStage);
    populateCameraPicker(stream).catch(() => {});
    stream.getVideoTracks().forEach(t => t.addEventListener("ended", () => { if (token === generation) stopCamera("Camera disconnected."); }));
  } catch (e) { stream?.getTracks().forEach(t => t.stop()); stream = null; setStatus(e.message); say(e.message, false); return; }
  appState.running = true; lastVideoTime = -1; latencyEma = null; fpsEma = null; lastFrameAt = performance.now();
  resetWatchdog();
  if (!videoLandmarker) loadDetectors();
  dom.start.textContent = "Stop camera"; dom.start.classList.remove("primary");
  resetOcclusionFlags(); say("Camera active.", true);
  rafId = requestAnimationFrame(() => loop(token));
}
async function runStaticImage(img) {
  const det = imageDetector ? imageDetector.detect(img).detections : [];
  const box = det.length ? det.map(d => d.boundingBox).sort((a, b) => b.width * b.height - a.width * a.height)[0]
    : { originX: img.naturalWidth * 0.15, originY: img.naturalHeight * 0.15, width: img.naturalWidth * 0.7, height: img.naturalHeight * 0.7 };
  const cropData = drawFaceCrop(img, box, +dom.margin.value);
  if (dom.inferenceMode.value === "backend") { await analyzeWithBackend(img, box, Math.max(1, det.length)); return; }
  if (!onnxSession) return;
  const out = await onnxSession.run({ face: toTensor(cropData) });
  updateFlags(out[Object.keys(out)[0]].data, 1);
  updateIdleBanner({ box }, Math.max(1, det.length), assessBrowserQuality(img, cropData, box));
}
dom.start.onclick = () => (appState.running ? stopCamera() : startCamera());
if (dom.cameraSelect) dom.cameraSelect.onchange = async () => {
  rememberCamera(dom.cameraSelect.value);
  if (appState.running) { stopCamera("Switching camera..."); await startCamera(dom.cameraSelect.value); }
};
dom.startLiveness.onclick = () => beginLivenessSession(() => startCamera(), async () => Boolean(videoLandmarker || await loadDetectors()));
dom.cancelLiveness.onclick = () => { resetLiveness("Liveness check cancelled."); say("Liveness check cancelled.", false); };
dom.margin.oninput = () => { dom.marginVal.textContent = (+dom.margin.value).toFixed(2); if (!appState.running && appState.lastImage) runStaticImage(appState.lastImage); };
dom.nframes.oninput = () => { dom.nframesVal.textContent = dom.nframes.value; };
dom.model.onchange = loadBrowserModel;
dom.inferenceMode.onchange = async () => { if (dom.inferenceMode.value === "browser") await loadBrowserModel(); else await checkBackendHealth(); };
$("presetSafe").onclick = () => applyThresholds(Object.fromEntries(appState.labels.map(l => [l, 0.5])), "Applied unified 0.50 threshold.");
$("presetJson").onclick = () => applyThresholds(appState.rawJsonThresholds, "Reloaded thresholds.json.");
dom.fileInput.onchange = () => {
  const f = dom.fileInput.files?.[0]; if (!f) return;
  if (appState.running) stopCamera();
  const img = new Image();
  img.onload = () => { Object.assign(appState, { lastImage: img }); dom.video.style.display = "none"; dom.photo.src = img.src; dom.photo.style.display = "block"; dom.stage.classList.remove("mirror"); runStaticImage(img); };
  img.src = URL.createObjectURL(f);
};
$("logBtn").onclick = () => {
  if (!appState.lastProbs) return;
  if (logCount === 0) dom.log.innerHTML = "";
  const div = document.createElement("div");
  div.textContent = `#${++logCount} [${new Date().toLocaleTimeString()}] ` + appState.labels.map((l, i) => `${l}=${(appState.lastProbs[i] * 100).toFixed(1)}%`).join("  ");
  dom.log.prepend(div);
};
$("clearLogBtn").onclick = () => { logCount = 0; dom.log.textContent = "No snapshots logged yet."; };
window.addEventListener("pagehide", () => { stopCamera(); closeDetectors(); });
await loadRuntimeConfigAndThresholds(() => { if (!appState.running && appState.lastProbs) updateFlags(appState.lastProbs, 1); });
await Promise.all([loadBrowserModel(), loadDetectors(), checkBackendHealth()]);
