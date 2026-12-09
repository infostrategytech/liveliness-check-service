import { $, appState, applyThresholds, clearBars, dom, loadRuntimeConfigAndThresholds, resetOcclusionFlags, say, setStatus, updateFlags } from "./state.js";
import { activeDelegate, closeDetectors, drawOverlay, extractFaceMetrics, imageDetector, loadDetectors, positioningIssue, videoLandmarker } from "./tracker.js";
import { analyzeWithBackend, assessBrowserQuality, checkBackendHealth, drawFaceCrop, loadBrowserModel, onnxSession, toTensor } from "./occlusion.js";
import { advanceLiveness, beginLivenessSession, isHeadTurnActive, liveness, resetLiveness, setChallengePaused } from "./challenge.js";
import { clearPadBar, padState, pollLivePad } from "./passive.js";

let stream = null, rafId = null, generation = 0, lastVideoTime = -1, latestBox = null, logCount = 0;
let lastBackendAt = 0, lastQualityAt = 0, latencyEma = null, fpsEma = null, lastFrameAt = performance.now();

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
    if (videoLandmarker) {
      const res = videoLandmarker.detectForVideo(dom.video, now);
      nFaces = res.faceLandmarks ? res.faceLandmarks.length : 0;
      let bestArea = -1;
      (res.faceLandmarks || []).forEach((lms, i) => {
        const m = extractFaceMetrics(lms, res.faceBlendshapes?.[i], w, h);
        const area = m.box.width * m.box.height;
        if (area > bestArea) { bestArea = area; metrics = m; }
      });
    }

    const occluded = Boolean(padState.spoofFlag || appState.flags.glasses?.flag || appState.flags.covered_lower_face?.flag || appState.flags.other_occlusion?.flag);
    drawOverlay(metrics, nFaces, occluded, Boolean(liveness?.pausedReason), +dom.margin.value);

    if (isHeadTurnActive()) {
      // The server evaluates the turn frames and supplies the guidance for this step.
      advanceLiveness(metrics, nFaces, null);
    } else if (!metrics) {
      latestBox = null; resetOcclusionFlags(); clearBars(); clearPadBar(); appState.lastQuality = null;
      if (liveness?.phase === "CHALLENGE") setChallengePaused("Position your face within the frame.");
      else { if (liveness?.phase === "NEUTRAL") liveness.neutralStreak = 0; say("Position your face within the frame.", false); }
    } else {
      latestBox = metrics.box;
      const cropData = drawFaceCrop(dom.video, metrics.box, +dom.margin.value);
      if (!liveness || liveness.phase === "DONE") {
        dom.mYaw.textContent = `${metrics.yaw.toFixed(0)}°`; dom.mPitch.textContent = `${metrics.rawPitch.toFixed(0)}°`;
        dom.mSmile.textContent = `${(metrics.smile * 100).toFixed(0)}%`; dom.mBlink.textContent = `${(metrics.blink * 100).toFixed(0)}%`;
        dom.mJaw.textContent = `${(metrics.jaw_open * 100).toFixed(0)}%`;
      }
      const inChallenge = Boolean(liveness && liveness.phase !== "DONE");
      if (dom.inferenceMode.value === "backend") {
        if (now - lastBackendAt >= 260) { lastBackendAt = now; analyzeWithBackend(dom.video, metrics.box, nFaces, inChallenge); }
      } else if (onnxSession) {
        const t0 = performance.now();
        const out = await onnxSession.run({ face: toTensor(cropData) });
        const dt = performance.now() - t0;
        latencyEma = latencyEma === null ? dt : 0.9 * latencyEma + 0.1 * dt;
        updateFlags(out[Object.keys(out)[0]].data);
        if (!appState.lastQuality || now - lastQualityAt >= 400) {
          appState.lastQuality = assessBrowserQuality(dom.video, cropData, metrics.box);
          lastQualityAt = now;
        }
        pollLivePad(dom.video, metrics.box, now);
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
  rafId = requestAnimationFrame(() => loop(token));
}

function stopCamera(msg = "Camera stopped.") {
  generation++; appState.running = false; cancelAnimationFrame(rafId);
  stream?.getTracks().forEach(t => t.stop()); stream = null; dom.video.srcObject = null;
  dom.octx.clearRect(0, 0, dom.overlay.width, dom.overlay.height);
  dom.start.textContent = "Start camera"; dom.start.classList.add("primary");
  clearPadBar(); resetLiveness(); say(msg, true);
}

async function startCamera() {
  const token = ++generation;
  appState.lastImage = null; dom.photo.style.display = "none"; dom.video.style.display = "block"; dom.stage.classList.add("mirror");
  try {
    const acquired = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
    if (token !== generation) { acquired.getTracks().forEach(t => t.stop()); return; }
    stream = acquired; dom.video.srcObject = stream; await dom.video.play();
    stream.getVideoTracks().forEach(t => t.addEventListener("ended", () => { if (token === generation) stopCamera("Camera disconnected."); }));
  } catch (e) { setStatus("Camera error: " + e.message); return; }
  appState.running = true; lastVideoTime = -1; latencyEma = null; fpsEma = null; lastFrameAt = performance.now();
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
dom.startLiveness.onclick = () => beginLivenessSession(startCamera, () => Boolean(videoLandmarker));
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
